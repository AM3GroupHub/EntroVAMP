"""Training runner: config -> datamodule + model + trainer -> best checkpoint (:func:`run_training`).
Files are filled in from a :class:`entrovamp.spec.SystemSpec`, or named by the config. ``data.npz_path`` selects
joint (phase-supervised) training, per block by default or pooled (``loss.vamp2: pooled``, ``data.mix_blocks``);
``model.encoder_type: features`` trains a head on precomputed per-atom features. Pass any Lightning ``logger=``."""
from __future__ import annotations

import logging
import os
import warnings
from datetime import datetime
from pathlib import Path

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint

from ..data import FeatureJointDataModule, JointDataModule, TimeLaggedDataModule
from ..models import FeatureHeadModule, PerSiteVAMPNetModule
from ..models.head import _resolve_element_key
from ..paths import resolve
from ..runs import claim_run_folder
from ..spec import SystemSpec
from .checkpoints import pick_best
from .train_log import TrainLog, write_header, write_result

log = logging.getLogger(__name__)


def resolve_data_config(config: dict, spec: SystemSpec | None = None,
                        phase: str | None = None) -> dict:
    """Fill in ``config['data']`` in place from a system spec (``data_root``, ``type_map``, ``contiguous``,
    ``max_frames``, and the files of ``phase``) and return it; a value already in the config wins."""
    data_cfg = config.setdefault("data", {})
    if data_cfg.get("npz_path"):
        # joint training: the npz holds every block's frames, cells and atomic numbers
        if data_cfg.get("lag") is None:
            raise ValueError("config 'data' section must specify 'lag'")
        return data_cfg
    phase = phase or data_cfg.get("phase")

    if spec is not None:
        data_cfg.setdefault("data_root", spec.data_root)
        if spec.type_map and "type_map" not in data_cfg:
            data_cfg["type_map"] = dict(spec.type_map)
        if spec.contiguous:
            data_cfg.setdefault("contiguous", True)
        if spec.max_frames and not data_cfg.get("max_frames") \
                and not data_cfg.get("max_frames_per_file"):
            data_cfg["max_frames"] = int(spec.max_frames)
        if phase is not None:
            data_cfg["phase"] = phase
            data_cfg.setdefault("xyz_files", list(spec.phase(phase).files))
    elif phase is not None and "xyz_files" not in data_cfg:
        raise ValueError(
            f"data.phase is {phase!r} but no system spec was given, so the phase "
            f"cannot be resolved to files. Pass spec=SystemSpec.from_yaml(...) or "
            f"list data.xyz_files explicitly.")

    if not data_cfg.get("xyz_files"):
        raise ValueError("config 'data' must name xyz_files, or give a spec and a phase")
    if data_cfg.get("lag") is None:
        raise ValueError("config 'data' section must specify 'lag'")
    return data_cfg


def uses_features(config: dict) -> bool:
    """``model.encoder_type: features``: a head on precomputed per-atom features."""
    return config.get("model", {}).get("encoder_type") == "features"


def feature_element_z(model_cfg: dict) -> int:
    """The atomic number of a feature head's one element, the single key of ``model.num_states_per_element``."""
    nspe = model_cfg.get("num_states_per_element") or {}
    if len(nspe) != 1:
        raise ValueError(
            f"encoder_type 'features' trains one element's head (its rows of the "
            f"feature files); model.num_states_per_element is {nspe}")
    return _resolve_element_key(next(iter(nspe)))


def check_vamp2_mode(config: dict) -> str:
    """``loss.vamp2`` (``per_block``, the default, or ``pooled``), checked against ``data.mix_blocks``: pooled
    requires mixed batches of a joint npz on the GNN, per_block refuses them."""
    mode = str(config.get("loss", {}).get("vamp2", "per_block"))
    if mode not in ("per_block", "pooled"):
        raise ValueError(f"loss.vamp2 must be 'per_block' or 'pooled', got {mode!r}")
    data_cfg = config.get("data", {})
    mix = bool(data_cfg.get("mix_blocks", False))
    if mode == "pooled" and not mix:
        raise ValueError("loss.vamp2: pooled requires data.mix_blocks: true (it scores "
                         "tuple batches that mix the blocks)")
    if mix and mode != "pooled":
        raise ValueError("data.mix_blocks: true requires loss.vamp2: pooled; the "
                         "per-block objective reads dict batches")
    if mix and not data_cfg.get("npz_path"):
        raise ValueError("data.mix_blocks mixes the blocks of a joint npz; set "
                         "data.npz_path")
    if mix and uses_features(config):
        raise ValueError("data.mix_blocks / loss.vamp2: pooled are not available for "
                         "encoder_type 'features', which trains per block")
    return mode


def build_datamodule(config: dict) -> TimeLaggedDataModule | JointDataModule:
    """The datamodule of a resolved config: joint (``data.npz_path``), its feature twin
    (``encoder_type: features``, ``data.features_dir``), or the time-lagged trajectory one."""
    check_vamp2_mode(config)
    data_cfg, train_cfg = config["data"], config.get("training", {})
    model_cfg = config.get("model", {})
    if uses_features(config):
        missing = [k for k in ("npz_path", "features_dir") if not data_cfg.get(k)]
        if missing:
            raise ValueError(f"encoder_type 'features' needs data.{missing[0]}")
        return FeatureJointDataModule(
            npz_path=str(resolve(data_cfg["npz_path"])),
            features_dir=str(resolve(data_cfg["features_dir"])),
            lag=data_cfg["lag"],
            batch_size=train_cfg.get("batch_size", 32),
            val_frac=data_cfg.get("val_frac", 0.1),
            test_frac=data_cfg.get("test_frac", 0.1),
            element_z=feature_element_z(model_cfg),
            num_workers=train_cfg.get("num_workers", 0),
            max_frames=data_cfg.get("max_frames"))
    if data_cfg.get("npz_path"):
        return JointDataModule(
            npz_path=str(resolve(data_cfg["npz_path"])), lag=data_cfg["lag"],
            batch_size=train_cfg.get("batch_size", 32),
            num_workers=train_cfg.get("num_workers", 4),
            val_frac=data_cfg.get("val_frac", 0.1),
            test_frac=data_cfg.get("test_frac", 0.1),
            use_pbc=model_cfg.get("use_pbc", True),
            mix_blocks=bool(data_cfg.get("mix_blocks", False)))
    type_map = data_cfg.get("type_map")
    if type_map is not None:                      # YAML keys are strings, ASE wants ints
        type_map = {int(k): int(v) for k, v in type_map.items()}
    return TimeLaggedDataModule(
        data_root=str(resolve(data_cfg["data_root"])),
        xyz_files=list(data_cfg["xyz_files"]),
        lag=data_cfg["lag"],
        train_ratio=data_cfg.get("train_ratio", 0.8),
        val_ratio=data_cfg.get("val_ratio", 0.0),
        batch_size=train_cfg.get("batch_size", 256),
        num_workers=train_cfg.get("num_workers", 4),
        seed=train_cfg.get("seed", 42),
        split_mode=data_cfg.get("split_mode", "time"),
        use_pbc=model_cfg.get("use_pbc", True),
        type_map=type_map,
        max_frames_per_file=data_cfg.get("max_frames_per_file",
                                         data_cfg.get("max_frames")),
        contiguous=bool(data_cfg.get("contiguous", False)),
        cache_dir=data_cfg.get("cache_dir"),
    )


def _joint_loss_config(loss: dict, datamodule: JointDataModule,
                       spec: SystemSpec | None) -> dict:
    """``loss`` with the spec's phase partition filled in for a joint run (a config value wins). The spec's
    blocks must be the npz's in order (block c is class c): checked against ``block_names`` when the npz has them."""
    loss = dict(loss)
    n = datamodule.n_blocks()
    if spec is not None and spec.blocks:
        codes = list(range(len(spec.blocks)))
        if datamodule.phase_by_block != codes:
            raise ValueError(
                f"system.yaml lists {len(spec.blocks)} blocks "
                f"({[b.phase for b in spec.blocks]}) but the npz has {n} blocks with "
                f"phase codes {datamodule.phase_by_block}; both must be 0..n-1 in the "
                f"same order")
        want = [b.phase for b in spec.blocks]
        if datamodule.block_names is None:
            warnings.warn(
                f"{datamodule.npz_path} records no block_names, so the block order "
                f"{want} in system.yaml is TRUSTED, not checked: a swapped pair of "
                f"blocks would supervise one phase toward another's states")
        elif datamodule.block_names != want:
            raise ValueError(
                f"the npz's blocks hold phases {datamodule.block_names} but system.yaml "
                f"lists blocks {want}; the class of a block is its position, so the two "
                f"orders must match")
        if spec.phase_partition:
            loss.setdefault("phase_partition", spec.partition_list())
            loss.setdefault("phase_by_block", spec.phase_by_block())
    if "phase_partition" in loss:
        loss.setdefault("phase_by_block", list(datamodule.phase_by_block))
    # every block runs through the one model registered on block 0
    known = set(datamodule.get_z(0).tolist())
    for b in range(n):
        extra = sorted(set(datamodule.get_z(b).tolist()) - known)
        if extra:
            raise ValueError(
                f"npz block {b} has atomic numbers {extra} that block 0 does not; "
                f"the model is built on block 0's supercell")
    return loss


def build_model_config(config: dict, datamodule, spec: SystemSpec | None = None) -> dict:
    """The flat config PerSiteVAMPNetModule consumes; a joint model registers block 0's supercell."""
    model_cfg, train_cfg = config.get("model", {}), config.get("training", {})
    if "num_states_per_element" not in model_cfg:
        raise ValueError(
            "config 'model.num_states_per_element' is required, e.g. {Ag: 4, I: 2}")
    loss = config.get("loss", {})
    if isinstance(datamodule, JointDataModule):
        loss = _joint_loss_config(loss, datamodule, spec)
    out = {
        # passed on so that the model refuses an encoder it does not have
        "encoder_type": model_cfg.get("encoder_type", "get"),
        "use_pbc": model_cfg.get("use_pbc", True),
        "atomic_numbers": datamodule.get_atomic_numbers(),
        "num_states_per_element": model_cfg["num_states_per_element"],
        "head_hidden_dim": model_cfg.get("head_hidden_dim"),
        "get": model_cfg.get("get", {}),
        "lag": config["data"]["lag"],
        "loss": loss,
        "training": train_cfg,
    }
    if uses_features(config):
        out["features"] = dict(model_cfg.get("features") or {})
    return out


def build_model(config: dict, datamodule, spec: SystemSpec | None = None,
                feature_stats: bool = True):
    """:class:`FeatureHeadModule` (with the train split's mu / sd unless ``feature_stats=False``) for
    ``encoder_type: features``, else :class:`PerSiteVAMPNetModule`."""
    model_config = build_model_config(config, datamodule, spec=spec)
    if not uses_features(config):
        return PerSiteVAMPNetModule(model_config)
    dim = model_config["features"].get("dim")
    if dim is not None and int(dim) != datamodule.feature_dim:
        raise ValueError(f"model.features.dim is {dim} but the feature files hold "
                         f"{datamodule.feature_dim} features")
    model_config["features"].setdefault("dim", datamodule.feature_dim)
    model = FeatureHeadModule(model_config)
    if feature_stats:
        mu, sd = datamodule.feature_stats(
            chunk=int(config["data"].get("stats_chunk", 128)))
        model.model.head.set_stats(mu, sd)
    return model


def experiment_name(config: dict, task_name: str | None = None) -> str:
    """``<task>_K<El><K>..._lag<lag>_seed<seed>_<timestamp>``; analysis keys its caches off the K and lag fields."""
    train_cfg = config.get("training", {})
    task = task_name or train_cfg.get("task_name", "persite")
    k_str = "_".join(f"{e}{k}" for e, k in
                     config["model"]["num_states_per_element"].items())
    return (f"{task}_K{k_str}_lag{config['data']['lag']}"
            f"_seed{train_cfg.get('seed', 42)}"
            f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}")


def _run_folder(root: str | Path, name: str, rank: int) -> Path:
    """The run folder with ``models/``, claimed by rank 0 only; other DDP ranks create nothing (Lightning
    broadcasts rank 0's checkpoint folder, and only rank 0 writes)."""
    if rank != 0:
        return Path(root) / name
    folder = claim_run_folder(root, name)
    (folder / "models").mkdir()
    return folder


def build_callbacks(checkpoint_dir: str | Path, has_val: bool) -> list:
    """The best-3 and latest checkpoint callbacks; ``loss{metric:.4f}`` keeps the sign that
    :func:`entrovamp.train.checkpoints.parse_loss` reads back."""
    monitor = "val/loss" if has_val else "train/loss_epoch"
    return [
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="best-epoch{epoch:03d}-loss{" + monitor + ":.4f}",
            monitor=monitor, mode="min", save_top_k=3,
            auto_insert_metric_name=False,
        ),
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="latest-epoch{epoch:03d}",
            monitor=None, save_top_k=1, save_last=True,
            auto_insert_metric_name=False,
        ),
    ]


def has_validation(config: dict) -> bool:
    data_cfg = config.get("data", {})
    if data_cfg.get("npz_path"):
        return data_cfg.get("val_frac", 0.1) > 0.0
    return (data_cfg.get("val_ratio", 0.0) > 0.0
            or data_cfg.get("train_ratio", 0.8) < 1.0)


def build_trainer(train_cfg: dict, callbacks: list | None = None,
                  logger=False, has_val: bool = True) -> L.Trainer:
    """A Lightning trainer from ``training``; ``num_epochs`` (or ``max_epochs``) is required, with no default."""
    epochs = train_cfg.get("max_epochs", train_cfg.get("num_epochs"))
    if epochs is None:
        raise ValueError(
            "config 'training' must set num_epochs (or max_epochs); there is no default")
    return L.Trainer(
        max_epochs=epochs,
        accelerator=train_cfg.get("accelerator", "auto"),
        devices=train_cfg.get("devices", 1),
        callbacks=callbacks or [],
        logger=logger,
        log_every_n_steps=train_cfg.get("log_every_n_steps", 1),
        check_val_every_n_epoch=train_cfg.get("check_val_every_n_epoch", 1),
        gradient_clip_val=train_cfg.get("gradient_clip_val", 1.0),
        enable_progress_bar=train_cfg.get("enable_progress_bar", True),
        precision=train_cfg.get("precision", 32),
        limit_train_batches=train_cfg.get("limit_train_batches", 1.0),
        limit_val_batches=0 if not has_val else train_cfg.get("limit_val_batches", 1.0),
        num_sanity_val_steps=0 if not has_val else 2,
        default_root_dir=train_cfg.get("default_root_dir"),
    )


_HEAD_PREFIX = "model.head.heads."


def load_warm_start(model: torch.nn.Module, state_dict: dict) -> dict:
    """Load checkpoint weights into ``model``; a resized per-element head (K -> K + 1) keeps its fresh
    initialisation, a shape mismatch elsewhere raises. Returns ``{"loaded", "missing", "unexpected", "resized"}``."""
    own = model.state_dict()
    resized = [k for k, v in state_dict.items() if k in own and own[k].shape != v.shape]
    bad = [k for k in resized if not k.startswith(_HEAD_PREFIX)]
    if bad:
        raise RuntimeError(f"init_from shape mismatch outside the heads: {bad[:5]}")
    sd = {k: v for k, v in state_dict.items() if k not in resized}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    report = {"loaded": len(sd) - len(unexpected), "missing": list(missing),
              "unexpected": list(unexpected), "resized": resized}
    log.info("warm start: loaded %d/%d tensors; %d missing, %d unexpected, %d skipped "
             "for shape (fresh init)", report["loaded"], len(state_dict), len(missing),
             len(unexpected), len(resized))
    if resized:
        log.warning("warm start: shape-skipped %s", resized)
    return report


def check_training_pairs(datamodule) -> None:
    """Refuse, before the run folder and the trainer, a per-site datamodule whose training
    split forms no (t, t + lag) pair: data.lag is not shorter than that split."""
    if not isinstance(datamodule, TimeLaggedDataModule):
        return
    train = datamodule.datasets.get("train")
    if train is not None and len(train) > 0:
        return
    lag, ratio = datamodule.lag, datamodule.train_ratio
    longest = max(datamodule.traj_lengths or [0])
    if datamodule.split_mode == "time":
        many = len(datamodule.traj_lengths or []) > 1
        split = (f"{'the longest trajectory' if many else 'the'} training split "
                 f"({int(longest * ratio)} frames: data.train_ratio {ratio:g} x {longest} "
                 f"frames)")
    else:
        split = (f"the trajectory ({longest} frames) by enough to leave a training pair "
                 f"at data.train_ratio {ratio:g}")
    raise ValueError(
        f"no training pair: data.lag ({lag} frames) must be shorter than {split}; lower "
        f"data.lag, or train on a longer trajectory")


def run_training(config: dict, checkpoint_dir: str | Path | None = None,
                 spec: SystemSpec | None = None, phase: str | None = None,
                 resume: str | Path | None = None,
                 init_from: str | Path | None = None,
                 logger=False) -> Path:
    """Train and return the best checkpoint's path. The run folder is :func:`experiment_name` under the required
    ``checkpoint_dir`` (or ``training.checkpoint_dir``); ``init_from`` warm-starts, ``resume`` restores a run."""
    resolve_data_config(config, spec=spec, phase=phase)
    train_cfg = config.setdefault("training", {})
    L.seed_everything(train_cfg.get("seed", 42), workers=True)

    root = checkpoint_dir or train_cfg.get("checkpoint_dir")
    if not root:
        raise ValueError(
            "no checkpoint directory: pass checkpoint_dir=... or set "
            "training.checkpoint_dir. One config often serves several element "
            "heads, so there is deliberately no default.")

    datamodule = build_datamodule(config)
    datamodule.setup()
    check_training_pairs(datamodule)

    exp_dir = _run_folder(root, experiment_name(config),
                          int(os.environ.get("LOCAL_RANK", 0)))
    ckpt_dir = exp_dir / "models"
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        (exp_dir / "training_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    # a checkpoint (warm start or resume) brings the feature head's mu / sd with it
    model = build_model(config, datamodule, spec=spec,
                        feature_stats=init_from is None and resume is None)

    if init_from is not None:
        if resume is not None:
            raise ValueError(
                "init_from and resume are mutually exclusive: the first reuses "
                "weights only, the second restores full training state.")
        init_from = Path(init_from)
        if not init_from.is_file():
            raise FileNotFoundError(f"init_from checkpoint not found: {init_from}")
        sd = torch.load(init_from, map_location="cpu", weights_only=False)["state_dict"]
        log.info("warm start from %s; optimizer and epoch counter start fresh", init_from)
        report = load_warm_start(model, sd)
        stats = [k for k in ("model.head.mu", "model.head.sd") if k in report["missing"]]
        if uses_features(config) and stats:
            raise ValueError(
                f"init_from {init_from} holds no {stats}: a feature head warm-started "
                f"from it would standardise with mu = 0, sd = 1")
        if report["missing"] or report["unexpected"]:
            log.warning("warm start: missing=%s unexpected=%s",
                        report["missing"][:5], report["unexpected"][:5])

    rank0 = int(os.environ.get("LOCAL_RANK", 0)) == 0
    log_path = exp_dir / "train.log"
    if rank0:
        write_header(log_path, exp_dir.name, config, datamodule, model)
    has_val = has_validation(config)
    callbacks = build_callbacks(ckpt_dir, has_val) + [TrainLog(log_path)]
    trainer = build_trainer(train_cfg, callbacks, logger=logger, has_val=has_val)
    trainer.fit(model=model, datamodule=datamodule,
                ckpt_path=str(resume) if resume else None)

    best = trainer.checkpoint_callback.best_model_path
    best = Path(best) if best else pick_best(trainer.checkpoint_callback.dirpath
                                             or ckpt_dir)
    if rank0:
        write_result(log_path, best, trainer.checkpoint_callback.best_model_score)
    return best
