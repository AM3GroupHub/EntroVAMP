"""The training runner: config resolution, naming, callbacks, and a real run.

The registry that used to resolve `data.system` / `data.phase`
(Graph_Vampnet/configs/systems.py, 552 lines of our own trajectories) is gone;
these tests pin that the same auto-fill now comes from a SystemSpec, and that
anything already in the config still wins.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

from entrovamp.spec import SystemSpec
from entrovamp.train import (
    build_callbacks,
    build_trainer,
    experiment_name,
    has_validation,
    resolve_data_config,
)
from entrovamp.train.checkpoints import parse_loss


def _write_dump(path, n_frames=40, n_side=2, n_types=1):
    """A small orthorhombic LAMMPS dump: a jiggling simple-cubic lattice."""
    rng = np.random.default_rng(0)
    box = 8.0
    base = np.array([(x, y, z)
                     for x in range(n_side) for y in range(n_side) for z in range(n_side)],
                    dtype=float) * (box / n_side)
    lines = []
    for i in range(n_frames):
        pos = base + rng.normal(scale=0.05, size=base.shape)
        lines += ["ITEM: TIMESTEP", str(10 * i),
                  "ITEM: NUMBER OF ATOMS", str(len(base)),
                  "ITEM: BOX BOUNDS pp pp pp", f"0 {box}", f"0 {box}", f"0 {box}",
                  "ITEM: ATOMS id type xu yu zu"]
        for a, p in enumerate(pos):
            lines.append(f"{a + 1} {a % n_types + 1} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
    path.write_text("\n".join(lines) + "\n")
    return path


def _spec(tmp_path):
    (tmp_path / "system.yaml").write_text(yaml.safe_dump({
        "name": "Toy",
        "data_root": str(tmp_path),
        "timestep_fs": 10,
        "type_map": {1: 13},
        "contiguous": True,
        "max_frames": 500,
        "phases": {"solid": {"files": ["toy.dump"], "temperature_K": 300}},
    }))
    return SystemSpec.from_yaml(tmp_path / "system.yaml")


# ── config resolution (what the registry used to do) ─────────────────────
def test_spec_fills_root_type_map_files_and_flags(tmp_path):
    cfg = {"data": {"lag": 1}, "model": {"num_states_per_element": {"Al": 2}}}
    resolve_data_config(cfg, spec=_spec(tmp_path), phase="solid")
    d = cfg["data"]
    assert d["data_root"] == str(tmp_path)
    assert d["type_map"] == {1: 13}
    assert d["xyz_files"] == ["toy.dump"]
    assert d["contiguous"] is True
    assert d["max_frames"] == 500
    assert d["phase"] == "solid"


def test_config_values_win_over_the_spec(tmp_path):
    cfg = {"data": {"lag": 1, "data_root": "/elsewhere", "type_map": {1: 47},
                    "xyz_files": ["other.dump"]}}
    resolve_data_config(cfg, spec=_spec(tmp_path), phase="solid")
    assert cfg["data"]["data_root"] == "/elsewhere"
    assert cfg["data"]["type_map"] == {1: 47}
    assert cfg["data"]["xyz_files"] == ["other.dump"]


def test_a_phase_without_a_spec_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no system spec"):
        resolve_data_config({"data": {"lag": 1, "phase": "solid"}})


def test_unknown_phase_names_the_available_ones(tmp_path):
    with pytest.raises(KeyError, match="solid"):
        resolve_data_config({"data": {"lag": 1}}, spec=_spec(tmp_path), phase="liquid")


def test_files_are_required(tmp_path):
    with pytest.raises(ValueError, match="xyz_files"):
        resolve_data_config({"data": {"lag": 1}})


def test_lag_is_required(tmp_path):
    with pytest.raises(ValueError, match="lag"):
        resolve_data_config({"data": {"xyz_files": ["a.dump"]}})


# ── naming and callbacks ─────────────────────────────────────────────────
def test_experiment_name_carries_K_lag_and_seed():
    cfg = {"data": {"lag": 30}, "model": {"num_states_per_element": {"Li": 4, "S": 2}},
           "training": {"seed": 43, "task_name": "toy_persite"}}
    name = experiment_name(cfg)
    assert name.startswith("toy_persite_KLi4_S2_lag30_seed43_")


def test_claiming_a_run_folder_never_reuses_one(tmp_path):
    """The name has one-second resolution, so two trainings of one config started in
    the same second used to share a folder. The first keeps the plain name; each later
    one gets `_2`, `_3`, ... after the timestamp, which stays a field of its own."""
    import re

    from entrovamp.runs import claim_run_folder

    name = "toy_KAl2_lag1_seed42_20261115_120000"
    got = [claim_run_folder(tmp_path / "ckpts", name) for _ in range(3)]
    assert [p.name for p in got] == [name, f"{name}_2", f"{name}_3"]
    assert all(p.is_dir() for p in got)
    for p in got:
        assert re.search(r"_(\d{8})_(\d{6})(_\d+)?$", p.name).group(1, 2) == (
            "20261115", "120000")


def test_only_rank_0_creates_the_run_folder(tmp_path):
    """Under DDP every rank runs run_training. Rank 0 claims the folder; another rank
    computes the plain name with its own clock and creates nothing (Lightning
    broadcasts rank 0's checkpoint folder, and only rank 0 writes the log and the
    config), so no stray empty folder is left."""
    from entrovamp.train.runner import _run_folder

    name = "toy_KAl2_lag1_seed42_20261115_120000"
    zero = _run_folder(tmp_path / "ckpts", name, rank=0)
    assert zero == tmp_path / "ckpts" / name and (zero / "models").is_dir()
    other = _run_folder(tmp_path / "ckpts", name, rank=1)
    assert other == zero                          # the plain name, nothing new made
    assert sorted(p.name for p in (tmp_path / "ckpts").iterdir()) == [name]
    elsewhere = _run_folder(tmp_path / "other", name, rank=1)
    assert not elsewhere.exists() and not (tmp_path / "other").exists()


def test_two_trainings_in_the_same_second_get_two_run_folders(tmp_path, monkeypatch):
    import entrovamp.train.runner as runner
    from entrovamp.train import run_training

    class Frozen(runner.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 15, 12, 0, 0)
    monkeypatch.setattr(runner, "datetime", Frozen)
    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    spec = _spec(tmp_path)
    first = run_training(_toy_cfg(max_epochs=1), checkpoint_dir=tmp_path / "ckpts",
                         spec=spec, phase="solid").parent.parent
    first_log = (first / "train.log").read_text()
    second = run_training(_toy_cfg(max_epochs=1), checkpoint_dir=tmp_path / "ckpts",
                          spec=spec, phase="solid").parent.parent
    assert first.name.endswith("_20261115_120000")
    assert second.name == first.name + "_2"
    assert (first / "train.log").read_text() == first_log      # untouched
    assert f"run        {second.name}" in (second / "train.log").read_text()
    assert len(list((first / "models").glob("*.ckpt"))) == len(
        list((second / "models").glob("*.ckpt")))


def test_checkpoint_filename_template_round_trips_through_parse_loss(tmp_path):
    """The template writes the metric with its sign; parse_loss must read it back."""
    best, _latest = build_callbacks(tmp_path, has_val=True)
    assert best.monitor == "val/loss"
    formatted = best.filename.replace("{epoch:03d}", "045").replace(
        "{val/loss:.4f}", "-1.3602")
    assert formatted == "best-epoch045-loss-1.3602"
    assert parse_loss(formatted + ".ckpt") == pytest.approx(-1.3602)


def test_without_validation_the_monitor_falls_back_to_train_loss(tmp_path):
    best, _ = build_callbacks(tmp_path, has_val=False)
    assert best.monitor == "train/loss_epoch"


def test_has_validation_follows_the_split_ratios():
    assert has_validation({"data": {"val_ratio": 0.1}})
    assert has_validation({"data": {"train_ratio": 0.6, "val_ratio": 0.0}})
    assert not has_validation({"data": {"train_ratio": 1.0, "val_ratio": 0.0}})


def test_trainer_honours_the_training_config():
    t = build_trainer({"max_epochs": 3, "accelerator": "cpu", "devices": 1,
                       "gradient_clip_val": 0.5, "precision": 32}, has_val=False)
    assert t.max_epochs == 3
    assert t.gradient_clip_val == 0.5
    assert t.limit_val_batches == 0


# ── end to end ───────────────────────────────────────────────────────────
def test_training_runs_and_returns_a_parsable_best_checkpoint(tmp_path):
    """Two epochs on a synthetic dump: wiring, not quality.

    Asserts the whole chain -- spec -> datamodule -> model -> trainer -> the
    checkpoint naming convention pick_best depends on.
    """
    from entrovamp.train import run_training

    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    spec = _spec(tmp_path)
    cfg = {
        "data": {"lag": 1, "train_ratio": 0.6, "val_ratio": 0.2, "split_mode": "time"},
        "model": {"num_states_per_element": {"Al": 2}, "use_pbc": True,
                  "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                          "num_rbf": 8, "max_radius": 5.0}},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 2,
                     "accelerator": "cpu", "devices": 1, "task_name": "toy",
                     "enable_progress_bar": False},
    }
    best = run_training(cfg, checkpoint_dir=tmp_path / "ckpts", spec=spec, phase="solid")

    assert best.is_file()
    assert parse_loss(best.name) < 0.0          # VAMP-2 loss is negative
    assert (best.parent.parent / "training_config.yaml").is_file()
    assert best.parent.parent.name.startswith("toy_KAl2_lag1_seed42_")


def _train_log_sections(text: str) -> dict:
    """``== name`` headed sections of a train.log, each as its list of lines."""
    sections, name = {}, None
    for line in text.splitlines():
        if line.startswith("== "):
            name = line[3:].split(" (")[0].strip()
            sections[name] = []
        elif name is not None:
            sections[name].append(line)
    return sections


def test_a_run_leaves_a_train_log_in_its_run_folder(tmp_path):
    """`<checkpoint_dir>/<run_name>/train.log`: the config as trained, the split sizes,
    one line per epoch with its losses, and the best checkpoint. The source's
    train_vamp.py printed a summary to the console and sent per-epoch losses to
    Weights & Biases; the package has neither, so without this file a finished run
    says nothing about how it went."""
    import re

    from entrovamp.train import run_training

    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    cfg = {
        "data": {"lag": 1, "train_ratio": 0.6, "val_ratio": 0.2, "split_mode": "time"},
        "model": {"num_states_per_element": {"Al": 2}, "use_pbc": True,
                  "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                          "num_rbf": 8, "max_radius": 5.0}},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 2,
                     "accelerator": "cpu", "devices": 1, "task_name": "toy",
                     "enable_progress_bar": False},
    }
    best = run_training(cfg, checkpoint_dir=tmp_path / "ckpts", spec=_spec(tmp_path),
                        phase="solid")
    run_dir = best.parent.parent
    log = run_dir / "train.log"
    assert log.is_file()
    sec = _train_log_sections(log.read_text())

    # the config echo is the config that was trained, i.e. training_config.yaml
    assert yaml.safe_load("\n".join(sec["config"])) == \
        yaml.safe_load((run_dir / "training_config.yaml").read_text())

    # 40 frames, time split 0.6 / 0.2 / 0.2 -> 24 / 8 / 8 frames, lag 1
    data = "\n".join(sec["data"])
    for name, frames, pairs in (("train", 24, 23), ("val", 8, 7), ("test", 8, 7)):
        assert re.search(rf"^split\s+{name}\s+{frames} frames\s+{pairs} pairs$", data, re.M), data
    assert re.search(r"^atoms\s+8\b", data, re.M), data

    epochs = [re.match(r"epoch (\d+)\s+train/loss (\S+)\s+val/loss (\S+)\s+lr (\S+)", line)
              for line in sec["epochs"]]
    assert all(epochs) and [int(m.group(1)) for m in epochs] == [0, 1], sec["epochs"]
    val = [float(m.group(3)) for m in epochs]
    assert all(float(m.group(2)) < 0.0 for m in epochs)

    result = "\n".join(sec["result"])
    m = re.search(r"^best checkpoint\s+(\S+)$", result, re.M)
    assert m and m.group(1) == str(best), result
    # the logged val/loss is the monitored metric: the best epoch's value is the one in
    # the checkpoint's name
    assert round(min(val), 4) == parse_loss(best.name)


def test_a_joint_run_logs_its_blocks_and_epochs(tmp_path):
    """The joint path writes the same file, with one split line per block."""
    import re

    from test_joint_datamodule import _write_npz

    from entrovamp.train import run_training

    npz = _write_npz(tmp_path / "j.npz", lengths=(60, 40), n_atoms=(8, 6))
    best = run_training(_joint_cfg(npz), checkpoint_dir=tmp_path / "ckpts",
                        spec=_joint_spec(tmp_path))
    sec = _train_log_sections((best.parent.parent / "train.log").read_text())
    data = "\n".join(sec["data"])
    # block 0: 60 frames -> val 12, test 6, train 42; block 1: 40 -> 8, 4, 28 (lag 1)
    assert re.search(r"^split\s+train\s+block 0\s+42 frames\s+41 pairs$", data, re.M), data
    assert re.search(r"^split\s+test\s+block 1\s+4 frames\s+3 pairs$", data, re.M), data
    assert len([line for line in sec["epochs"] if line.startswith("epoch ")]) == 2


def _toy_cfg(max_epochs=2, **model):
    return {
        "data": {"lag": 1, "train_ratio": 0.6, "val_ratio": 0.2, "split_mode": "time"},
        "model": {"num_states_per_element": {"Al": 2}, "use_pbc": True,
                  "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                          "num_rbf": 8, "max_radius": 5.0}, **model},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": max_epochs,
                     "accelerator": "cpu", "devices": 1, "task_name": "toy",
                     "enable_progress_bar": False},
    }


def test_a_resumed_run_writes_its_own_train_log_and_leaves_the_original(tmp_path):
    """A resume is a new run folder (the runner names every run by its start time, and
    never reuses a folder), with its own train.log; the original run's log is not
    touched."""
    from entrovamp.train import run_training

    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    spec = _spec(tmp_path)
    first = run_training(_toy_cfg(max_epochs=1), checkpoint_dir=tmp_path / "ckpts",
                         spec=spec, phase="solid")
    first_log = first.parent.parent / "train.log"
    before = first_log.read_text()
    second = run_training(_toy_cfg(max_epochs=2), checkpoint_dir=tmp_path / "ckpts",
                          spec=spec, phase="solid", resume=first.parent / "last.ckpt")
    assert second.parent.parent != first.parent.parent
    assert first_log.read_text() == before
    sec = _train_log_sections((second.parent.parent / "train.log").read_text())
    assert [line.split()[1] for line in sec["epochs"]] == ["001"]   # only the resumed epoch


def test_the_train_log_header_never_truncates_an_existing_log(tmp_path):
    """Two runs that land in one folder (same config, same second) both keep their log."""
    from types import SimpleNamespace

    import torch

    from entrovamp.train.train_log import write_header
    log = tmp_path / "train.log"
    log.write_text("# entrovamp train log\nearlier run\n")
    dm = SimpleNamespace(n_atoms=8, datasets={})
    model = SimpleNamespace(parameters=lambda: [torch.nn.Parameter(torch.zeros(3))],
                            model=SimpleNamespace(num_states_per_element={"Al": 2},
                                                  n_atoms_per_element=lambda: {"Al": 8}))
    write_header(log, "run", {"a": 1}, dm, model)
    text = log.read_text()
    assert text.startswith("# entrovamp train log\nearlier run\n")
    assert text.count("# entrovamp train log") == 2


class _CountingMean:
    """A stand-in for the module's train-loss MeanMetric that counts compute() calls."""
    update_count = 3

    def __init__(self):
        self.computed = 0

    def compute(self):
        self.computed += 1
        import torch
        return torch.tensor(-1.25)


@pytest.mark.parametrize("rank", [0, 1])
def test_every_rank_computes_the_epoch_loss_and_only_rank_0_writes(tmp_path, rank):
    """The epoch loss is Lightning's already-reduced `train/loss_epoch` when it is there
    (it is, in a real run: test_a_run_leaves_a_train_log_in_its_run_folder). Without it
    the module's MeanMetric is computed, and `compute()` synchronises across processes:
    under DDP every rank must call it, or the ranks that do wait for ones that never
    come. Only the write is rank-gated."""
    from types import SimpleNamespace

    import torch

    from entrovamp.train.train_log import TrainLog
    log = tmp_path / "train.log"
    metric = _CountingMean()
    module = SimpleNamespace(train_metrics={"loss": metric})
    trainer = SimpleNamespace(global_rank=rank, sanity_checking=False, callback_metrics={},
                              current_epoch=4, optimizers=[])
    TrainLog(log).on_train_epoch_end(trainer, module)
    assert metric.computed == 1
    # with the reduced value present nothing is computed, on any rank
    trainer.callback_metrics = {"train/loss_epoch": torch.tensor(-1.5)}
    trainer.current_epoch = 5
    TrainLog(log).on_train_epoch_end(trainer, module)
    assert metric.computed == 1
    if rank == 0:
        assert log.read_text().splitlines() == ["epoch 004  train/loss -1.250000",
                                                "epoch 005  train/loss -1.500000"]
    else:
        assert not log.exists()


# ── config checks ────────────────────────────────────────────────────────
def test_an_unsupported_encoder_type_is_refused_not_ignored():
    """`model.encoder_type` reaches the model, whose refusal of anything but 'get' used to
    be unreachable: the runner did not pass the key on, so `transformer` trained GET."""
    from types import SimpleNamespace

    import torch

    from entrovamp.models import PerSiteVAMPNetModule
    from entrovamp.train import build_model_config
    dm = SimpleNamespace(get_atomic_numbers=lambda: torch.tensor([13] * 4))
    with pytest.raises(ValueError, match="encoder_type='transformer' is not available"):
        PerSiteVAMPNetModule(build_model_config(_toy_cfg(encoder_type="transformer"), dm))
    for model in ({}, {"encoder_type": "get"}):
        torch.manual_seed(0)
        a = PerSiteVAMPNetModule(build_model_config(_toy_cfg(**model), dm))
        torch.manual_seed(0)
        b = PerSiteVAMPNetModule(build_model_config(_toy_cfg(), dm))
        assert a.hparams["encoder_type"] == "get"
        for k, v in a.state_dict().items():
            assert torch.equal(v, b.state_dict()[k]), k


SHIPPED_MODEL_CONFIGS = sorted(
    p for p in (Path(__file__).resolve().parents[2] / "experiments").glob("*/configs/*.yaml")
    if "model" in (yaml.safe_load(p.read_text()) or {}))


@pytest.mark.parametrize("path", SHIPPED_MODEL_CONFIGS, ids=lambda p: f"{p.parts[-3]}/{p.name}")
def test_every_shipped_train_config_states_its_epochs_and_a_supported_encoder(path):
    """The two checks above, on the configs the experiments train from: none relies on a
    default epoch count, and none names an encoder the model would now refuse."""
    cfg = yaml.safe_load(path.read_text())
    train = cfg.get("training", {})
    assert train.get("max_epochs", train.get("num_epochs")) is not None
    assert cfg["model"].get("encoder_type", "get") == "get"


def test_the_shipped_model_configs_were_found():
    assert len(SHIPPED_MODEL_CONFIGS) >= 6


def test_the_epoch_count_is_required():
    """The source raised without `training.num_epochs`; a silent default of one epoch would
    turn a misspelt key into a one-epoch run."""
    with pytest.raises(ValueError, match="num_epochs"):
        build_trainer({"accelerator": "cpu", "devices": 1}, has_val=False)
    assert build_trainer({"num_epochs": 4, "accelerator": "cpu", "devices": 1},
                         has_val=False).max_epochs == 4


def test_checkpoint_dir_is_required(tmp_path):
    from entrovamp.train import run_training
    _write_dump(tmp_path / "toy.dump", n_frames=8, n_side=2)
    with pytest.raises(ValueError, match="no checkpoint directory"):
        run_training({"data": {"lag": 1, "xyz_files": ["toy.dump"],
                               "data_root": str(tmp_path)},
                      "model": {"num_states_per_element": {"Al": 2}}})


# ── joint (multi-phase) training ─────────────────────────────────────────
def _joint_spec(tmp_path, partition=None):
    (tmp_path / "system.yaml").write_text(yaml.safe_dump({
        "name": "Toy", "data_root": str(tmp_path),
        "phases": {"liquid": {"files": ["l.dump"]}, "solid": {"files": ["s.dump"]}},
        "blocks": [{"phase": "liquid", "npz_block": 0}, {"phase": "solid", "npz_block": 1}],
        "phase_partition": partition or {"liquid": [0, 1, 2], "solid": [3]},
    }))
    return SystemSpec.from_yaml(tmp_path / "system.yaml")


def _joint_cfg(npz):
    return {
        "data": {"npz_path": str(npz), "lag": 1, "val_frac": 0.2, "test_frac": 0.1},
        "model": {"num_states_per_element": {"Al": 4}, "use_pbc": True,
                  "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                          "num_rbf": 8, "max_radius": 5.0}},
        "loss": {"lambda_ce": 1.0},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 2,
                     "limit_train_batches": 2, "accelerator": "cpu", "devices": 1,
                     "task_name": "joint", "enable_progress_bar": False},
    }


def test_a_joint_config_builds_a_joint_datamodule(tmp_path):
    """npz_path in `data` -> JointDataModule; the spec's partition reaches the
    checkpoint's hyperparameters, which is what the CV export reads back."""
    import torch
    from test_joint_datamodule import _write_npz

    from entrovamp.data import JointDataModule
    from entrovamp.train import build_datamodule, run_training

    npz = _write_npz(tmp_path / "j.npz", lengths=(60, 40), n_atoms=(8, 6),
                     names=("liquid", "solid"))
    cfg = _joint_cfg(npz)
    assert isinstance(build_datamodule(cfg), JointDataModule)
    best = run_training(cfg, checkpoint_dir=tmp_path / "ckpts", spec=_joint_spec(tmp_path))

    assert best.is_file() and best.name.startswith("best-")
    hp = torch.load(best, map_location="cpu", weights_only=False)["hyper_parameters"]
    assert hp["loss"]["phase_partition"] == [[0, 1, 2], [3]]
    assert hp["loss"]["phase_by_block"] == [0, 1]
    assert hp["loss"]["lambda_ce"] == 1.0
    assert hp["atomic_numbers"].numel() == 8          # block 0's supercell


def test_a_joint_config_without_a_spec_takes_the_npz_phase_codes(tmp_path):
    from test_joint_datamodule import _write_npz

    from entrovamp.train import build_datamodule, build_model_config

    cfg = _joint_cfg(_write_npz(tmp_path / "j.npz", lengths=(60, 40), phase=(1, 0)))
    cfg["loss"]["phase_partition"] = [[0, 1, 2], [3]]
    dm = build_datamodule(cfg)
    dm.setup()
    assert build_model_config(cfg, dm)["loss"]["phase_by_block"] == [1, 0]


def test_the_spec_and_the_npz_must_agree_on_the_blocks(tmp_path):
    from test_joint_datamodule import _write_npz

    from entrovamp.train import build_datamodule, build_model_config

    cfg = _joint_cfg(_write_npz(tmp_path / "j.npz", lengths=(60, 40, 30),
                                n_atoms=(6, 6, 6), phase=(0, 1, 2),
                                names=("liquid", "solid", "gas")))
    dm = build_datamodule(cfg)
    dm.setup()
    with pytest.raises(ValueError, match="npz has 3 blocks"):
        build_model_config(cfg, dm, spec=_joint_spec(tmp_path))


def test_a_block_with_an_element_block_0_lacks_is_refused(tmp_path):
    import numpy as np

    from test_joint_datamodule import _write_npz

    from entrovamp.train import build_datamodule, build_model_config

    npz = _write_npz(tmp_path / "j.npz", lengths=(60, 40), names=("liquid", "solid"))
    d = dict(np.load(npz))
    d["z_1"] = np.array([13, 13, 29, 29], dtype=np.int64)
    np.savez(npz, **d)
    cfg = _joint_cfg(npz)
    dm = build_datamodule(cfg)
    dm.setup()
    with pytest.raises(ValueError, match=r"\[29\]"):
        build_model_config(cfg, dm, spec=_joint_spec(tmp_path))


def test_a_trajectory_config_ignores_the_spec_partition(tmp_path):
    """An entropy experiment's training shares its system.yaml with the joint run;
    the partition must not leak into a single-trajectory model (whose K may differ,
    and which has no blocks to take a class from)."""
    from entrovamp.train import build_datamodule, build_model_config

    _write_dump(tmp_path / "toy.dump", n_frames=20, n_side=2)
    spec = _joint_spec(tmp_path)
    cfg = {"data": {"lag": 1, "xyz_files": ["toy.dump"], "data_root": str(tmp_path),
                    "type_map": {1: 13}},
           "model": {"num_states_per_element": {"Al": 2}}, "training": {"num_workers": 0}}
    dm = build_datamodule(cfg)
    dm.setup()
    assert "phase_partition" not in build_model_config(cfg, dm, spec=spec)["loss"]


def test_has_validation_reads_val_frac_for_a_joint_config():
    assert has_validation({"data": {"npz_path": "j.npz"}})
    assert not has_validation({"data": {"npz_path": "j.npz", "val_frac": 0.0}})


def test_an_npz_whose_block_names_disagree_with_the_spec_is_refused(tmp_path):
    """The reviewer's case: the npz says [solid, liquid], system.yaml lists
    [liquid, solid]. Codes are 0..n-1 on both sides, so only the names can tell;
    accepting it would give block 0 (solid atoms) the liquid class [0, 1, 2]."""
    from test_joint_datamodule import _write_npz

    from entrovamp.train import build_datamodule, build_model_config

    cfg = _joint_cfg(_write_npz(tmp_path / "j.npz", lengths=(60, 40),
                                names=("solid", "liquid")))
    dm = build_datamodule(cfg)
    dm.setup()
    with pytest.raises(ValueError, match=r"\['solid', 'liquid'\].*\['liquid', 'solid'\]"):
        build_model_config(cfg, dm, spec=_joint_spec(tmp_path))


def test_an_npz_without_block_names_warns_that_the_order_is_trusted(tmp_path):
    from test_joint_datamodule import _write_npz

    from entrovamp.train import build_datamodule, build_model_config

    cfg = _joint_cfg(_write_npz(tmp_path / "j.npz", lengths=(60, 40)))
    dm = build_datamodule(cfg)
    dm.setup()
    with pytest.warns(UserWarning, match="TRUSTED, not checked"):
        loss = build_model_config(cfg, dm, spec=_joint_spec(tmp_path))["loss"]
    assert loss["phase_partition"] == [[0, 1, 2], [3]]


# ── a trajectory too short for the lag ───────────────────────────────────
def _short_cfg(lag):
    return {
        "data": {"lag": lag, "train_ratio": 0.8, "split_mode": "time"},
        "model": {"num_states_per_element": {"Al": 2}, "use_pbc": True,
                  "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                          "num_rbf": 8, "max_radius": 5.0}},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 1,
                     "accelerator": "cpu", "devices": 1, "task_name": "toy",
                     "enable_progress_bar": False},
    }


@pytest.mark.parametrize("lag", [32, 40])
def test_a_lag_no_training_pair_fits_is_refused_before_the_trainer(tmp_path, monkeypatch,
                                                                   lag):
    """40 frames, train_ratio 0.8: the training split is 32 frames, so a lag of 32 or
    more forms no (t, t + lag) pair. That is refused before the trainer starts, saying
    what is wrong and what to change, not as torch's "num_samples should be a positive
    integer value"; no run folder is made."""
    import lightning as L

    from entrovamp.train import run_training

    def never(*a, **k):
        raise AssertionError("the trainer was built")
    monkeypatch.setattr(L, "Trainer", never)
    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    with pytest.raises(ValueError) as exc:
        run_training(_short_cfg(lag), checkpoint_dir=tmp_path / "ckpts",
                     spec=_spec(tmp_path), phase="solid")
    msg = str(exc.value)
    assert msg.startswith(f"no training pair: data.lag ({lag} frames) must be shorter "
                          f"than the training split (32 frames: data.train_ratio 0.8 x "
                          f"40 frames)"), msg
    assert "lower data.lag" in msg and "num_samples" not in msg, msg
    assert not (tmp_path / "ckpts").exists()


def test_the_command_says_it_in_one_line_without_the_trainers_banners(tmp_path, capfd):
    from entrovamp import cli

    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    _spec(tmp_path)
    cfg = {**_short_cfg(32), "system": str(tmp_path / "system.yaml"), "phase": "solid",
           "checkpoint_dir": str(tmp_path / "ckpts")}
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", "-c", str(path)])
    assert str(exc.value).startswith("entrovamp train: no training pair: data.lag (32 "
                                     "frames)"), exc.value
    err = capfd.readouterr().err
    assert "GPU available" not in err and "Tip:" not in err, err


def test_lightnings_advertisement_is_dropped_by_the_command(caplog):
    """The trainer's "Tip: ... try installing" lines are an advertisement, not a
    message about the run: the command filters them; other lines pass."""
    import logging

    from lightning.pytorch.utilities.rank_zero import rank_zero_info

    from entrovamp import cli
    cli._quiet_lightning_tips()
    cli._quiet_lightning_tips()                       # idempotent
    with caplog.at_level(logging.INFO):
        rank_zero_info("\N{ELECTRIC LIGHT BULB} Tip: For seamless cloud logging, try "
                       "installing [x](https://x)")
        rank_zero_info("GPU available: False, used: False")
    said = [r.getMessage() for r in caplog.records]
    assert not [m for m in said if "Tip:" in m], said
    assert "GPU available: False, used: False" in said, said
