"""Training probes for tests/unit/test_training_regression.py.

``steps_from_config``: a model built at seed 0 from a config, optionally warm-started, then a few
AdamW steps on fixed synthetic batches. ``source_warm_start``: the research code's warm-start
filter, transcribed, run beside ``entrovamp.train.runner.load_warm_start``.

Run as a script, it runs ``entrovamp train`` on one config for N optimizer steps; a callback
added to ``lightning.Trainer`` records each level (data hashes, split, pairs, batches as global
frame indices found by content, initial and final tensor hashes, per-step loss / lr / grad norm,
optimizer and Trainer settings) and stops the run after step N::

    python tests/_training_probe.py --config run.yaml --steps 5 --out new.json --dump new.pt
"""
import argparse
import copy
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch

# The research code's warm-start lines, transcribed (inline in its training script).
SOURCE_WARM_START = """\
own = model.state_dict()
resized = [k for k, v in sd.items() if k in own and own[k].shape != v.shape]
bad = [k for k in resized if not k.startswith('model.head.heads.')]
if bad:
    raise RuntimeError(f'--init_from shape mismatch outside the heads: {bad[:5]}')
sd = {k: v for k, v in sd.items() if k not in resized}
missing, unexpected = model.load_state_dict(sd, strict=False)
"""


def source_warm_start(model: torch.nn.Module, sd: dict) -> dict:
    """Run SOURCE_WARM_START on ``model`` and report as ``load_warm_start`` does."""
    ns = {"model": model, "sd": sd}
    exec(SOURCE_WARM_START, ns)          # one namespace: the comprehensions must see `own`
    return {"loaded": len(ns["sd"]) - len(ns["unexpected"]), "missing": list(ns["missing"]),
            "unexpected": list(ns["unexpected"]), "resized": ns["resized"]}


def _clone(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def steps_from_config(Mod, a, warm_start):
    """Build the model from a config, optionally warm-start it, and take ``a.steps`` AdamW steps
    (one synthetic batch each, rng 12345; no LR schedule or gradient clipping)."""
    import yaml
    config = yaml.safe_load(Path(a.config).read_text())
    torch.manual_seed(0)
    module = Mod(config)
    own_draw = _clone(module)
    torch.save(own_draw, a.init_state)
    shared = module.state_dict()
    same_draw = all(torch.equal(own_draw[k], shared[k]) for k in shared)

    report = None
    if a.init_from:
        sd = torch.load(a.init_from, map_location="cpu", weights_only=False)["state_dict"]
        report = warm_start(module, sd)
    loaded_state = _clone(module)

    rng = np.random.default_rng(12345)
    N, B, L = len(config["atomic_numbers"]), a.batch, a.box
    box = torch.as_tensor(np.tile(np.eye(3) * L, (B, 1, 1)), dtype=torch.float32)
    traj = torch.zeros(B, dtype=torch.long)
    batches = []
    for _ in range(a.steps):
        x_t = torch.as_tensor(rng.random((B, N, 3)) * L, dtype=torch.float32)
        x_tlag = torch.as_tensor(rng.random((B, N, 3)) * L, dtype=torch.float32)
        batches.append((x_t, x_tlag, traj, box, box))

    module.eval()
    with torch.no_grad():
        encoder_out = module.model.encoder(batches[0][0], box=box).clone()

    module.train()
    opt = torch.optim.AdamW(module.parameters(), lr=module.learning_rate,
                            weight_decay=module.weight_decay)
    losses, grad_norms = [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*self.log.*")    # no Trainer: logging is a no-op
        for i, batch in enumerate(batches):
            opt.zero_grad()
            loss = module.training_step(batch, i)
            loss.backward()
            grad_norms.append(float(torch.sqrt(sum((p.grad.detach() ** 2).sum()
                                                   for p in module.parameters()
                                                   if p.grad is not None))))
            opt.step()
            losses.append(float(loss.detach()))

    if a.dump:
        torch.save({"final": _clone(module), "loaded_state": loaded_state,
                    "encoder_out": encoder_out,
                    "parameters": [name for name, _ in module.named_parameters()]}, a.dump)
    return {"losses": losses, "grad_norms": grad_norms,
            "n_params": sum(p.numel() for p in module.parameters()),
            "init_is_own_seed0_draw": same_draw, "warm_start": report,
            "torch": torch.__version__}


# --------------------------------------------------------------- the real entry point
class StopAfterSteps(Exception):
    """Raised by the recorder after step N; not ``max_steps``, which would change the Trainer's schedule."""


def sha(arr) -> str:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def make_run_config(train_config: dict, dump: Path, data_dir: Path, checkpoint_dir: Path,
                    overrides: dict | None = None) -> dict:
    """A run config: no ``data.system`` / ``data.phase``, ``data_root`` a fresh folder linking
    ``dump``, ``training.checkpoint_dir`` only. ``overrides`` is ``{"section.key": value}``."""
    cfg = copy.deepcopy(train_config)
    data_dir.mkdir(parents=True, exist_ok=True)
    link = data_dir / Path(dump).name
    if not link.exists():
        link.symlink_to(Path(dump).resolve())
    data = cfg.setdefault("data", {})
    for key in ("system", "phase"):
        data.pop(key, None)
    data["data_root"] = str(data_dir)
    data["xyz_files"] = [link.name]
    cfg.pop("checkpoint_dir", None)
    cfg.setdefault("training", {})["checkpoint_dir"] = str(checkpoint_dir)
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg


def _pairs_of(ds, glob):
    """Global (t, t + lag) pairs of a TimeLaggedDataset or a Subset of one, and its frames."""
    from torch.utils.data import Subset
    if isinstance(ds, Subset):
        base, idx = ds.dataset, list(ds.indices)
    else:
        base, idx = ds, list(range(len(ds)))
    g = [glob(row) for row in base.data.numpy()]
    pairs = [[g[base.pairs[k][0]], g[base.pairs[k][1]]] for k in idx]
    frames = sorted(g) if not isinstance(ds, Subset) else sorted({f for p in pairs for f in p})
    return frames, pairs, [int(base.traj_ids[k]) for k in idx]


def _runs(frames):
    """[[start, stop), ...] runs of a sorted integer list."""
    out = []
    for f in frames:
        if out and out[-1][1] == f:
            out[-1][1] = f + 1
        else:
            out.append([f, f + 1])
    return out


def make_recorder(a, load_xyz):
    from lightning.pytorch.callbacks import Callback

    class Recorder(Callback):
        def __init__(self):
            self.rec = {"steps": [], "batches": [], "val": [], "torch": torch.__version__}
            self._index = None

        def setup(self, trainer, pl_module, stage):
            self.rec["rng_at_setup"] = sha(torch.get_rng_state())
            own = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}
            self.rec["init_own"] = {k: sha(v) for k, v in own.items()}
            if a.init_state_out:
                torch.save(own, a.init_state_out)
            dm = trainer.datamodule
            pos, z, cells, lengths = load_xyz(
                dm.data_root, dm.xyz_files, type_map=dm.type_map,
                max_frames_per_file=dm.max_frames_per_file, contiguous=dm.contiguous)
            pos = np.ascontiguousarray(pos, dtype=np.float32)
            index = {}
            for i, row in enumerate(pos):
                index.setdefault(row.tobytes(), i)
            self._index = index
            self.rec["data"] = {
                "n_frames": int(pos.shape[0]), "n_atoms": int(len(z)),
                "traj_lengths": [int(n) for n in lengths],
                "positions_sha256": sha(pos), "cells_sha256": sha(np.asarray(cells, np.float32)),
                "atomic_numbers_sha256": sha(np.asarray(z, np.int64)),
                "duplicate_frames": int(pos.shape[0] - len(index)),
            }
            self.rec["split"], self.rec["pairs"] = {}, {}
            for name in ("train", "val", "test"):
                ds = dm.datasets.get(name)
                if ds is None:
                    continue
                frames, pairs, traj = _pairs_of(ds, self._glob)
                self.rec["split"][name] = {"n_frames": len(frames), "runs": _runs(frames)}
                self.rec["pairs"][name] = {"n": len(pairs), "sha256": sha(np.asarray(pairs)),
                                           "pairs": pairs, "traj_ids": traj}

        def _glob(self, row) -> int:
            key = np.ascontiguousarray(row, dtype=np.float32).tobytes()
            if key not in self._index:
                raise KeyError("a batch row matches no frame of the trajectory")
            return self._index[key]

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            x_t, x_lag = batch[0].cpu().numpy(), batch[1].cpu().numpy()
            self.rec["batches"].append([[self._glob(r) for r in x_t],
                                        [self._glob(r) for r in x_lag]])
            self._step = {"epoch": int(trainer.current_epoch), "batch_idx": int(batch_idx),
                          "lr": [float(g["lr"]) for g in trainer.optimizers[0].param_groups],
                          "traj_ids": batch[2].cpu().tolist()}

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            sq = sum(float((p.grad.detach().double() ** 2).sum())
                     for p in pl_module.parameters() if p.grad is not None)
            self._step["grad_norm_before_clip"] = sq ** 0.5

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            self._step["loss"] = float(loss)
            self._step["global_step"] = int(trainer.global_step)
            self.rec["steps"].append(self._step)
            if len(self.rec["steps"]) >= a.steps:
                final = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}
                self.rec["final"] = {k: sha(v) for k, v in final.items()}
                if a.dump:
                    torch.save({"final": final,
                                "parameters": [n for n, _ in pl_module.named_parameters()]},
                               a.dump)
                raise StopAfterSteps()

        def on_validation_end(self, trainer, pl_module):
            v = trainer.callback_metrics.get("val/loss")
            self.rec["val"].append({"epoch": int(trainer.current_epoch),
                                    "sanity": bool(trainer.sanity_checking),
                                    "val_loss": None if v is None else float(v)})

    return Recorder()


def install(recorder):
    """Every ``L.Trainer(...)`` built after this carries ``recorder``."""
    import lightning

    base = lightning.Trainer

    class RecordingTrainer(base):
        def __init__(self, *args, **kwargs):
            kwargs["callbacks"] = list(kwargs.get("callbacks") or []) + [recorder]
            super().__init__(*args, **kwargs)

    lightning.Trainer = RecordingTrainer


def run_new(a):
    from entrovamp.cli import main as cli_main
    from entrovamp.data.dataset import load_xyz_trajectories
    rec = make_recorder(a, load_xyz_trajectories)
    install(rec)
    try:
        cli_main(["train", "-c", a.config])
    except StopAfterSteps:
        pass
    return rec.rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="the run config (see make_run_config)")
    ap.add_argument("--steps", type=int, default=5, help="optimizer steps to record")
    ap.add_argument("--out", required=True, help="the JSON record")
    ap.add_argument("--dump", help="torch.save the final state dict here")
    ap.add_argument("--init-state-out", help="save the entry point's own initial state here")
    ap.add_argument("--threads", type=int, default=1, help="torch.set_num_threads")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rec = run_new(a)
    if len(rec["steps"]) < a.steps:
        raise SystemExit(f"the run ended after {len(rec['steps'])} of {a.steps} steps")
    import yaml
    ckpt = Path(yaml.safe_load(Path(a.config).read_text())["training"]["checkpoint_dir"])
    rec["checkpoint_dir_files"] = sorted(
        str(p.relative_to(ckpt)).split("/", 1)[-1] for p in ckpt.rglob("*") if p.is_file())
    Path(a.out).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
