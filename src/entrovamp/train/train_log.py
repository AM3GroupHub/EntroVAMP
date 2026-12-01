"""``train.log``: what a training run did, in its run folder, as plain text in ``== section`` blocks written as
the run goes: the config, the split (frames and pairs per split, per block for a joint run), the model size, one
line per epoch with losses and learning rate, and the best checkpoint."""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import yaml
from lightning.pytorch.callbacks import Callback
from torch.utils.data import Subset

#: per-epoch metrics written before the per-element ones, in this order
_HEAD = ("train/loss", "val/loss")


def _split_rows(datamodule) -> list[tuple[str, str, int | None, int]]:
    """``(split, block label, frames, pairs)`` for every dataset; frames is None for a random split."""
    rows = []
    if hasattr(datamodule, "datasets_train"):                     # JointDataModule
        for split in ("train", "val", "test"):
            for b, ds in sorted(getattr(datamodule, f"datasets_{split}").items()):
                rows.append((split, f"block {b}", len(ds.data), len(ds)))
        return rows
    for split in ("train", "val", "test"):
        ds = datamodule.datasets.get(split)
        if ds is not None:
            rows.append((split, "", None if isinstance(ds, Subset) else len(ds.data),
                         len(ds)))
    return rows


def _fmt(value) -> str:
    v = float(value)
    return "nan" if math.isnan(v) else f"{v:.6f}"


def write_header(path: Path, run_name: str, config: dict, datamodule, model) -> None:
    """Start ``train.log`` with the run's name, its config, its data and its model."""
    lines = [f"# entrovamp train log",
             f"run        {run_name}",
             f"started    {datetime.now().isoformat(timespec='seconds')}",
             "== config (as trained; the same as training_config.yaml)",
             yaml.safe_dump(config, sort_keys=False).rstrip(),
             "== data"]
    if hasattr(datamodule, "n_atoms_by_block"):
        for b, n in sorted(datamodule.n_atoms_by_block.items()):
            lines.append(f"atoms      {n}  block {b}")
    else:
        lines.append(f"atoms      {datamodule.n_atoms}")
    for split, block, frames, pairs in _split_rows(datamodule):
        label = f"{split:<5s}" + (f"  {block}" if block else "")
        frames_txt = f"{frames} frames" if frames is not None else "random split"
        lines.append(f"split      {label}  {frames_txt}  {pairs} pairs")
    lines += ["== model",
              f"parameters {sum(p.numel() for p in model.parameters() if p.requires_grad)}",
              f"states     {dict(model.model.num_states_per_element)}",
              f"atoms/el   {dict(model.model.n_atoms_per_element())}",
              "== epochs"]
    # appended, never truncated: two runs started in the same second may share a folder
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def write_result(path: Path, best: Path | None, score=None) -> None:
    """Close ``train.log`` with the best checkpoint and its monitored score."""
    lines = ["== result",
             f"best checkpoint  {best if best else '(none)'}"]
    if score is not None:
        lines.append(f"best score       {_fmt(score)}")
    lines.append(f"finished   {datetime.now().isoformat(timespec='seconds')}")
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


class TrainLog(Callback):
    """Append one line per training epoch to ``train.log`` (rank 0 only): the epoch's train loss, the
    validation numbers the checkpoint callback monitors, and the learning rate at the end of the epoch."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        values = {}
        if "train/loss_epoch" in metrics:              # already reduced by Lightning
            values["train/loss"] = metrics["train/loss_epoch"]
        else:
            # compute() is a collective under DDP: every rank calls it
            metrics_dict = getattr(pl_module, "train_metrics", None)
            metric = metrics_dict["loss"] if metrics_dict is not None \
                and "loss" in metrics_dict else None
            if metric is not None and metric.update_count > 0:
                values["train/loss"] = metric.compute()
        if trainer.global_rank != 0:
            return
        if "val/loss" in metrics:
            values["val/loss"] = metrics["val/loss"]
        parts = [f"epoch {trainer.current_epoch:03d}"]
        parts += [f"{k} {_fmt(values[k])}" for k in _HEAD if k in values]
        lr = trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else None
        if lr is not None:
            parts.append(f"lr {lr:.3e}")
        parts += [f"{k} {_fmt(v)}" for k, v in sorted(metrics.items())
                  if k.startswith("val/") and k != "val/loss" and v.numel() == 1]
        with open(self.path, "a") as f:
            f.write("  ".join(parts) + "\n")
