"""Checkpoint naming and selection. ``best-epoch045-loss-1.3602.ckpt`` holds the loss with its sign (-1.3602);
the best checkpoint is the smallest (most negative) loss, chosen only through :func:`pick_best`.
``last.ckpt`` and ``latest-epochNNN.ckpt`` carry no loss and are never candidates."""
from __future__ import annotations

import re
from pathlib import Path

_LOSS_RE = re.compile(r"loss(-?\d+\.\d+)")


def parse_loss(name: str) -> float:
    """The loss encoded in a checkpoint filename, sign included; ``ValueError`` without one."""
    m = _LOSS_RE.search(name)
    if m is None:
        raise ValueError(f"no loss field in checkpoint name: {name!r}")
    return float(m.group(1))


def pick_best(run_dir: str | Path) -> Path:
    """The checkpoint in ``run_dir`` with the smallest loss; a tie (4 decimals) goes to the first in name order,
    the earliest epoch. ``FileNotFoundError`` without a loss-tagged checkpoint."""
    return tied_best(run_dir)[0]


def tied_best(run_dir: str | Path) -> list[Path]:
    """Every loss-tagged checkpoint in ``run_dir`` at the smallest loss, sorted by name (more than one: a tie)."""
    run_dir = Path(run_dir)
    cands = [p for p in run_dir.glob("*.ckpt") if _LOSS_RE.search(p.name)]
    if not cands:
        raise FileNotFoundError(f"no loss-tagged checkpoints under {run_dir}")
    best = min(parse_loss(p.name) for p in cands)
    return sorted((p for p in cands if parse_loss(p.name) == best), key=lambda p: p.name)
