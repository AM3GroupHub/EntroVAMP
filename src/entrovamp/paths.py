"""Data-root and run-folder resolution; no absolute path is hard-coded in the package.

The data root is ``$ENTROVAMP_DATA``, else ``data_root`` of the nearest ``data_roots.yaml`` above
the working directory, else ``data/tiny`` in a source checkout (the working directory in an
installed package). Run folders resolve under :func:`runs_root`: ``$ENTROVAMP_RUNS``, else
``checkpoints/`` beside the repository (``./checkpoints`` in an installed package)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
#: True in a source checkout; in an installed package ``_REPO`` is site-packages' parent.
_IN_CHECKOUT = (_REPO / "pyproject.toml").is_file() and (_REPO / "src" / "entrovamp").is_dir()
_BUNDLED_TINY = _REPO / "data" / "tiny"
_REPO_CHECKPOINTS = _REPO / "checkpoints"


def _find_yaml(start: Path) -> Path | None:
    """Nearest ``data_roots.yaml`` at or above ``start``, or None."""
    for d in [start, *start.parents]:
        cand = d / "data_roots.yaml"
        if cand.is_file():
            return cand
    return None


def data_root() -> Path:
    """The active data root (precedence in the module docstring)."""
    env = os.environ.get("ENTROVAMP_DATA")
    if env:
        return Path(env)
    cfg = _find_yaml(Path.cwd())
    if cfg is not None:
        loaded = yaml.safe_load(cfg.read_text()) or {}
        if loaded.get("data_root"):
            return Path(loaded["data_root"])
    return _BUNDLED_TINY if _IN_CHECKOUT else Path.cwd()


def resolve(p: str | Path) -> Path:
    """Absolute paths pass through; relative paths are joined onto :func:`data_root`."""
    p = Path(p)
    return p if p.is_absolute() else data_root() / p


def runs_root() -> Path:
    """Where run folders live: ``$ENTROVAMP_RUNS``, else ``<repository>/checkpoints`` in
    a source checkout, ``./checkpoints`` in an installed package."""
    env = os.environ.get("ENTROVAMP_RUNS")
    if env:
        return Path(env)
    return _REPO_CHECKPOINTS if _IN_CHECKOUT else Path.cwd() / "checkpoints"


def resolve_run(rel: str | Path) -> Path:
    """A run folder: absolute paths pass through; relative paths (``<system>/<run>``)
    are joined onto :func:`runs_root`."""
    rel = Path(rel)
    return rel if rel.is_absolute() else runs_root() / rel
