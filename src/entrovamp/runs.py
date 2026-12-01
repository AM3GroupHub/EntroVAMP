"""The run folder: one directory per trained model, holding everything about it.

The layout::

    <root>/<run_name>/
        models/*.ckpt               the checkpoints
        training_config.yaml        the config the run was trained with
        train.log                   the training's log
        encode_cache/encode_*.npz   per-atom state probabilities (``entrovamp encode``)
        diagnose/diagnosis.json     ``entrovamp diagnose``: are the states usable?
        diagnose/diagnosis.log      the same report, for a person to read
        entropy/entropy_<El>.json   ``entrovamp entropy``: the estimator ladder

``diagnose`` and ``entropy`` write here only when the config names no output path and the
folder has the output folder :func:`prepare` makes, so an archive is never written into. A
config's ``run_dir`` may name the folder or its ``encode_cache/``; :func:`run_folder` maps both.
"""
from __future__ import annotations

import os
from pathlib import Path

#: Subdirectory and file names of the layout above.
MODELS = "models"
TRAINING_CONFIG = "training_config.yaml"
TRAIN_LOG = "train.log"
ENCODE_CACHE = "encode_cache"
DIAGNOSE = "diagnose"
ENTROPY = "entropy"
DIAGNOSIS_JSON = "diagnosis.json"


def run_folder(run_dir: str | Path) -> Path:
    """The run folder of a config's ``run_dir``: itself, or the parent of an ``encode_cache/``.
    Pass a resolved path."""
    run_dir = Path(run_dir)
    return run_dir.parent if run_dir.name == ENCODE_CACHE else run_dir


def entropy_report_name(element: str) -> str:
    """File name of an element's entropy report inside ``entropy/``."""
    return f"entropy_{element}.json"


def default_diagnose_out(run_dir: str | Path) -> Path | None:
    """``<run>/diagnose/diagnosis.json``, or None when the run has no ``diagnose/``."""
    folder = run_folder(run_dir) / DIAGNOSE
    return folder / DIAGNOSIS_JSON if folder.is_dir() else None


def default_entropy_out(run_dir: str | Path, element: str) -> Path | None:
    """``<run>/entropy/entropy_<El>.json``, or None when the run has no ``entropy/``."""
    folder = run_folder(run_dir) / ENTROPY
    return folder / entropy_report_name(element) if folder.is_dir() else None


def claim_run_folder(root: str | Path, name: str) -> Path:
    """Create and return a new run folder ``<root>/<name>/``, else the first free
    ``<name>_2``, ``<name>_3``, ...; the exclusive ``mkdir`` makes two racing processes
    get different folders."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        folder = root / (name if n == 1 else f"{name}_{n}")
        try:
            folder.mkdir()
        except FileExistsError:
            n += 1
            continue
        return folder


def prepare(folder: str | Path) -> None:
    """Create the run folder's output folders ``diagnose/`` and ``entropy/``; refuses a
    symlink in their place (it could point into a read-only archive)."""
    folder = Path(folder)
    for sub in (DIAGNOSE, ENTROPY):
        target = folder / sub
        if target.is_symlink():
            raise FileExistsError(f"{target} is a symlink; the run folder's output "
                                  f"folders must be real directories")
        target.mkdir(parents=True, exist_ok=True)


def _link(target: Path, link: Path, created: list[str]) -> None:
    """``link -> target``; idempotent, never replaces anything but that same link."""
    if link.is_symlink():
        if Path(os.readlink(link)) == target:
            return
        raise FileExistsError(f"{link} already exists and points at "
                              f"{os.readlink(link)}, not {target}")
    if link.exists():
        raise FileExistsError(f"{link} already exists and is not a symlink; "
                              f"refusing to replace it")
    link.symlink_to(target)
    created.append(str(link))


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def link_run(source: str | Path, root: str | Path, name: str | None = None,
             encode_cache: bool = False, model_glob: str = "*.ckpt") -> dict:
    """Make ``<root>/<name>/`` a run folder whose files are symlinks into the run directory
    ``source`` (models from ``source/models/<model_glob>``, else ``source/<model_glob>``).

    ``models/`` and, with ``encode_cache=True``, ``encode_cache/`` are real directories of
    per-file links, so new output never lands in the source; link targets are absolute but
    not resolved. Idempotent; refuses a clashing file or link, a destination inside the
    source and a source with no model file. Returns ``{"run_folder", "source", "created",
    "missing"}``: the links this call made and the optional files the source lacks.
    """
    source = Path(os.path.abspath(source))
    models = source / MODELS
    flat = not models.is_dir()
    ckpts = sorted((source if flat else models).glob(model_glob))
    if not ckpts:
        raise FileNotFoundError(
            f"{source} is not a run directory: no {MODELS}/{model_glob}"
            + (f" and no {model_glob} at its top level" if flat else ""))
    dest = Path(os.path.abspath(root)) / (name or source.name)
    if _is_within(dest.resolve(), source.resolve()):
        raise ValueError(f"{dest} is inside the source {source}; the linker never "
                         f"writes into a source run directory")

    created: list[str] = []
    missing: list[str] = []
    (dest / MODELS).mkdir(parents=True, exist_ok=True)
    for ckpt in ckpts:
        _link(ckpt, dest / MODELS / ckpt.name, created)
    for fname in (TRAINING_CONFIG, TRAIN_LOG):
        if (source / fname).is_file():
            _link(source / fname, dest / fname, created)
        else:
            missing.append(f"{fname}: not in {source}")
    if encode_cache:
        caches = sorted((source / ENCODE_CACHE).glob("*.npz"))
        if not caches:
            missing.append(f"{ENCODE_CACHE}/*.npz: not in {source}")
        else:
            if (dest / ENCODE_CACHE).is_symlink():
                raise FileExistsError(f"{dest / ENCODE_CACHE} is a symlink; it must be "
                                      f"a real directory of per-file links")
            (dest / ENCODE_CACHE).mkdir(exist_ok=True)
            for npz in caches:
                _link(npz, dest / ENCODE_CACHE / npz.name, created)
    prepare(dest)
    return {"run_folder": str(dest), "source": str(source), "created": created,
            "missing": missing}
