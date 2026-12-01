"""Encode a trajectory into per-element state probabilities.

A trained checkpoint and a trajectory in, an ``encode_<key>.npz`` out in the layout
:class:`entrovamp.data.EncodeCache` reads; every estimator downstream works off that file.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from ._refusal import ConfigKeyError
from .data.dataset import load_xyz_trajectories
from .data.encode_cache import TrajectoryFiles
from .models import PerSiteVAMPNet
from .paths import resolve
from .runs import ENCODE_CACHE, MODELS, prepare

_PROBS_PREFIX = "probs__"


def cache_key(ckpt_path: str | Path, traj_files: list[str],
              max_frames: int | None) -> str:
    """A 12-character digest of the checkpoint path, the trajectory files (name, size, mtime)
    and the frame cap. Moving a checkpoint changes it; the ``model`` block does not (the
    architecture comes from the checkpoint)."""
    h = hashlib.sha1()
    h.update(str(ckpt_path).encode())
    for f in traj_files:
        p = Path(f)
        stat = p.stat() if p.is_file() else None
        h.update(f"{p.name}:{stat.st_size if stat else 0}:"
                 f"{int(stat.st_mtime) if stat else 0}".encode())
    h.update(str(max_frames).encode())
    return h.hexdigest()[:12]


def load_model(ckpt_path: str | Path, device: str = "cpu") -> PerSiteVAMPNet:
    """Rebuild the trained model from a Lightning checkpoint, weights and all."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    if "hyper_parameters" not in ckpt or "state_dict" not in ckpt:
        raise ConfigKeyError(
            f"{ckpt_path} has keys {sorted(ckpt)[:8]}...; expected a Lightning "
            f"checkpoint with 'hyper_parameters' and 'state_dict'")
    model = PerSiteVAMPNet(dict(ckpt["hyper_parameters"]))
    weights = {k[len("model."):]: v for k, v in ckpt["state_dict"].items()
               if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    hard_missing = [k for k in missing
                    if not (k.startswith("head._mask_") or k == "head._flat_index")]
    if hard_missing or unexpected:
        raise RuntimeError(
            f"{ckpt_path} does not match the architecture in its own config: "
            f"missing={hard_missing}, unexpected={unexpected}")
    return model.to(device).eval()


@torch.no_grad()
def encode_trajectory(model: PerSiteVAMPNet, positions: np.ndarray,
                      cells: np.ndarray, batch_size: int = 64,
                      device: str = "cpu") -> dict[str, np.ndarray]:
    """Per-element soft state assignments for every frame: ``positions`` (T, N*3) or
    (T, N, 3), ``cells`` (T, 3, 3) -> ``{element: (T, N_e, K_e) float32}``."""
    positions = np.asarray(positions, dtype=np.float32).reshape(len(positions), -1)
    cells = np.asarray(cells, dtype=np.float32)
    out: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(positions), batch_size):
        x = torch.from_numpy(positions[start:start + batch_size]).to(device)
        box = torch.from_numpy(cells[start:start + batch_size]).to(device)
        probs = model(x.float(), box=box.float())
        for symbol, p in probs.items():
            out.setdefault(symbol, []).append(p.cpu().numpy().astype(np.float32))
    return {symbol: np.concatenate(chunks, axis=0) for symbol, chunks in out.items()}


def _own_run_folder(ckpt_path: Path) -> tuple[bool, str]:
    """Whether ``<ckpt>/../..`` is a run folder this encode may add output folders to, and if
    not, why: the checkpoint is in ``<run>/models/``, neither ``<run>`` nor its ``models/`` is a
    symlink (a symlinked ancestor is fine), and ``<run>`` is writable."""
    if ckpt_path.parent.name != MODELS:
        return False, f"the checkpoint is not in a {MODELS}/ folder"
    folder = Path(os.path.abspath(ckpt_path.parent.parent))
    if folder.is_symlink():
        return False, f"the run folder {folder} is a symlink"
    if (folder / MODELS).is_symlink():
        return False, f"{folder / MODELS} is a symlink"
    if not os.access(folder, os.W_OK):
        return False, f"{folder} is not writable"
    return True, ""


def _check_atoms(model: PerSiteVAMPNet, atomic_numbers, source) -> None:
    """Refuse a trajectory whose atoms are not, in order, the ones the model was trained on
    (the head reads atoms by position)."""
    trained = model.atomic_numbers.cpu().numpy().astype(np.int64)
    given = np.asarray(atomic_numbers, dtype=np.int64)
    if not np.array_equal(trained, given):
        if trained.shape == given.shape:
            bad = np.flatnonzero(trained != given)
            what = (f"{bad.size} of the {given.size} atoms have another element; the "
                    f"first, atom row {bad[0]}, is Z = {given[bad[0]]} here and "
                    f"Z = {trained[bad[0]]} in the checkpoint")
        else:
            what = (f"the trajectory has {given.size} atoms, the checkpoint "
                    f"{trained.size}")
        raise ValueError(
            f"the trajectory's atomic_numbers (from {source}) are not the checkpoint's: "
            f"{what}. The model reads atoms by position, so it would label the wrong "
            f"ones. For a dump, check that encode.yaml's data.type_map is the type map "
            f"the model was trained with (system.yaml's); and that this is the system "
            f"the model was trained on")


@torch.no_grad()
def encode_files(model: PerSiteVAMPNet, files: TrajectoryFiles,
                 max_frames: int | None = None, batch_size: int = 64,
                 device: str = "cpu") -> tuple[dict[str, np.ndarray], list[int]]:
    """:func:`encode_trajectory` over trajectory ``.npz`` files, one trajectory in the order
    given, read batch by batch; ``max_frames`` caps each file. Returns the probabilities and
    the frames taken from each file."""
    _check_atoms(model, files.atomic_numbers, files.paths[0])
    lengths = [n if max_frames is None else min(n, int(max_frames))
               for n in files.lengths]
    spans = []                       # (first row in the file list, frames taken)
    offset = 0
    for n_file, n_take in zip(files.lengths, lengths):
        spans.append((offset, n_take))
        offset += n_file
    rows = np.concatenate([np.arange(a, a + n) for a, n in spans]) if spans else []
    out: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(rows), batch_size):
        chosen = rows[start:start + batch_size]
        # contiguous runs of rows, so a per-file cap never reads the frames it skips
        runs = np.split(chosen, np.flatnonzero(np.diff(chosen) != 1) + 1)
        x = np.concatenate([files.rows("positions", r[0], r[-1] + 1) for r in runs])
        box = np.concatenate([files.rows("cells", r[0], r[-1] + 1) for r in runs])
        probs = encode_trajectory(model, x, box, batch_size=len(chosen), device=device)
        for symbol, p in probs.items():
            out.setdefault(symbol, []).append(p)
    return ({symbol: np.concatenate(chunks, axis=0) for symbol, chunks in out.items()},
            lengths)


def run_encode(config: dict, device: str = "cpu") -> Path:
    """Encode a trajectory with a trained checkpoint and write the cache; returns its path.

    Config: ``checkpoint`` and exactly one of ``data.xyz_files`` (files to parse) or
    ``data.traj_npz`` (parsed arrays, in trajectory order), both relative to ``data.data_root``;
    optional ``data.type_map``, ``data.max_frames`` (per file), ``data.contiguous``, ``out_dir``
    (default ``<run>/encode_cache/``) and ``batch_size``. A run's first encode into its own
    ``encode_cache/`` also prepares its ``diagnose/`` and ``entropy/`` folders.
    """
    data_cfg = config.get("data") or {}
    for key in ("checkpoint",):
        if config.get(key) is None:
            raise ConfigKeyError(f"encode config must specify {key!r}")
    if bool(data_cfg.get("xyz_files")) == bool(data_cfg.get("traj_npz")):
        raise ConfigKeyError("encode config must specify exactly one of data.xyz_files "
                             "(files to parse) and data.traj_npz (parsed trajectory arrays)")

    ckpt_path = Path(config["checkpoint"])
    data_root = str(resolve(data_cfg.get("data_root", ".")))
    contiguous = bool(data_cfg.get("contiguous", False))
    model = load_model(ckpt_path, device=device)
    batch_size = config.get("batch_size", 64)

    if data_cfg.get("traj_npz"):
        names = [str(f) for f in data_cfg["traj_npz"]]
        files = TrajectoryFiles([Path(data_root) / f for f in names])
        probs, traj_lengths = encode_files(model, files,
                                           max_frames=data_cfg.get("max_frames"),
                                           batch_size=batch_size, device=device)
        if contiguous and len(traj_lengths) > 1:
            traj_lengths = [int(sum(traj_lengths))]
    else:
        names = list(data_cfg["xyz_files"])
        type_map = data_cfg.get("type_map")
        if type_map is not None:
            type_map = {int(k): int(v) for k, v in type_map.items()}
        positions, atomic_numbers, cells, traj_lengths = load_xyz_trajectories(
            data_root=data_root, xyz_files=names,
            type_map=type_map, max_frames_per_file=data_cfg.get("max_frames"),
            contiguous=contiguous, cache_dir=data_cfg.get("cache_dir"))
        _check_atoms(model, atomic_numbers, Path(data_root) / names[0])
        probs = encode_trajectory(model, positions, cells,
                                  batch_size=batch_size, device=device)

    key = cache_key(ckpt_path, [str(Path(data_root) / f) for f in names],
                    data_cfg.get("max_frames"))
    first_encode = False
    if "out_dir" in config:
        out_dir = Path(config["out_dir"])
    else:
        out_dir = ckpt_path.parent.parent / ENCODE_CACHE
        first_encode = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    if first_encode:
        own, why = _own_run_folder(ckpt_path)
        if own:
            prepare(ckpt_path.parent.parent)
        else:
            print(f"entrovamp encode: not preparing diagnose/ and entropy/ beside "
                  f"{out_dir}: {why}", file=sys.stderr)
    out_path = out_dir / f"encode_{key}.npz"

    symbols = sorted(probs)
    np.savez(
        out_path,
        **{f"{_PROBS_PREFIX}{s}": probs[s] for s in symbols},
        element_symbols=np.array(symbols),
        n_per_e_keys=np.array(symbols),
        n_per_e_values=np.array([probs[s].shape[1] for s in symbols], dtype=np.int64),
        traj_lengths=np.asarray(traj_lengths, dtype=np.int64),
        cache_key=np.array(key),
        checkpoint=np.array(ckpt_path.name),
        traj_files=np.array(names),
    )
    return out_path
