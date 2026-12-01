"""Time-lagged trajectory dataset for periodic supercells (:class:`TimeLaggedDataset`).

Reads .xyz / .extxyz through ASE and LAMMPS .dump through :mod:`entrovamp.data.lammps_dump`. Pairs never
straddle a trajectory boundary, and each frame's 3x3 cell (rows a, b, c) travels with its positions.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import ase.io
import numpy as np
import torch
from ase.data import chemical_symbols
from torch.utils.data import Dataset

from ..paths import resolve


def _file_format(path: str) -> str | None:
    """Best-effort ASE format hint from the extension (None = let ASE guess)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xyz", ".extxyz"):
        return "extxyz"
    if ext == ".dump":
        return "lammps-dump-text"
    return None


def _cell_matrix_from_ase(cell) -> np.ndarray:
    """3x3 lattice matrix (rows = lattice vectors) from an ASE cell or its 3-vector form."""
    arr = np.asarray(cell, dtype=np.float32)
    if arr.shape == (3, 3):
        return arr
    if arr.shape == (3,):
        return np.diag(arr).astype(np.float32)
    raise ValueError(f"Unexpected cell shape {arr.shape}")


def _cache_path(data_root: str | Path, fname: str, max_frames: int | None = None,
                cache_dir: str | Path | None = None) -> str:
    """Cache file for a parsed trajectory: beside it, or in ``cache_dir`` with a hash of its real path
    in the name (two ``traj.dump`` of different roots, or a re-pointed link, must not share a cache)."""
    base = os.path.splitext(fname)[0]
    suffix = f".n{max_frames}" if max_frames else ""
    if cache_dir is None:
        return os.path.join(str(data_root), f".cache_{base}{suffix}.npz")
    source = os.path.realpath(os.path.join(str(data_root), fname))
    tag = hashlib.sha256(source.encode()).hexdigest()[:12]
    return os.path.join(str(cache_dir), f".cache_{base}.{tag}{suffix}.npz")


def _in_md_results(folder: str) -> bool:
    """``folder`` is inside a repository's ``md/<system>/results/`` (links only: no cache written)."""
    parts = Path(os.path.abspath(folder)).parts
    return any(parts[i] == "md" and parts[i + 2] == "results"
               for i in range(len(parts) - 2))


def _type_map_fingerprint(type_map: dict | None) -> np.ndarray:
    """Sorted ``(type, Z)`` pairs of ``type_map``; a cache parsed with another map is redone."""
    if type_map is None:
        return np.zeros((0, 2), dtype=np.int64)
    items = sorted((int(k), int(v)) for k, v in type_map.items())
    return np.asarray(items, dtype=np.int64)


def load_xyz_trajectories(
    data_root: str | Path,
    xyz_files: str | list[str],
    type_map: dict | None = None,
    max_frames_per_file: int | None = None,
    use_cache: bool = True,
    contiguous: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Load trajectory files: ``(positions (F, N*3) float32, atomic_numbers (N,) int64, cells (F, 3, 3)
    float32, traj_lengths)``.

    ``data_root`` is resolved through :mod:`entrovamp.paths`; ``type_map`` (``{lammps_type: Z}``) is
    required for .dump files. ``contiguous=True`` declares the files consecutive segments of one run
    (one ``traj_lengths`` entry); leave it False for replicas and for files that overlap in time. The
    parse is cached atomically in ``.cache_<name>[.n<max>].npz`` beside the file or in ``cache_dir``
    (never written inside ``md/<system>/results/``); a stale or unreadable cache is re-parsed.
    """
    if isinstance(xyz_files, str):
        xyz_files = [xyz_files]

    data_root = str(resolve(data_root))

    all_positions = []
    all_cells = []
    traj_lengths: list[int] = []
    atomic_numbers = None

    # every LAMMPS type (1-based) up to the largest needs an element
    if type_map is not None:
        specorder = [None] * max(type_map.keys())
        for t, z in type_map.items():
            specorder[t - 1] = chemical_symbols[int(z)]
        if any(s is None for s in specorder):
            missing = [i + 1 for i, s in enumerate(specorder) if s is None]
            raise ValueError(f"type_map missing entries for LAMMPS types {missing}")

    cache_fp = _type_map_fingerprint(type_map)
    for fname in xyz_files:
        path = os.path.join(data_root, fname)
        cache = _cache_path(data_root, fname, max_frames_per_file, cache_dir)

        cache_valid = (
            use_cache
            and os.path.exists(cache)
            and os.path.getmtime(cache) >= os.path.getmtime(path)
        )
        if cache_valid:
            # a half-written cache is a truncated zip: re-parse instead of crashing
            try:
                d = np.load(cache)
                stored_fp = d["type_map_fp"] if "type_map_fp" in d.files else None
                has_cells = "cells" in d.files
                if stored_fp is not None and has_cells:
                    d["positions"].shape      # force the payload to be readable
            except Exception as exc:          # BadZipFile, EOFError, OSError, ...
                logging.warning(f"  cache {cache} unreadable ({exc!r}); re-parsing")
                cache_valid = False
            else:
                if stored_fp is None or not np.array_equal(stored_fp, cache_fp):
                    logging.info(
                        f"  cache {cache} type_map mismatch (or legacy cache); re-parsing"
                    )
                    cache_valid = False
                elif not has_cells:
                    logging.info(f"  cache {cache} pre-triclinic format; re-parsing")
                    cache_valid = False

        if cache_valid:
            logging.info(f"Loading cached {cache}")
            positions = d["positions"]
            cells = d["cells"]
            file_atomic_numbers = d["atomic_numbers"]
            traj_len = positions.shape[0]
        else:
            fmt = _file_format(path)
            if fmt == "lammps-dump-text":
                if type_map is None:
                    raise ValueError(
                        f"LAMMPS dump '{fname}' requires type_map "
                        f"({{lammps_type: atomic_number}}); it comes from the "
                        f"experiment configuration"
                    )
                logging.info(f"Parsing {path} via fast LAMMPS reader")
                from .lammps_dump import parse_lammps_dump
                parsed = parse_lammps_dump(
                    path, type_map=type_map, max_frames=max_frames_per_file,
                )
                positions = parsed["positions"]
                file_atomic_numbers = parsed["atomic_numbers"]
                cells = parsed["cells"]
                traj_len = positions.shape[0]
            else:
                logging.info(f"Parsing {path} via ASE")
                index = f":{int(max_frames_per_file)}" if max_frames_per_file else ":"
                atoms_list = (ase.io.read(path, index=index, format=fmt)
                              if fmt else ase.io.read(path, index=index))
                traj_len = len(atoms_list)
                file_atomic_numbers = atoms_list[0].get_atomic_numbers().astype(np.int64)
                positions = np.stack(
                    [a.get_positions().astype(np.float32).flatten() for a in atoms_list],
                    axis=0,
                )
                cells = np.stack(
                    [_cell_matrix_from_ase(a.get_cell()) for a in atoms_list],
                    axis=0,
                )
            if use_cache and cache_dir is None and _in_md_results(os.path.dirname(cache)):
                logging.warning(f"  not caching {fname}: its folder is in an md/<system>/"
                                f"results/ (links only); set data.cache_dir to cache it")
            elif use_cache:
                # atomic: a concurrent reader never sees a partial zip under the final name
                tmp = f"{cache}.{os.getpid()}.tmp"
                try:
                    os.makedirs(os.path.dirname(cache), exist_ok=True)
                    with open(tmp, "wb") as fh:
                        np.savez(fh,
                                 positions=positions, cells=cells,
                                 atomic_numbers=file_atomic_numbers,
                                 type_map_fp=cache_fp)
                    os.replace(tmp, cache)
                    logging.info(f"  cached -> {cache}")
                except OSError as exc:
                    logging.warning(f"  cache write failed ({exc}); continuing without cache")
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

        if atomic_numbers is None:
            atomic_numbers = file_atomic_numbers

        traj_lengths.append(int(traj_len))
        all_positions.append(positions)
        all_cells.append(cells)
        logging.info(f"  {fname}: {traj_len} frames, {len(atomic_numbers)} atoms")

    positions = np.concatenate(all_positions, axis=0)
    cells = np.concatenate(all_cells, axis=0)
    if contiguous and len(traj_lengths) > 1:
        logging.info(f"  contiguous: {len(traj_lengths)} files -> one trajectory "
                     f"of {sum(traj_lengths)} frames")
        traj_lengths = [int(sum(traj_lengths))]
    logging.info(f"Total: {positions.shape[0]} frames, {len(atomic_numbers)} atoms")

    return positions, atomic_numbers, cells, traj_lengths


class TimeLaggedDataset(Dataset):
    """Time-lagged pairs ``(x_t, x_tlag, traj_id, cell_t, cell_tlag)``, enumerated per trajectory.

    Cells are (3, 3), rows the lattice vectors; zeros when ``boxes`` is None (no PBC).
    """

    def __init__(
        self,
        data: np.ndarray,
        traj_lengths: list[int],
        lag: int = 1,
        boxes: np.ndarray | None = None,
    ):
        assert sum(traj_lengths) == len(data), (
            f"traj_lengths sum {sum(traj_lengths)} != data length {len(data)}"
        )
        if boxes is not None:
            assert len(boxes) == len(data), (
                f"boxes length {len(boxes)} != data length {len(data)}"
            )

        self.data = (torch.from_numpy(data).float()
                     if isinstance(data, np.ndarray) else data.float())
        if boxes is None:
            self.boxes = torch.zeros(len(self.data), 3, 3, dtype=torch.float32)
        else:
            self.boxes = (torch.from_numpy(boxes).float()
                          if isinstance(boxes, np.ndarray) else boxes.float())
        self.lag = lag

        self.pairs = []
        traj_ids = []
        offset = 0
        for traj_idx, length in enumerate(traj_lengths):
            n_valid = length - lag
            if n_valid > 0:
                for i in range(n_valid):
                    self.pairs.append((offset + i, offset + i + lag))
                    traj_ids.append(traj_idx)
            offset += length
        self.traj_ids = torch.LongTensor(traj_ids)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx):
        i_t, i_tlag = self.pairs[idx]
        return (
            self.data[i_t], self.data[i_tlag], self.traj_ids[idx],
            self.boxes[i_t], self.boxes[i_tlag],
        )
