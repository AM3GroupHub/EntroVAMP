"""Fast LAMMPS text-dump parser (``ITEM: ATOMS id type x y z [vx vy vz ...]``): :func:`parse_lammps_dump`.

Every frame is sorted by atom ``id``, so row i is the same atom in every frame (LAMMPS does not
guarantee the order). Unwrapped columns (``xu``) are preferred over wrapped ones. Cells are 3x3 with
the lattice vectors as rows, rebuilt from triclinic BOX BOUNDS (diagonal for an orthorhombic box).
"""
from __future__ import annotations

import mmap
import re
import multiprocessing as _mp

# The pool never forks: a fork after torch is imported deadlocks. forkserver/spawn re-import
# __main__, so a script that triggers the pool needs an `if __name__ == "__main__":` guard.
def _pool_context():
    for method in ("forkserver", "spawn"):
        try:
            return _mp.get_context(method)
        except ValueError:                       # method unavailable on this platform
            continue
    return _mp.get_context()


cpu_count = _mp.cpu_count
from pathlib import Path
from typing import Any

import numpy as np

_TIMESTEP_RE = re.compile(rb"ITEM: TIMESTEP")

# Column aliases, in preference order: unwrapped first, so lagged displacements do not jump a box length.
_POS_KEYS = (("xu", "x"), ("yu", "y"), ("zu", "z"))
_VEL_KEYS = (("vx",), ("vy",), ("vz",))


def _cell_from_bounds(
    xlo_b: float, xhi_b: float, xy: float,
    ylo_b: float, yhi_b: float, xz: float,
    zlo_b: float, zhi_b: float, yz: float,
) -> np.ndarray:
    """The 3x3 lattice matrix (rows a, b, c) from LAMMPS BOX BOUNDS values."""
    xlo = xlo_b - min(0.0, xy, xz, xy + xz)
    xhi = xhi_b - max(0.0, xy, xz, xy + xz)
    ylo = ylo_b - min(0.0, yz)
    yhi = yhi_b - max(0.0, yz)
    zlo, zhi = zlo_b, zhi_b
    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    return np.array(
        [[lx, 0.0, 0.0],
         [xy, ly, 0.0],
         [xz, yz, lz]],
        dtype=np.float32,
    )


def _find_columns(cols: list[str], need_velocities: bool) -> tuple:
    """``(id, type, x, y, z, vx, vy, vz, n_cols)`` column indices of an ``ITEM: ATOMS`` line.

    The velocity indices are -1 when velocities were not asked for.
    """
    try:
        id_col = cols.index("id")
        type_col = cols.index("type")
    except ValueError as exc:
        raise ValueError(f"dump missing 'id' or 'type' column: {cols}") from exc

    pos_cols = [next((cols.index(k) for k in alt if k in cols), None)
                for alt in _POS_KEYS]
    if None in pos_cols:
        raise ValueError(f"dump missing position columns: {cols}")

    if need_velocities:
        vel_cols = [next((cols.index(k) for k in alt if k in cols), None)
                    for alt in _VEL_KEYS]
        if None in vel_cols:
            raise ValueError(
                f"the dump has no vx vy vz columns (it has: {' '.join(cols)}); S_vib "
                f"needs velocities: write the dump with `id type xu yu zu vx vy vz`")
    else:
        vel_cols = [-1, -1, -1]

    return (id_col, type_col, *pos_cols, *vel_cols, len(cols))


def _parse_block(block: bytes, type_map: dict, column_indices, need_velocities: bool):
    """``(positions_flat, velocities, cell, atomic_numbers, timestep, column_indices)`` of one frame.

    ``column_indices`` is passed back in, so the ATOMS header is parsed once per worker.
    """
    header_end = block.find(b"ITEM: ATOMS")
    if header_end < 0:
        raise ValueError("frame missing 'ITEM: ATOMS'")

    header = block[:header_end].decode("ascii", "replace").split("\n")
    timestep = int(header[1])
    n_atoms = int(header[3])

    box_header = header[4] if len(header) > 4 else ""
    is_triclinic = all(t in box_header for t in ("xy", "xz", "yz"))

    if is_triclinic:
        p0, p1, p2 = (header[5].split(), header[6].split(), header[7].split())
        cell = _cell_from_bounds(
            float(p0[0]), float(p0[1]), float(p0[2]),
            float(p1[0]), float(p1[1]), float(p1[2]),
            float(p2[0]), float(p2[1]), float(p2[2]),
        )
    else:
        edges = np.empty(3, dtype=np.float32)
        for ax in range(3):
            parts = header[5 + ax].split()
            edges[ax] = float(parts[1]) - float(parts[0])
        cell = np.diag(edges).astype(np.float32)

    atoms_line_end = block.find(b"\n", header_end)
    if column_indices is None:
        cols = block[header_end:atoms_line_end].decode("ascii").split()[2:]
        column_indices = _find_columns(cols, need_velocities)

    id_col, type_col, x_col, y_col, z_col, vx_col, vy_col, vz_col, n_cols = column_indices
    arr = np.fromstring(block[atoms_line_end + 1:], sep=" ", dtype=np.float64)
    expected = n_atoms * n_cols
    if arr.size < expected:
        raise ValueError(f"parsed {arr.size} numbers, expected {expected}")
    arr = arr[:expected].reshape(n_atoms, n_cols)
    arr = arr[np.argsort(arr[:, id_col].astype(np.int64))]   # reference id order

    types = arr[:, type_col].astype(np.int64)
    missing = sorted(set(int(t) for t in np.unique(types)) - set(type_map))
    if missing:
        raise ValueError(f"LAMMPS type(s) {missing} have no element in the type map "
                         f"{dict(type_map)}; add them to system.yaml's type_map (and "
                         f"encode.yaml's data.type_map)")
    atomic_numbers = np.array([type_map[int(t)] for t in types], dtype=np.int64)
    pos = arr[:, [x_col, y_col, z_col]].astype(np.float32).reshape(-1)
    vel = (arr[:, [vx_col, vy_col, vz_col]].astype(np.float32)
           if need_velocities else None)
    return pos, vel, cell, atomic_numbers, timestep, column_indices


def _parse_frame_range(args):
    """Worker: parse k frames delimited by k+1 byte ``offsets``; ``args`` is
    ``(path, offsets, type_map, need_velocities, need_positions)``."""
    path, offsets, type_map, need_velocities, need_positions = args
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    n_frames = len(offsets) - 1
    positions_list: list[np.ndarray] = []
    velocities_list: list[np.ndarray] = []
    cells_list: list[np.ndarray] = []
    timesteps: list[int] = []
    atomic_numbers = None
    column_indices = None

    for fi in range(n_frames):
        block = mm[offsets[fi]:offsets[fi + 1]]
        pos, vel, cell, an, step, column_indices = _parse_block(
            block, type_map, column_indices, need_velocities,
        )
        if atomic_numbers is None:
            atomic_numbers = an
        if need_positions:
            positions_list.append(pos)
        cells_list.append(cell)
        timesteps.append(step)
        if vel is not None:
            velocities_list.append(vel)

    mm.close()
    return (
        np.stack(positions_list, axis=0) if positions_list else None,
        np.stack(velocities_list, axis=0) if velocities_list else None,
        np.stack(cells_list, axis=0),
        atomic_numbers,
        np.asarray(timesteps, dtype=np.int64),
    )


def parse_lammps_dump(
    path: str | Path,
    type_map: dict[int, int],
    max_frames: int | None = None,
    n_workers: int | None = None,
    need_velocities: bool = False,
    need_positions: bool = True,
) -> dict[str, Any]:
    """Parse a LAMMPS text dump into numpy arrays, every per-atom axis in atom-id order.

    ``type_map`` is ``{lammps_type: atomic_number}`` from the experiment's configuration. ``n_workers``
    defaults to 1 below 2000 frames, else ``min(8, cpu_count())``; pass 1 to parse in-process.
    Returns ``positions`` (n_frames, n_atoms * 3) float32 (unless ``need_positions`` is false),
    ``velocities`` (n_frames, n_atoms, 3) float32 (if ``need_velocities``), ``cells`` (n_frames, 3, 3)
    float32, ``atomic_numbers`` (n_atoms,) int64, ``timesteps`` (n_frames,) int64 (the LAMMPS step).
    """
    path = str(path)
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        starts = [m.start() for m in _TIMESTEP_RE.finditer(mm)]
        file_size = mm.size()
        mm.close()
    if not starts:
        raise ValueError(f"No 'ITEM: TIMESTEP' headers found in {path}")
    starts.append(file_size)

    n_total = len(starts) - 1
    if max_frames is not None:
        n_total = min(n_total, max_frames)
    starts = starts[:n_total + 1]

    if n_workers is None:
        n_workers = 1 if n_total < 2000 else min(8, cpu_count())
    n_workers = max(1, min(n_workers, n_total))

    if n_workers == 1:
        results = [_parse_frame_range((path, starts, type_map, need_velocities,
                                       need_positions))]
    else:
        chunks = []
        edges = np.linspace(0, n_total, n_workers + 1, dtype=int)
        for i in range(n_workers):
            sub = starts[edges[i]:edges[i + 1] + 1]
            if len(sub) >= 2:
                chunks.append((path, sub, type_map, need_velocities, need_positions))
        with _pool_context().Pool(processes=n_workers) as pool:
            results = pool.map(_parse_frame_range, chunks)

    out: dict[str, Any] = {
        "cells": np.concatenate([r[2] for r in results], axis=0),
        "atomic_numbers": results[0][3],
        "timesteps": np.concatenate([r[4] for r in results], axis=0),
    }
    if need_positions:
        out["positions"] = np.concatenate([r[0] for r in results], axis=0)
    if need_velocities:
        out["velocities"] = np.concatenate([r[1] for r in results], axis=0)
    return out
