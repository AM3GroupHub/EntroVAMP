"""Write once the positions/cells npz that an encode cache does not carry (the geometry ``S_loc`` needs).

Named ``traj.npz``, one of :data:`~entrovamp.data.encode_cache._TRAJ_PATTERNS`, so
:class:`~entrovamp.data.encode_cache.EncodeCache` finds it without a ``traj_file=`` argument.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .lammps_dump import parse_lammps_dump

log = logging.getLogger(__name__)


def write_traj_npz(dumps: list[str | Path], target: str | Path,
                   type_map: dict[int, int], *,
                   max_frames: int | None = None,
                   overwrite: bool = False) -> Path:
    """Parse ``dumps`` (the chunks of one trajectory, in time order) and write one npz at ``target``.

    ``type_map`` is ``{lammps_type: atomic_number}`` from ``system.yaml``; an existing ``target`` is
    reused unless ``overwrite``. The npz holds ``positions`` (n_frames, n_atoms, 3) float32, ``cells``
    (n_frames, 3, 3) float32, ``atomic_numbers`` (n_atoms,) int64 and ``timesteps`` (n_frames,) int64.
    """
    target = Path(target)
    if target.is_file() and not overwrite:
        log.info("reusing %s", target)
        return target
    paths = [Path(d) for d in dumps]
    if not paths:
        raise FileNotFoundError("write_traj_npz was given no dump files")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"dump file(s) do not exist: {missing}")

    log.info("parsing %d dump file(s) -> %s", len(paths), target.name)
    chunks = [parse_lammps_dump(p, type_map=type_map, max_frames=max_frames,
                                need_velocities=False) for p in paths]
    z0 = np.asarray(chunks[0]["atomic_numbers"], dtype=np.int64)
    for path, chunk in zip(paths[1:], chunks[1:]):
        z = np.asarray(chunk["atomic_numbers"], dtype=np.int64)
        if z.shape != z0.shape or not np.array_equal(z, z0):
            raise ValueError(
                f"{path} does not hold the same atoms as {paths[0]} "
                f"({z.shape} vs {z0.shape}); these are not one trajectory")

    positions = np.concatenate([c["positions"] for c in chunks], axis=0)
    cells = np.concatenate([c["cells"] for c in chunks], axis=0)
    timesteps = np.concatenate([c["timesteps"] for c in chunks], axis=0)
    n_frames = len(positions)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target,
             positions=positions.reshape(n_frames, len(z0), 3).astype(np.float32),
             cells=cells.astype(np.float32),
             atomic_numbers=z0,
             timesteps=timesteps)
    log.info("wrote %s: %d frames x %d atoms, %.2f GB", target.name, n_frames,
             len(z0), target.stat().st_size / 1e9)
    return target
