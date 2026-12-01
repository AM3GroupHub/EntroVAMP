"""Random access into a LAMMPS text dump by byte offset: :func:`dump_index`, :func:`read_frame_at`.
The cell is a (3, 3) matrix of row lattice vectors (the ASE convention)."""
from typing import List, Optional

import numpy as np


def _bounds_to_cell(rows, tilt):
    """LAMMPS dump BOX BOUNDS -> (lx, ly, lz, xy, xz, yz, origin); a triclinic dump writes bounding-box
    limits, so the tilts are subtracted back out (inverse of xlo_bound = xlo + min(0, xy, xz, xy+xz))."""
    (xlo_b, xhi_b), (ylo_b, yhi_b), (zlo_b, zhi_b) = rows
    xy, xz, yz = tilt
    xlo = xlo_b - min(0.0, xy, xz, xy + xz)
    xhi = xhi_b - max(0.0, xy, xz, xy + xz)
    ylo = ylo_b - min(0.0, yz)
    yhi = yhi_b - max(0.0, yz)
    return (xhi - xlo, yhi - ylo, zhi_b - zlo_b, xy, xz, yz, (xlo, ylo, zlo_b))


def _cell_matrix(lx, ly, lz, xy, xz, yz) -> np.ndarray:
    """LAMMPS restricted-triclinic parameters -> rows a, b, c."""
    return np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]], dtype=np.float64)


def dump_index(path) -> List[int]:
    """Byte offsets of every complete ``ITEM: TIMESTEP`` block; a torn last frame (a running simulation)
    is dropped."""
    offs: List[int] = []
    with open(path, "rb") as fh:
        pos = 0
        for line in fh:
            if line.startswith(b"ITEM: TIMESTEP"):
                offs.append(pos)
            pos += len(line)
    while offs and read_frame_at(path, offs[-1]) is None:
        offs.pop()
    return offs


def read_frame_at(path, off: int) -> Optional[tuple]:
    """``(step, cell (3, 3) rows, types, coords)`` of the frame at byte ``off``, rows sorted by atom id,
    or None for a torn frame. coords are as dumped: ``xu yu zu`` (unwrapped) when present, else ``x y z``."""
    with open(path, "r") as fh:
        fh.seek(off)
        try:
            if not fh.readline().startswith("ITEM: TIMESTEP"):
                return None
            step = int(fh.readline())
            if not fh.readline().startswith("ITEM: NUMBER OF ATOMS"):
                return None
            natoms = int(fh.readline())
            hdr = fh.readline()
            if not hdr.startswith("ITEM: BOX BOUNDS"):
                return None
            triclinic = "xy" in hdr
            rows, tilt = [], [0.0, 0.0, 0.0]
            for k in range(3):
                parts = fh.readline().split()
                rows.append((float(parts[0]), float(parts[1])))
                if triclinic:
                    tilt[k] = float(parts[2])
            cols = fh.readline()
            if not cols.startswith("ITEM: ATOMS"):
                return None
            names = cols.split()[2:]
            idx = {n: i for i, n in enumerate(names)}
            xk = "xu" if "xu" in idx else "x"
            want = [idx["id"], idx["type"], idx[xk],
                    idx[xk.replace("x", "y")], idx[xk.replace("x", "z")]]
            buf = np.empty((natoms, 5), dtype=np.float64)
            for a in range(natoms):
                row = fh.readline().split()
                if len(row) != len(names):
                    return None
                buf[a] = [row[i] for i in want]
        except (ValueError, IndexError, KeyError):
            return None
    order = np.argsort(buf[:, 0])
    buf = buf[order]
    lx, ly, lz, xy, xz, yz, _origin = _bounds_to_cell(rows, tilt)
    return (step, _cell_matrix(lx, ly, lz, xy, xz, yz),
            buf[:, 1].astype(np.int64), buf[:, 2:5].copy())
