"""Reader for a cached encoding (:class:`EncodeCache`): per-atom state probabilities and their trajectory.

Probabilities: ``<run_dir>/encode_cache/*.npz`` or ``<run_dir>/*.npz`` with ``probs__<Element>``
(n_frames, n_atoms_of_element, K) float32, and optionally ``traj_lengths``, ``checkpoint``, ``traj_files``,
``cache_key``. Trajectory: an npz with ``positions`` (n_frames, n_atoms * 3), ``cells`` (n_frames, 3, 3)
and ``atomic_numbers`` (n_atoms,), as :func:`~entrovamp.data.dataset.load_xyz_trajectories` writes.
"""
from __future__ import annotations

import zipfile
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format

from ..constants import ORTHO_REL_TOL, Z_OF
from ..paths import resolve

_PROBS_PREFIX = "probs__"
#: Filename patterns searched for the probability cache, in order.
_PROBS_PATTERNS = ("encode_cache/*.npz", "*.npz")
#: Filename patterns searched for the trajectory arrays, in order.
_TRAJ_PATTERNS = (".cache_*.npz", "positions*.npz", "trajectory*.npz", "traj*.npz")


def _npz_keys(path: Path) -> list[str]:
    """Key names of an .npz without materialising any array."""
    with np.load(path, allow_pickle=False) as handle:
        return list(handle.files)


def _npz_n_rows(path: Path, key: str) -> int:
    """Length of the leading axis of one .npz member, read from its header (a full load as fallback)."""
    try:
        with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as member:
            version = npy_format.read_magic(member)
            reader = {(1, 0): npy_format.read_array_header_1_0,
                      (2, 0): npy_format.read_array_header_2_0}[version]
            shape, _fortran, _dtype = reader(member)
        return int(shape[0])
    except Exception:
        with np.load(path, allow_pickle=False) as handle:
            return int(handle[key].shape[0])


def npz_array(path: str | Path, key: str) -> np.ndarray:
    """One member of an ``.npz``, memory-mapped when stored uncompressed (``np.savez``), else loaded whole."""
    path = Path(path)
    name = f"{key}.npy"
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name)
        stored = info.compress_type == zipfile.ZIP_STORED
    if stored:
        with open(path, "rb") as fh:
            fh.seek(info.header_offset)
            local = fh.read(30)              # the zip local file header
            n_name = int.from_bytes(local[26:28], "little")
            n_extra = int.from_bytes(local[28:30], "little")
            fh.seek(info.header_offset + 30 + n_name + n_extra)
            version = npy_format.read_magic(fh)
            reader = {(1, 0): npy_format.read_array_header_1_0,
                      (2, 0): npy_format.read_array_header_2_0}.get(version)
            if reader is not None:
                shape, fortran, dtype = reader(fh)
                if not dtype.hasobject:
                    return np.memmap(path, dtype=dtype, mode="r", offset=fh.tell(),
                                     shape=shape, order="F" if fortran else "C")
    with np.load(path, allow_pickle=False) as handle:
        return handle[key]


class TrajectoryFiles:
    """One trajectory held as ``.npz`` files laid end to end in the order given, read by frame range.

    Each holds ``positions`` ((T_i, N*3) or (T_i, N, 3)), ``cells`` and the same ``atomic_numbers``.
    """

    def __init__(self, files):
        self.paths = [Path(f) for f in files]
        if not self.paths:
            raise ValueError("a trajectory needs at least one file")
        for p in self.paths:
            if not p.is_file():
                raise FileNotFoundError(f"trajectory file does not exist: {p}")
            missing = [k for k in ("positions", "cells", "atomic_numbers")
                       if k not in _npz_keys(p)]
            if missing:
                raise ValueError(f"{p} is missing {missing}; expected positions, "
                                 f"cells, atomic_numbers")

    @cached_property
    def lengths(self) -> list[int]:
        """Frames in each file, in order."""
        return [_npz_n_rows(p, "positions") for p in self.paths]

    @property
    def n_frames(self) -> int:
        return int(sum(self.lengths))

    @cached_property
    def atomic_numbers(self) -> np.ndarray:
        """(N,) int64, the same in every file (refused otherwise)."""
        first = np.asarray(npz_array(self.paths[0], "atomic_numbers"), dtype=np.int64)
        for p in self.paths[1:]:
            other = np.asarray(npz_array(p, "atomic_numbers"), dtype=np.int64)
            if not np.array_equal(other, first):
                raise ValueError(f"atomic_numbers of {p} differ from those of "
                                 f"{self.paths[0]}: the files are not one trajectory")
        return first

    def rows(self, key: str, start: int, stop: int) -> np.ndarray:
        """Frames ``start:stop`` of ``positions`` (as (n, N*3)) or ``cells``; a range outside is refused."""
        start, stop = int(start), int(stop)
        if not 0 <= start < stop <= self.n_frames:
            raise ValueError(f"frames {start}:{stop} are not a non-empty range inside "
                             f"the trajectory, which holds {self.n_frames} frames")
        parts = []
        offset = 0
        for p, n in zip(self.paths, self.lengths):
            lo, hi = max(start, offset), min(stop, offset + n)
            if lo < hi:
                arr = npz_array(p, key)
                part = np.asarray(arr[lo - offset:hi - offset])
                parts.append(part.reshape(hi - lo, -1) if key == "positions" else part)
            offset += n
        if not parts:
            raise ValueError(f"no frames in {start}:{stop} (the trajectory holds "
                             f"{self.n_frames})")
        return np.concatenate(parts, axis=0)


def _newest(paths: list[Path]) -> Path:
    """Most recently written of several candidates (pass ``probs_file`` to be sure)."""
    return max(paths, key=lambda p: p.stat().st_mtime)


class EncodeCache:
    """Per-atom state labels and geometry for one encoded run.

    ``run_dir`` resolves against the data root; ``probs_file`` and ``traj_file`` are searched there when
    omitted (newest wins). ``traj_file`` may be a list of files of one trajectory, in order, which must
    then hold exactly ``traj_start`` + the label rows; label row t is frame ``traj_start + t``. A single
    file is cut to the frames it shares with the labels. ``element`` defaults to the one with K > 1.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        probs_file: str | Path | None = None,
        traj_file: str | Path | None = None,
        traj_start: int | None = None,
        element: str | None = None,
    ):
        self.run_dir = Path(resolve(run_dir))
        if probs_file is None and not self.run_dir.is_dir():
            raise FileNotFoundError(f"encode run directory does not exist: {self.run_dir}")

        self.probs_path = (Path(resolve(probs_file)) if probs_file is not None
                           else self._find(_PROBS_PATTERNS, "probability cache",
                                           require=_PROBS_PREFIX))
        if not self.probs_path.is_file():
            raise FileNotFoundError(f"probability cache does not exist: {self.probs_path}")

        self._traj_list = isinstance(traj_file, (list, tuple))
        if self._traj_list:
            if not traj_file:
                raise ValueError("traj_file is an empty list; name the trajectory's "
                                 "files in order")
            self._traj_path_arg = [Path(resolve(f)) for f in traj_file]
        else:
            self._traj_path_arg = (Path(resolve(traj_file)) if traj_file is not None
                                   else None)
        if traj_start is None:
            traj_start = 0
        if (isinstance(traj_start, bool) or not isinstance(traj_start, (int, np.integer))
                or traj_start < 0):
            raise ValueError(f"traj_start must be a frame index (an integer >= 0), got "
                             f"{traj_start!r}")
        if traj_start and not self._traj_list:
            raise ValueError("traj_start needs traj_file as a LIST of the run's files: "
                             "with one file the frames are cut to the overlap, and a "
                             "start would be checked against nothing")
        #: The trajectory frame of the first label row.
        self.traj_start = int(traj_start)
        self._element_arg = element

    def _find(self, patterns: tuple[str, ...], what: str,
              require: str | None = None) -> Path:
        """First matching file under ``run_dir``; FileNotFoundError names the tries."""
        for pattern in patterns:
            hits = [p for p in sorted(self.run_dir.glob(pattern)) if p.is_file()]
            if require is not None:
                hits = [p for p in hits
                        if any(k.startswith(require) for k in _npz_keys(p))]
            if hits:
                return _newest(hits)
        tried = ", ".join(f"{self.run_dir}/{p}" for p in patterns)
        extra = f" containing '{require}*' arrays" if require else ""
        raise FileNotFoundError(f"no {what} found{extra}; looked for: {tried}")

    @cached_property
    def traj_paths(self) -> list[Path]:
        """The trajectory's file(s), in order: the list given, or ``[traj_path]``."""
        if self._traj_list:
            return list(TrajectoryFiles(self._traj_path_arg).paths)
        return [self.traj_path]

    @cached_property
    def traj_path(self) -> Path:
        """Path to the trajectory arrays (searched on first use); the first file of a list."""
        if self._traj_list:
            return self.traj_paths[0]
        if self._traj_path_arg is not None:
            if not self._traj_path_arg.is_file():
                raise FileNotFoundError(
                    f"trajectory cache does not exist: {self._traj_path_arg}")
            return self._traj_path_arg
        return self._find(_TRAJ_PATTERNS, "trajectory cache", require="positions")

    @cached_property
    def _probs(self) -> dict[str, np.ndarray]:
        with np.load(self.probs_path, allow_pickle=False) as handle:
            probs = {k[len(_PROBS_PREFIX):]: handle[k] for k in handle.files
                     if k.startswith(_PROBS_PREFIX)}
        if not probs:
            raise ValueError(f"no '{_PROBS_PREFIX}*' arrays in {self.probs_path}")
        return probs

    @cached_property
    def traj_lengths(self) -> list[int] | None:
        """Frames per trajectory as the encoding recorded them (end to end), or None if it did not."""
        with np.load(self.probs_path, allow_pickle=False) as handle:
            if "traj_lengths" not in handle.files:
                return None
            return [int(x) for x in np.atleast_1d(handle["traj_lengths"])]

    @cached_property
    def element_shapes(self) -> dict[str, tuple[int, int]]:
        """``{element: (N_e, K_e)}`` for every element the cache holds, frozen ones included."""
        return {el: (int(p.shape[1]), int(p.shape[2])) for el, p in sorted(self._probs.items())}

    @cached_property
    def recorded(self) -> dict[str, object]:
        """``checkpoint``, ``traj_files`` and ``cache_key`` as the encode step stored them, or None."""
        out: dict[str, object] = {"checkpoint": None, "traj_files": None,
                                  "cache_key": None}
        with np.load(self.probs_path, allow_pickle=False) as handle:
            if "checkpoint" in handle.files:
                out["checkpoint"] = str(handle["checkpoint"])
            if "cache_key" in handle.files:
                out["cache_key"] = str(handle["cache_key"])
            if "traj_files" in handle.files:
                out["traj_files"] = [str(x) for x in np.atleast_1d(handle["traj_files"])]
        return out

    @cached_property
    def element(self) -> str:
        """The element whose states this cache exposes."""
        probs = self._probs
        if self._element_arg is not None:
            if self._element_arg not in probs:
                raise ValueError(
                    f"element {self._element_arg!r} not in {self.probs_path} "
                    f"(has {sorted(probs)})")
            return self._element_arg
        mobile = [el for el, p in probs.items() if p.shape[-1] > 1]
        if len(mobile) != 1:
            raise ValueError(
                f"expected exactly one element with K > 1 in {self.probs_path}, "
                f"got {mobile}; pass element=... to choose")
        return mobile[0]

    @cached_property
    def frozen_elements(self) -> list[str]:
        """Elements encoded with ``K == 1``; they contribute zero entropy."""
        return sorted(el for el, p in self._probs.items() if p.shape[-1] == 1)

    @cached_property
    def K(self) -> int:
        """Number of states of :attr:`element`."""
        return int(self._probs[self.element].shape[-1])

    @cached_property
    def n_frames(self) -> int:
        """Frames common to the probabilities and the trajectory; every array returned is cut to them."""
        n = int(self._probs[self.element].shape[0])
        if self._traj_list:
            # refused, not cut: a missing chunk would shift every later frame against its label
            files = self._traj_files
            if files.n_frames - self.traj_start != n:
                start = (f" ({files.n_frames - self.traj_start} from traj_start = "
                         f"{self.traj_start} on)" if self.traj_start else "")
                raise ValueError(
                    f"the trajectory files hold {files.n_frames} frames "
                    f"({', '.join(f'{p.name}: {k}' for p, k in zip(files.paths, files.lengths))})"
                    f"{start} but {self.probs_path} has {n} rows of labels; name exactly "
                    f"the files that were encoded, in the order they were encoded, and "
                    f"traj_start when the encoding began after the first file's first "
                    f"frame")
            return n
        if self._has_trajectory():
            n = min(n, _npz_n_rows(self.traj_path, "positions"))
        return n

    @cached_property
    def states(self) -> np.ndarray:
        """(n_frames, n_atoms) int64 argmax state labels for :attr:`element`."""
        return np.argmax(self._probs[self.element][:self.n_frames], axis=-1).astype(np.int64)

    @cached_property
    def probabilities(self) -> np.ndarray:
        """(n_frames, n_atoms, K) float soft state assignments for :attr:`element`."""
        return self._probs[self.element][:self.n_frames]

    def _has_trajectory(self) -> bool:
        if self._traj_list:
            return True
        try:
            self.traj_path
        except FileNotFoundError:
            return False
        return True

    @property
    def trajectory_files(self) -> TrajectoryFiles | None:
        """The trajectory's file(s) in order, or None when there is no trajectory."""
        return self._traj_files if self._has_trajectory() else None

    @cached_property
    def _traj_files(self) -> TrajectoryFiles:
        """The trajectory's file(s), checked for the three arrays it must hold."""
        return TrajectoryFiles(self._traj_path_arg if self._traj_list
                               else [self.traj_path])

    def _frames(self, key: str, atoms: np.ndarray | None = None,
                dtype=np.float64) -> np.ndarray:
        """:attr:`n_frames` frames of ``key`` from :attr:`traj_start` on; positions only of ``atoms``."""
        files, n_total = self._traj_files, self.atomic_numbers.size
        parts, left, skip = [], self.n_frames, self.traj_start
        for path, length in zip(files.paths, files.lengths):
            if skip >= length:          # wholly before the first labelled frame
                skip -= length
                continue
            take = min(left, length - skip)
            if take <= 0 and parts:
                break
            arr = npz_array(path, key)[skip:skip + take]
            skip = 0
            if key == "positions":
                arr = arr.reshape(take, n_total, 3)
                arr = arr[:, atoms, :] if atoms is not None else arr
            parts.append(np.asarray(arr, dtype=dtype))
            left -= take
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    @cached_property
    def atomic_numbers(self) -> np.ndarray:
        """(n_atoms_total,) int64 over every element in the trajectory."""
        return self._traj_files.atomic_numbers

    @cached_property
    def _element_index(self) -> np.ndarray:
        """Row indices of :attr:`element` in the full atom list."""
        el = self.element
        if el not in Z_OF:
            raise ValueError(f"element {el!r} has no atomic number in entrovamp.constants.Z_OF")
        idx = np.flatnonzero(self.atomic_numbers == Z_OF[el])
        n_probs = int(self._probs[el].shape[1])
        if idx.size != n_probs:
            raise ValueError(
                f"{el}: {idx.size} atoms in {self.traj_path} but {n_probs} in "
                f"{self.probs_path}; the cache and the trajectory disagree")
        if idx.size and not np.all(np.diff(idx) == 1):
            raise ValueError(
                f"{el} atoms are not a contiguous block in {self.traj_path}; "
                f"the encoder's per-element ordering assumes they are")
        return idx

    @cached_property
    def positions(self) -> np.ndarray:
        """(n_frames, n_atoms, 3) float64 Cartesian positions of :attr:`element`."""
        return self._frames("positions", self._element_index)

    def element_positions(self, dtype=np.float64) -> np.ndarray:
        """:attr:`positions` in ``dtype`` (``np.float32`` loses nothing), read afresh and not kept."""
        return self._frames("positions", self._element_index, dtype=dtype)

    @cached_property
    def cell(self) -> np.ndarray:
        """(n_frames, 3, 3) float64 lattice matrices, rows = lattice vectors."""
        return self._frames("cells")

    @cached_property
    def box_lengths(self) -> np.ndarray:
        """(3,) float64 box lengths of a fixed, orthorhombic cell (relative tilt below ``ORTHO_REL_TOL``)."""
        cells = self.cell
        c0 = cells[0]
        drift = float(np.abs(cells - c0).max())
        if drift >= 1e-6:
            raise ValueError(
                f"cell varies over frames (max deviation {drift:.3e} A); "
                f"box_lengths is only defined for a fixed cell -- use .cell instead")
        tilt = (np.abs(c0 - np.diag(np.diag(c0))).max()
                / max(np.abs(np.diag(c0)).max(), 1e-30))
        if tilt >= ORTHO_REL_TOL:
            raise ValueError(
                f"non-orthorhombic cell (relative tilt {tilt:.2e} >= "
                f"{ORTHO_REL_TOL:.0e}); box_lengths would silently discard it")
        return np.diag(c0).astype(np.float64)

    @property
    def n_atoms(self) -> int:
        """Number of atoms of :attr:`element`."""
        return int(self._probs[self.element].shape[1])

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(run_dir={str(self.run_dir)!r}, "
                f"element={self.element!r}, K={self.K}, "
                f"n_atoms={self.n_atoms}, n_frames={self.n_frames})")
