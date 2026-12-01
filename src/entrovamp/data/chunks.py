"""One MD run saved as one or several LAMMPS dump files, read back as one record.

:func:`parse_lammps_chunks` loads it, :class:`LammpsFrameStream` streams it, :func:`count_lammps_frames`
counts it from the headers; all three keep the same frames by :class:`RecordFilter`: a frame whose step
is not after the last kept one is dropped (the overlap at a chunk join, a restart frame written twice),
any other backwards step is refused, and the kept frames must be evenly spaced and hold the same atoms.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .lammps_dump import _TIMESTEP_RE, _parse_block, parse_lammps_dump

#: How many dropped frames a reader lists one by one; the rest are only counted.
MAX_LISTED = 20

#: Said with every refusal of a drop that is not the overlap at a join.
_HOW_TO_ACCEPT = (
    "Outside the overlap at the start of a chunk and a restart frame written twice, a "
    "step that is not after the last kept one is a step counter that restarted (a "
    "second run appended) or frames out of order, and dropping those frames would "
    "splice two runs into one record. Refused; to drop them and go on, the reader "
    "takes accept_out_of_order=True")


class OutOfOrderFrames(ValueError):
    """A drop that is neither the overlap at a chunk join nor a restart repeat (:class:`RecordFilter`)."""


def dump_types(path: str | Path) -> list[int]:
    """The LAMMPS atom types in a dump's first frame, sorted; needs no type map."""
    with open(path) as fh:
        n_atoms, cols = None, None
        for line in fh:
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                n_atoms = int(next(fh))
            elif line.startswith("ITEM: ATOMS"):
                cols = line.split()[2:]
                break
        if n_atoms is None or cols is None or "type" not in cols:
            raise ValueError(f"{path} is not a LAMMPS text dump with a 'type' column "
                             f"(no 'ITEM: NUMBER OF ATOMS' / 'ITEM: ATOMS ... type' "
                             f"header in its first frame)")
        col = cols.index("type")
        types = set()
        for _ in range(n_atoms):
            types.add(int(float(next(fh).split()[col])))
    return sorted(types)


class RecordFilter:
    """Which frames of a run's dump file(s) make the record, decided frame by frame.

    Call :meth:`start_file` per file, :meth:`keep` per frame's step (True: keep it), :meth:`end_file`
    after the file's last frame; it raises :class:`OutOfOrderFrames` unless ``accept_out_of_order``.
    A drop is allowed only as leading frames of a later file whose steps rise and come after the
    previous file's first kept step, or as the frame just kept written again with the same step; a
    gap among kept frames or a file with other atoms raises ``ValueError``. Counts: :meth:`bookkeeping`.
    """

    def __init__(self, accept_out_of_order: bool = False):
        self.accept_out_of_order = bool(accept_out_of_order)
        self.last: int | None = None
        self.steps_per_frame: int | None = None
        self.n_dropped = 0
        self.n_dropped_at_joins = 0
        self.n_dropped_unexpected = 0
        self.dropped_unexpected: list[tuple[str, int]] = []
        self.n_out_of_order = 0
        self.out_of_order: list[tuple[str, int, int]] = []
        self._path = None
        self._n_files = 0
        self._first_frame = True
        self._before_first_kept = True
        self._ref_z = None
        self._ref_path = None
        # an overlap at a join repeats steps after the previous file's first kept step
        self._prev_first_kept: int | None = None
        self._file_first_kept: int | None = None
        self._file = None

    def start_file(self, path, atomic_numbers=None) -> None:
        if self._file_first_kept is not None:
            self._prev_first_kept = self._file_first_kept
        self._path = Path(path)
        self._n_files += 1
        self._first_frame = True
        self._before_first_kept = True
        self._file_first_kept = None
        self._file = {"n": 0, "first": None, "last": None, "overlap": False,
                      "lead": [], "n_lead": 0, "n_out": 0, "out": None}
        if atomic_numbers is not None:
            self.check_atoms(atomic_numbers)

    def check_atoms(self, atomic_numbers) -> None:
        """The current file's atoms against the first file's."""
        z = np.asarray(atomic_numbers)
        if self._ref_z is None:
            self._ref_z, self._ref_path = z, self._path
        elif z.shape != self._ref_z.shape:
            raise ValueError(f"{self._path} holds {z.size} atoms and {self._ref_path} "
                             f"{self._ref_z.size}: the files of one run hold the same "
                             f"atoms")
        elif not np.array_equal(z, self._ref_z):
            raise ValueError(f"{self._path} holds different species (atomic numbers by "
                             f"atom id) from {self._ref_path}: the files of one run hold "
                             f"the same atoms")

    def keep(self, step) -> bool:
        step = int(step)
        first, self._first_frame = self._first_frame, False
        f = self._file
        previous, f["last"], f["n"] = f["last"], step, f["n"] + 1
        if first:
            f["first"] = step
        if self.last is not None and step <= self.last:
            self.n_dropped += 1
            at_join = self._n_files > 1 and self._before_first_kept
            if at_join:
                self.n_dropped_at_joins += 1
            if not (at_join and first and step == self.last):
                self.n_dropped_unexpected += 1
                if len(self.dropped_unexpected) < MAX_LISTED:
                    self.dropped_unexpected.append((str(self._path), step))
            if at_join and first:
                f["overlap"] = (self._prev_first_kept is None
                                or step > self._prev_first_kept)
            if at_join and f["overlap"] and (first or step > previous):
                f["n_lead"] += 1
                if len(f["lead"]) < MAX_LISTED:
                    f["lead"].append((self.last, step))
            elif not at_join and step == self.last == previous:
                pass        # a restart repeat: the frame just kept, written again
            else:
                f["overlap"] = False
                self._out_of_order(self.last, step)
            return False
        if self.last is not None:
            gap = step - self.last
            if self.steps_per_frame is None:
                self.steps_per_frame = gap
            elif gap != self.steps_per_frame:
                raise ValueError(
                    f"non-uniform frame spacing (a gap) in {self._path}: step {step} "
                    f"comes {gap} steps after the last kept step {self.last}, and the "
                    f"record is spaced {self.steps_per_frame} steps apart; a spectrum "
                    f"needs evenly sampled frames")
        self.last = step
        if self._before_first_kept:
            self._file_first_kept = step
        self._before_first_kept = False
        return True

    def _out_of_order(self, after: int, step: int) -> None:
        f = self._file
        f["n_out"] += 1
        if f["out"] is None:
            f["out"] = (after, step)
        self.n_out_of_order += 1
        if len(self.out_of_order) < MAX_LISTED:
            self.out_of_order.append((str(self._path), after, step))

    def end_file(self, complete: bool = True) -> None:
        """Close the current file and refuse its out-of-order drops.

        ``complete=False`` for a file cut short by ``max_frames``.
        """
        f = self._file
        if f is None or f["n"] == 0:
            return
        empty = complete and self._before_first_kept
        if empty and f["n_lead"]:
            # its leading frames looked like an overlap, but nothing followed them
            for after, step in f["lead"]:
                self._out_of_order(after, step)
            unlisted = f["n_lead"] - len(f["lead"])
            f["n_out"] += unlisted
            self.n_out_of_order += unlisted
            f["n_lead"] = 0
        if not f["n_out"] or self.accept_out_of_order:
            return
        if empty:
            raise OutOfOrderFrames(
                f"{self._path} contributes no frame: its {f['n']} frame(s), steps "
                f"{f['first']} to {f['last']}, are not after the kept step {self.last} "
                f"of the file(s) before it (a file given twice, or a step counter that "
                f"restarted). {_HOW_TO_ACCEPT}")
        after, step = f["out"]
        raise OutOfOrderFrames(
            f"{self._path}: step {step} follows the kept step {after}; {f['n_out']} "
            f"frame(s) of this file have a step that is not after the last kept one "
            f"and are not the overlap at its start. {_HOW_TO_ACCEPT}")

    def bookkeeping(self) -> dict[str, Any]:
        """The counts a reader returns beside the record."""
        return {"steps_per_frame": self.steps_per_frame, "n_dropped": self.n_dropped,
                "n_dropped_at_joins": self.n_dropped_at_joins,
                "n_dropped_unexpected": self.n_dropped_unexpected,
                "dropped_unexpected": list(self.dropped_unexpected),
                "n_out_of_order": self.n_out_of_order,
                "out_of_order": list(self.out_of_order)}


def parse_lammps_chunks(
    paths: list[str | Path],
    type_map: dict[int, int],
    max_frames: int | None = None,
    n_workers: int | None = None,
    need_velocities: bool = False,
    need_positions: bool = True,
    accept_out_of_order: bool = False,
) -> dict[str, Any]:
    """Parse the dump file(s) of one run, in run order, into one record (:class:`RecordFilter`'s frames).

    Returns :func:`~entrovamp.data.parse_lammps_dump`'s dict, :meth:`RecordFilter.bookkeeping` and
    ``chunk_frames`` (frames per file, 0 for a file past ``max_frames``, which is never read).
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("parse_lammps_chunks was given no files")
    kw = dict(n_workers=n_workers, need_velocities=need_velocities,
              need_positions=need_positions)
    rule = RecordFilter(accept_out_of_order)
    chunks, masks = [], []
    if max_frames is None:
        for path in paths:
            chunk = parse_lammps_dump(path, type_map, **kw)
            rule.start_file(path, chunk["atomic_numbers"])
            masks.append(np.array([rule.keep(s) for s in chunk["timesteps"]], dtype=bool))
            rule.end_file()
            chunks.append(chunk)
    else:
        # one budget over the record: masks from the headers, each file parsed only that far
        cap, kept = int(max_frames), 0
        for path in paths:
            if kept >= cap:
                break
            rule.start_file(path)
            mask, seen, cut, steps = [], [], False, _header_steps(path)
            for step in steps:
                if kept >= cap:
                    cut = True
                    steps.close()
                    break
                seen.append(step)
                mask.append(rule.keep(step))
                kept += mask[-1]
            chunk = parse_lammps_dump(path, type_map, max_frames=len(mask), **kw)
            if chunk["timesteps"].tolist() != seen:
                raise ValueError(f"{path}: the frames parsed are not the frames whose "
                                 f"headers were read ({len(seen)} headers)")
            rule.check_atoms(chunk["atomic_numbers"])
            rule.end_file(complete=not cut)
            chunks.append(chunk)
            masks.append(np.array(mask, dtype=bool))

    def cat(key):
        parts = [c[key] if m.all() else c[key][m] for c, m in zip(chunks, masks)]
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    out: dict[str, Any] = {key: cat(key) for key in ("cells", "timesteps")}
    if need_positions:
        out["positions"] = cat("positions")
    if need_velocities:
        out["velocities"] = cat("velocities")
    out["atomic_numbers"] = chunks[0]["atomic_numbers"]
    frames = [int(m.sum()) for m in masks]
    out.update(rule.bookkeeping())
    out["chunk_frames"] = frames + [0] * (len(paths) - len(frames))   # files not reached
    return out


#: Bytes read per call while streaming; buffered reads, not an mmap, which keeps every touched
#: page resident (7.3 GB measured on a 23 GB chain).
_READ_BYTES = 1 << 24
_TIMESTEP = b"ITEM: TIMESTEP"


def _frame_blocks(path: Path):
    """The byte block of each frame of one dump (the blocks :func:`parse_lammps_dump` cuts), lazily."""
    with open(path, "rb") as fh:
        buf, seen = b"", False
        while True:
            data = fh.read(_READ_BYTES)
            buf += data
            starts = [m.start() for m in _TIMESTEP_RE.finditer(buf)]
            if starts:
                seen = True
            if not data:
                if not seen:
                    raise ValueError(f"No 'ITEM: TIMESTEP' headers found in {path}")
                for a, b in zip(starts, starts[1:] + [len(buf)]):
                    yield buf[a:b]
                return
            if len(starts) >= 2:
                for a, b in zip(starts[:-1], starts[1:]):
                    yield buf[a:b]
                buf = buf[starts[-1]:]
            elif not starts and len(buf) > len(_TIMESTEP):
                buf = buf[-(len(_TIMESTEP) - 1):]       # a header cut by the read


class LammpsFrameStream:
    """The record of :func:`parse_lammps_chunks`, one kept frame at a time; memory is one frame.

    Yields ``(timestep, velocities)``, or ``(timestep, velocities, positions)`` with ``need_positions``:
    velocities (N, 3) and positions (N * 3,) float32 in atom-id order. ``atomic_numbers``, ``n_frames``,
    ``chunk_frames`` and the filter's counts are attributes; an out-of-order drop raises at its file's end.
    """

    def __init__(self, paths, type_map: dict[int, int], need_positions: bool = False,
                 max_frames: int | None = None, accept_out_of_order: bool = False):
        self.paths = ([Path(paths)] if isinstance(paths, (str, Path))
                      else [Path(p) for p in paths])
        if not self.paths:
            raise ValueError("LammpsFrameStream was given no files")
        self.type_map = type_map
        self.need_positions = bool(need_positions)
        self.max_frames = max_frames
        self.atomic_numbers = None
        self.n_frames = 0
        self.chunk_frames: list[int] = []
        self.rule = RecordFilter(accept_out_of_order)

    @property
    def steps_per_frame(self) -> int | None:
        return self.rule.steps_per_frame

    @property
    def n_dropped(self) -> int:
        return self.rule.n_dropped

    @property
    def n_dropped_at_joins(self) -> int:
        return self.rule.n_dropped_at_joins

    @property
    def dropped_unexpected(self) -> list[tuple[str, int]]:
        return self.rule.dropped_unexpected

    def __iter__(self):
        for path in self.paths:
            self.rule.start_file(path)
            columns, kept, first = None, 0, True
            for block in _frame_blocks(path):
                if self.max_frames is not None and self.n_frames >= self.max_frames:
                    self.chunk_frames.append(kept)
                    self.rule.end_file(complete=False)
                    return
                pos, vel, _cell, z, step, columns = _parse_block(
                    block, self.type_map, columns, True)
                if first:                       # every file's atoms, on its first frame
                    self.rule.check_atoms(z)
                    if self.atomic_numbers is None:
                        self.atomic_numbers = z
                    first = False
                if not self.rule.keep(step):
                    continue
                kept += 1
                self.n_frames += 1
                yield (step, vel, pos) if self.need_positions else (step, vel)
            self.chunk_frames.append(kept)
            self.rule.end_file()


def count_lammps_frames(paths, max_frames: int | None = None,
                        accept_out_of_order: bool = False) -> int:
    """Frames in the record of ``paths`` (as :class:`LammpsFrameStream` keeps them), from the headers alone.

    Gaps and out-of-order drops are refused here too; the atom checks are not made.
    """
    paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    rule, total = RecordFilter(accept_out_of_order), 0
    cap = None if max_frames is None else int(max_frames)
    for path in paths:
        rule.start_file(path)
        steps = _header_steps(path)
        for step in steps:
            if cap is not None and total >= cap:
                steps.close()
                rule.end_file(complete=False)
                return total
            total += rule.keep(step)
        rule.end_file()
    return total


def _header_steps(path: Path):
    """The timestep of every frame of one dump, in file order, in buffered reads."""
    carry, n = b"", 0
    with open(path, "rb") as fh:
        while True:
            data = fh.read(_READ_BYTES)
            buf = carry + data
            pos = 0
            while True:
                i = buf.find(_TIMESTEP, pos)
                if i < 0:
                    carry = buf[-(len(_TIMESTEP) - 1):] if data else b""
                    break
                # the header line, then the step on the next line
                k = buf.find(b"\n", i)
                j = -1 if k < 0 else buf.find(b"\n", k + 1)
                if j < 0 and data:
                    carry = buf[i:]                    # the step line is in the next read
                    break
                n += 1
                yield int(buf[i + len(_TIMESTEP):None if j < 0 else j].split()[0])
                pos = i + len(_TIMESTEP) if j < 0 else j
            if not data:
                break
    if n == 0:
        raise ValueError(f"No 'ITEM: TIMESTEP' headers found in {path}")


def _count_headers(path: Path) -> tuple[int, int, int]:
    """``(headers, first timestep, last timestep)`` of one dump."""
    steps = list(_header_steps(path))
    return len(steps), steps[0], steps[-1]
