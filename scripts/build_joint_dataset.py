#!/usr/bin/env python
"""Build a joint multi-phase training npz (per-block keys, ragged atom counts).

Blocks are given in class order, either as runs of ``md/`` (``--md-run``: files, type map
and equilibration cut from the manifest) or as dumps (``--dump`` with ``--type-map``). An
equipartition check (``m <v^2>`` equal across elements within 10 %) catches an inverted
type map. Keys, block b in flag order: ``positions_{b}`` (F, N, 3), ``boxes_{b}`` (F, 3, 3,
rows = lattice vectors), ``z_{b}``; ``phase`` (= block index), ``block_names``, ``lengths``,
``stride``, ``skip_ps``.

Usage:
    python scripts/build_joint_dataset.py \\
        --dump alpha=/path/alpha.lammpstrj --dump cubic=/path/cubic.lammpstrj \\
        --dump hcp=/path/hcp.lammpstrj --type-map 1=47,2=53 \\
        --skip-ps 250 --timestep-fs 1 --out /path/joint.npz

    python scripts/build_joint_dataset.py \\
        --md-run alpha=es/agi/alpha_380K_npt --md-run cubic=es/agi/cubic_380K_npt \\
        --md-run hcp=es/agi/hcp_380K_npt --out /path/joint.npz

``md/`` is ``--md-root``, else ``$ENTROVAMP_MD``, else the repository's. Nothing is
written but ``--out``.
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np

EQUIPARTITION_TOL = 0.10
VSQ_FRAMES = 50                    # frames read for the velocity check
#: where md/ is searched from without --md-root or $ENTROVAMP_MD
SCRIPT_DIR = Path(__file__).resolve().parent


def parse_dump_flag(text: str) -> tuple[str, Path]:
    phase, sep, path = text.partition("=")
    if not sep or not phase or not path:
        raise argparse.ArgumentTypeError(f"--dump wants PHASE=PATH, got {text!r}")
    return phase, Path(path)


def parse_md_run_flag(text: str) -> tuple[str, str]:
    """``"alpha=es/agi/alpha_380K_npt"`` -> ``("alpha", "es/agi/alpha_380K_npt")``."""
    phase, sep, label = text.partition("=")
    if not sep or not phase or not label:
        raise argparse.ArgumentTypeError(
            f"--md-run wants PHASE=<system>/<run>, got {text!r}")
    return phase, label


def parse_type_map(text: str) -> dict[int, int]:
    """``"1=47,2=53"`` -> ``{1: 47, 2: 53}``."""
    out = {}
    for item in text.split(","):
        t, sep, z = item.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"--type-map wants T=Z[,T=Z...], got {text!r}")
        out[int(t)] = int(z)
    return out


def _atoms_header(path: Path) -> list[str]:
    """Column names of the first ``ITEM: ATOMS`` line."""
    with open(path) as fh:
        for line in fh:
            if line.startswith("ITEM: ATOMS"):
                return line.split()[2:]
    raise ValueError(f"{path}: no 'ITEM: ATOMS' header")


def skip_frames_for(timesteps: np.ndarray, skip_ps: float, timestep_fs: float | None,
                    path: Path) -> int:
    """Leading frames covering ``skip_ps``, from the dump's own step interval."""
    if skip_ps <= 0:
        return 0
    if timestep_fs is None:
        raise SystemExit("--skip-ps needs --timestep-fs (the MD integration step)")
    if len(timesteps) < 2:
        raise SystemExit(f"{path}: fewer than two frames -- nothing to build")
    interval = int(timesteps[1] - timesteps[0])
    if interval <= 0:
        raise SystemExit(f"{path}: non-increasing timesteps {timesteps[:2].tolist()}")
    frame_ps = interval * timestep_fs * 1e-3
    n = skip_ps / frame_ps
    frames = int(round(n))
    if abs(n - frames) > 1e-6:
        raise SystemExit(
            f"{path}: dumped every {frame_ps:g} ps, which does not evenly divide "
            f"--skip-ps {skip_ps:g} (ratio {n:.6f})")
    return frames


def equipartition(path: Path | list[Path], type_map: dict[int, int],
                  skip_frames: int) -> dict | None:
    """``{Z: m_Z <v^2>_Z}`` over the first frames after the skip (an equilibration preamble
    is not in equipartition), or None without velocities. ``path``: a dump or a run's chunks."""
    from ase.data import atomic_masses

    from entrovamp.data import parse_lammps_chunks, parse_lammps_dump

    first = path[0] if isinstance(path, list) else path
    if "vx" not in _atoms_header(first):
        return None
    if isinstance(path, list):
        d = parse_lammps_chunks(path, type_map, max_frames=skip_frames + VSQ_FRAMES,
                                need_velocities=True, n_workers=1)
    else:
        d = parse_lammps_dump(path, type_map, max_frames=skip_frames + VSQ_FRAMES,
                              need_velocities=True, n_workers=1)
    v = d["velocities"][skip_frames:]
    z = d["atomic_numbers"]
    return {int(zz): float(atomic_masses[zz] * (v[:, z == zz] ** 2).sum(-1).mean())
            for zz in np.unique(z)}


def check_equipartition(mv2: dict[int, float], path: Path,
                        type_map: dict[int, int]) -> None:
    """Fail loudly if ``m <v^2>`` differs across elements by more than the tolerance."""
    ref_z = min(mv2)
    for zz, val in mv2.items():
        ratio = val / mv2[ref_z]
        if abs(ratio - 1.0) > EQUIPARTITION_TOL:
            raise ValueError(
                f"{path}: equipartition check FAILED: m<v^2> for Z={zz} is {ratio:.3f}x "
                f"that of Z={ref_z}; the type map {type_map} is wrong for this dump")


def frames_to_read(skip: int, stride: int, max_frames: int | None) -> int | None:
    """Leading frames to parse so that ``max_frames`` remain after the skip and the
    stride (None: all of them)."""
    return None if max_frames is None else skip + (max_frames - 1) * stride + 1


def _cut(d: dict, skip: int, stride: int, max_frames: int | None, where):
    """A parsed record -> ``(pos (F, N, 3), z (N,), cells (F, 3, 3))`` after the skip,
    the stride and the cap."""
    z = np.asarray(d["atomic_numbers"], dtype=np.int64)
    pos, cells = d["positions"], d["cells"]
    if skip >= len(pos):
        raise SystemExit(f"{where}: the cut drops {skip} frames of {len(pos)}")
    keep = slice(skip, None, stride)
    pos = np.asarray(pos[keep][:max_frames], dtype=np.float32).reshape(-1, len(z), 3)
    cells = np.asarray(cells[keep][:max_frames], dtype=np.float32)
    return pos, z, cells


def read_block(path: Path, type_map: dict[int, int], stride: int, skip_ps: float,
               timestep_fs: float | None, max_frames: int | None = None):
    """One dump -> ``(pos (F, N, 3), z (N,), cells (F, 3, 3), skip_frames)``."""
    from entrovamp.data import parse_lammps_dump

    n_read = None
    if max_frames is not None:      # the skip first, from the first two frames
        head = parse_lammps_dump(path, type_map, max_frames=2, n_workers=1)
        n_read = frames_to_read(
            skip_frames_for(head["timesteps"], skip_ps, timestep_fs, path),
            stride, max_frames)
    d = parse_lammps_dump(path, type_map, max_frames=n_read)
    skip = skip_frames_for(d["timesteps"], skip_ps, timestep_fs, path)
    return (*_cut(d, skip, stride, max_frames, path), skip)


def resolve_md_run(phase: str, label: str, md_root: Path | None):
    """``--md-run PHASE=<system>/<run>`` -> ``(run, paths, type_map, skip_frames)``; any fault
    stops with one line naming the run."""
    from entrovamp.data.md_runs import MdRunError, read_md_run
    from entrovamp.svib import element_z

    flag = f"--md-run {phase}={label}"
    try:
        run = read_md_run(label, md_root=md_root,
                          start=SCRIPT_DIR if md_root is None else None)
        type_map = {int(t): element_z(s) for t, s in run.type_map.items()}
    except (MdRunError, ValueError) as e:
        raise SystemExit(f"{flag}: {e}") from None
    paths = run.paths(check=False)
    missing = [p for p in paths if not p.exists()]
    if missing:
        how = "a dangling link" if missing[0].is_symlink() else "not linked"
        raise SystemExit(f"{flag}: md run {run.label} is not linked ({missing[0]} is "
                         f"{how}); run `python md/link_results.py {run.system}` "
                         f"(md/README.md)")
    return run, paths, type_map, run.skip_frames() or 0


def read_md_block(run, paths: list[Path], type_map: dict[int, int], skip: int,
                  stride: int, max_frames: int | None):
    """One md run (its chunks joined, :func:`entrovamp.data.parse_lammps_chunks`) ->
    ``(pos (F, N, 3), z (N,), cells (F, 3, 3))``."""
    from entrovamp.data import parse_lammps_chunks

    try:
        d = parse_lammps_chunks(paths, type_map,
                                max_frames=frames_to_read(skip, stride, max_frames))
    except ValueError as e:
        raise SystemExit(f"md run {run.label}: {e}") from None
    return _cut(d, skip, stride, max_frames, f"md run {run.label}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dump", action="append", type=parse_dump_flag,
                     metavar="PHASE=PATH", help="one per block, in block order")
    src.add_argument("--md-run", action="append", type=parse_md_run_flag,
                     metavar="PHASE=SYSTEM/RUN",
                     help="one per block, in block order: a run of md/<system>/results/"
                          "manifest.yaml (its files, type map, frame time and cut)")
    ap.add_argument("--md-root", type=Path, default=None,
                    help="the md/ folder (default $ENTROVAMP_MD, else the repository's)")
    ap.add_argument("--type-map", type=parse_type_map, default=None,
                    help="with --dump: LAMMPS type -> atomic number, e.g. 1=47,2=53")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--skip-ps", type=float, default=None,
                    help="with --dump: equilibration to drop from every block, before "
                         "striding (default 0)")
    ap.add_argument("--timestep-fs", type=float, default=None,
                    help="with --dump: MD integration step; required with --skip-ps")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="keep at most this many frames per block (after the cut and "
                         "the stride), for checks")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.stride < 1:
        raise SystemExit(f"--stride must be >= 1, got {a.stride}")
    if a.max_frames is not None and a.max_frames < 1:
        raise SystemExit(f"--max-frames must be >= 1, got {a.max_frames}")
    if a.md_run:
        given = [flag for flag, v in (("--type-map", a.type_map), ("--skip-ps", a.skip_ps),
                                      ("--timestep-fs", a.timestep_fs)) if v is not None]
        if given:
            raise SystemExit(f"--md-run takes the type map, the frame time and the cut "
                             f"from the manifest; drop {', '.join(given)}")
        blocks = a.md_run
    else:
        if a.type_map is None:
            raise SystemExit("--dump needs --type-map (LAMMPS type -> atomic number)")
        if a.md_root is not None:
            raise SystemExit("--md-root goes with --md-run, not --dump")
        a.skip_ps = 0.0 if a.skip_ps is None else a.skip_ps
        if a.skip_ps < 0:
            raise SystemExit(f"--skip-ps must be >= 0, got {a.skip_ps}")
        blocks = a.dump
    names = [name for name, _ in blocks]
    if len(set(names)) != len(names):
        raise SystemExit(f"a phase is named twice: {names}")

    if a.md_run:                    # every run resolved and the cuts agreed before any parse
        md = [resolve_md_run(name, label, a.md_root) for name, label in a.md_run]
        cut_ps = [skip * run.timestep_fs / 1000.0 for run, _, _, skip in md]
        if any(not math.isclose(c, cut_ps[0], rel_tol=1e-12, abs_tol=1e-12)
               for c in cut_ps):
            raise SystemExit(
                "the runs are cut at different times ("
                + ", ".join(f"{run.label}: {c:g} ps" for (run, *_), c in zip(md, cut_ps))
                + "); the npz records one skip_ps for every block")
        skip_ps = cut_ps[0]
    else:
        skip_ps = a.skip_ps

    out, lengths = {}, []
    for b, (name, spec) in enumerate(blocks):
        if a.md_run:
            run, paths, type_map, skip = md[b]
            pos, z, cells = read_md_block(run, paths, type_map, skip, a.stride,
                                          a.max_frames)
            mv2_src, where = paths, f"md run {run.label}"
        else:
            type_map = a.type_map
            pos, z, cells, skip = read_block(spec, type_map, a.stride, a.skip_ps,
                                             a.timestep_fs, a.max_frames)
            mv2_src, where = spec, spec
        mv2 = equipartition(mv2_src, type_map, skip)
        if mv2 is None:
            warnings.warn(f"{where}: no velocity columns, so the type map "
                          f"{type_map} is NOT verified by equipartition")
            note = "no velocities: type map unchecked"
        elif len(mv2) < 2:
            note = "one element: nothing to check"
        else:
            check_equipartition(mv2, where, type_map)
            ref = min(mv2)
            note = "m<v^2> ratios " + ", ".join(
                f"Z{zz}/Z{ref}={v / mv2[ref]:.3f}" for zz, v in sorted(mv2.items()))
        if (a.md_run and run.n_frames_used is not None and a.max_frames is None
                and a.stride == 1 and len(pos) != run.n_frames_used):
            warnings.warn(f"{where}: {len(pos)} frames after the cut, but the manifest's "
                          f"n_frames_used is {run.n_frames_used}")
        print(f"[{b}: {name}{' = ' + run.label if a.md_run else ''}] frames={len(pos)} "
              f"atoms={pos.shape[1]} skip_frames={skip} {note}", flush=True)
        out[f"positions_{b}"] = pos
        out[f"boxes_{b}"] = cells
        out[f"z_{b}"] = z
        lengths.append(len(pos))
    out["phase"] = np.arange(len(blocks), dtype=np.int8)
    out["block_names"] = np.array(names, dtype="U32")
    out["lengths"] = np.array(lengths, dtype=np.int64)
    out["stride"] = np.int64(a.stride)
    out["skip_ps"] = np.float64(skip_ps)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
