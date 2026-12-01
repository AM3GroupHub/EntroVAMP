"""Load, validate and check the `results/manifest.yaml` of an `md/<system>/` folder.

A system is the folder's path under md/ (`agi`, `li3ps4`, `es/agi`); a run is named
`<system>/<run>`. The contract is stated in docs/md.md, "Manifest fields". Plain Python and
pyyaml, so it runs without the package; `--check` reads each file's first two frames and its tail, never the whole file.

    python md/manifest.py [--check [--seams]] [SYSTEM ...]
"""

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

MD_ROOT = Path(__file__).resolve().parent
CONTRACTS = (1, 2)            # 2 adds the per-run `companions` map; 1 stays valid
FORMATS = ("lammps-dump-text",)
ENSEMBLES = ("NVE", "NVT", "NPT", "NPH")
REQUIRED = ("name", "files", "format", "n_atoms", "type_map", "timestep_fs",
            "temperature_K", "ensemble", "n_frames", "has_velocities", "potential",
            "produced_by")
OPTIONAL = ("phase", "notes", "t_eq_ps", "n_frames_used", "integration_timestep_fs",
            "pressure_bar")
OPTIONAL += ("companions",)
# PLUMED COLVAR, HILLS and deck, the CV model files (a list), the engine log, the LAMMPS start data
COMPANION_KEYS = ("colvar", "hills", "deck", "cv_models", "log", "start_data")
COMPANION_LISTS = ("cv_models",)
_FIELDS_TIME = ["#!", "FIELDS", "time"]
_DATA_ATOMS = re.compile(r"^\s*(\d+)\s+atoms\s*(#.*)?$")
TOP_KEYS = ("contract", "system", "runs", "description")
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
# A system: the path of its folder under md/, one or two name components.
_SYSTEM = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$")
# Where systems are: md/<system>/results/manifest.yaml, <system> one or two deep.
SYSTEM_GLOBS = ("*/results/manifest.yaml", "*/*/results/manifest.yaml")
_ELEMENT = re.compile(r"^[A-Z][a-z]?$")
_POSITIONS = (("x", "y", "z"), ("xu", "yu", "zu"), ("xs", "ys", "zs"),
              ("xsu", "ysu", "zsu"))
_VELOCITIES = ("vx", "vy", "vz")
LINK_HINT = "run `python md/link_results.py` (see md/README.md)"


class ManifestError(ValueError):
    """A manifest that does not satisfy the contract."""


class MissingLinkError(FileNotFoundError):
    """A file the manifest names is not present (or is a dangling link)."""


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x))


def _bad_rel(rel) -> str | None:
    """Why `rel` is not an acceptable path relative to results/, or None."""
    if not isinstance(rel, str) or not rel:
        return "is not a non-empty string"
    if "\\" in rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        return "is not a relative POSIX path"
    parts = PurePosixPath(rel).parts
    if any(p in ("..", ".") for p in parts) or "" in rel.split("/"):
        return "must not contain '.', '..' or empty components"
    if rel in ("manifest.yaml", ".gitkeep"):
        return "is a reserved name"
    return None


def frames_after_cut(run: dict):
    """Frames with time > t_eq_ps when frame k sits at k * timestep_fs; None if the
    run does not give an integer n_frames, t_eq_ps and n_frames_used."""
    nf, t_eq, dt = run.get("n_frames"), run.get("t_eq_ps"), run.get("timestep_fs")
    if not (_is_int(nf) and _is_num(t_eq) and _is_num(dt) and dt > 0
            and "n_frames_used" in run):
        return None
    dropped = math.floor(t_eq * 1000.0 / dt + 1e-9) + 1   # frames 0 .. floor(t_eq/dt)
    return nf - dropped


def _companion_items(run: dict):
    """(key, path) for every well-formed companion path of `run`, in manifest order;
    malformed entries are skipped (the validator reports them)."""
    comp = run.get("companions")
    if not isinstance(comp, dict):
        return
    for key, val in comp.items():
        for rel in (val if isinstance(val, list) else [val]):
            if isinstance(rel, str) and rel:
                yield key, rel


def companions_of(run: dict) -> dict[str, tuple[str, ...]]:
    """The companions of a validated run as {key: (path, ...)} (one path for every key
    but cv_models); {} for a run without companions."""
    return {key: tuple(val) if isinstance(val, list) else (val,)
            for key, val in (run.get("companions") or {}).items()}


def all_paths(run: dict) -> list[str]:
    """Every path of a validated run relative to results/: its files, in order, then
    its companions, in manifest order -- what link_results.py links."""
    return list(run["files"]) + [rel for rels in companions_of(run).values()
                                 for rel in rels]


def _validate_companions(comp, contract, bad) -> None:
    if contract != 2:
        bad("companions", f"need contract 2 (the manifest says contract {contract!r})")
    if not isinstance(comp, dict) or not comp:
        bad("companions", "must be a non-empty mapping {key: path relative to results/}")
        return
    for key, val in comp.items():
        if key not in COMPANION_KEYS:
            bad("companions", f"has unknown key {key!r} (the contract's keys: "
                f"{', '.join(COMPANION_KEYS)})")
            continue
        if key in COMPANION_LISTS:
            if not isinstance(val, list) or not val:
                bad("companions", f"{key} must be a non-empty list of paths, got {val!r}")
                continue
            rels = val
        elif not isinstance(val, str):
            bad("companions", f"{key} must be one path relative to results/, got {val!r}")
            continue
        else:
            rels = [val]
        for rel in rels:
            why = _bad_rel(rel)
            if why:
                bad("companions", f"{key} entry {rel!r} {why}")


def _validate_run(i: int, run, problems: list[str], contract=None) -> None:
    where = f"runs[{i}]"
    if not isinstance(run, dict):
        problems.append(f"{where}: not a mapping")
        return
    if isinstance(run.get("name"), str):
        where = f"run {run['name']!r}"
    for k in REQUIRED:
        if k not in run:
            problems.append(f"{where}: missing required field {k}")
    for k in run:
        if k not in REQUIRED and k not in OPTIONAL:
            problems.append(f"{where}: unknown field {k} (the contract is in docs/md.md, \"Manifest fields\")")

    def bad(key, why):
        problems.append(f"{where}: {key} {why}")

    if "name" in run and not (isinstance(run["name"], str) and _NAME.match(run["name"])):
        bad("name", "must match [A-Za-z0-9_.-]+")
    if "files" in run:
        files = run["files"]
        if not isinstance(files, list) or not files:
            bad("files", "must be a non-empty list")
        else:
            for rel in files:
                why = _bad_rel(rel)
                if why:
                    bad("files", f"entry {rel!r} {why}")
            if len(set(map(str, files))) != len(files):
                bad("files", "lists a file twice")
    if "format" in run and run["format"] not in FORMATS:
        bad("format", f"must be one of {FORMATS}, got {run['format']!r}")
    if "n_atoms" in run and not (_is_int(run["n_atoms"]) and run["n_atoms"] > 0):
        bad("n_atoms", "must be a positive integer")
    if "type_map" in run:
        tm = run["type_map"]
        if not isinstance(tm, dict) or not tm:
            bad("type_map", "must be a non-empty mapping LAMMPS type -> element")
        else:
            for t, el in tm.items():
                if not (_is_int(t) and t >= 1):
                    bad("type_map", f"key {t!r} is not a LAMMPS type (int >= 1)")
                if not (isinstance(el, str) and _ELEMENT.match(el)):
                    bad("type_map", f"value {el!r} is not an element symbol")
    for key in ("timestep_fs", "temperature_K"):
        if key in run and not (_is_num(run[key]) and run[key] > 0):
            bad(key, "must be a positive number")
    if "ensemble" in run:
        e = run["ensemble"]
        if not (isinstance(e, str) and e.split() and e.split()[0].rstrip(",;") in ENSEMBLES):
            bad("ensemble", f"must start with one of {ENSEMBLES}, got {e!r}")
    if "n_frames" in run:
        nf = run["n_frames"]
        ok_one = lambda v: v is None or (_is_int(v) and v > 0)  # noqa: E731
        if isinstance(nf, list):
            nfiles = len(run["files"]) if isinstance(run.get("files"), list) else -1
            if len(nf) != nfiles or not all(ok_one(v) for v in nf):
                bad("n_frames", "as a list needs one positive int or null per file")
        elif not ok_one(nf):
            bad("n_frames", "must be a positive integer, a per-file list, or null")
    if "has_velocities" in run and not isinstance(run["has_velocities"], bool):
        bad("has_velocities", "must be true or false")
    if "potential" in run:
        pot = run["potential"]
        if not isinstance(pot, dict):
            bad("potential", "must be a mapping with name and hash")
        else:
            if not (isinstance(pot.get("name"), str) and pot["name"].strip()):
                bad("potential", "needs a non-empty name")
            if "hash" not in pot or not (pot["hash"] is None or isinstance(pot["hash"], str)):
                bad("potential", "needs hash: a string, or null when none was recorded")
            f = pot.get("file")
            if f is not None and not (isinstance(f, str) and "/" not in f and f):
                bad("potential", "file must be a bare file name, never a path")
            extra = set(pot) - {"name", "hash", "file"}
            if extra:
                bad("potential", f"has unknown keys {sorted(extra)}")
    if "produced_by" in run and not (isinstance(run["produced_by"], str)
                                     and run["produced_by"].strip()):
        bad("produced_by", "must be a non-empty string")
    if "t_eq_ps" in run and not (_is_num(run["t_eq_ps"]) and run["t_eq_ps"] >= 0):
        bad("t_eq_ps", "must be a number >= 0")
    if "n_frames_used" in run and not (_is_int(run["n_frames_used"])
                                       and run["n_frames_used"] > 0):
        bad("n_frames_used", "must be a positive integer")
    expected = frames_after_cut(run)
    if expected is not None and run.get("n_frames_used") != expected:
        bad("n_frames_used", f"is {run.get('n_frames_used')}, but n_frames "
            f"{run['n_frames']} with frames strictly after t_eq_ps {run['t_eq_ps']} "
            f"every {run['timestep_fs']} fs leaves {expected}")
    if "integration_timestep_fs" in run and not (
            _is_num(run["integration_timestep_fs"]) and run["integration_timestep_fs"] > 0):
        bad("integration_timestep_fs", "must be a positive number")
    if "pressure_bar" in run and not _is_num(run["pressure_bar"]):
        bad("pressure_bar", "must be a number")
    for key in ("phase", "notes"):
        if key in run and not isinstance(run[key], str):
            bad(key, "must be a string")
    if "companions" in run:
        _validate_companions(run["companions"], contract, bad)


def validate(doc) -> list[str]:
    """Every way `doc` (a parsed manifest) breaks the contract; [] if none."""
    problems: list[str] = []
    if not isinstance(doc, dict):
        return ["the manifest is not a mapping"]
    for k in doc:
        if k not in TOP_KEYS:
            problems.append(f"unknown top-level key {k}")
    contract = doc.get("contract")
    if not (_is_int(contract) and contract in CONTRACTS):
        problems.append(f"contract must be one of {', '.join(map(str, CONTRACTS))}, "
                        f"got {contract!r}")
    if not (isinstance(doc.get("system"), str) and _SYSTEM.match(doc["system"])):
        problems.append("system must be the folder's path under md/ (e.g. agi, es/agi)")
    runs = doc.get("runs")
    if not isinstance(runs, list) or not runs:
        problems.append("runs must be a non-empty list")
        return problems
    names: dict[str, int] = {}
    owner: dict[str, str] = {}             # a file -> its run
    role: dict[str, tuple] = {}            # any path, file or companion -> (run, what)
    for i, run in enumerate(runs):
        _validate_run(i, run, problems, contract)
        if not isinstance(run, dict):
            continue
        name = run.get("name")
        if isinstance(name, str):
            names[name] = names.get(name, 0) + 1
        for rel in run.get("files") or []:
            if isinstance(rel, str):
                if rel in owner and owner[rel] != name:
                    problems.append(f"file {rel!r} is listed by runs {owner[rel]!r} "
                                    f"and {name!r}")
                owner.setdefault(rel, name)
                if rel in role and role[rel][1] != "a file":
                    problems.append(f"file {rel!r} of run {name!r} is also "
                                    f"{role[rel][1]} of run {role[rel][0]!r}")
                role.setdefault(rel, (name, "a file"))
        # companion paths are unique across the manifest together with the files
        for key, rel in _companion_items(run):
            if rel in role:
                problems.append(f"run {name!r}: companion {key} {rel!r} is also "
                                f"{role[rel][1]} of run {role[rel][0]!r}")
            else:
                role[rel] = (name, f"companion {key}")
    for name, n in names.items():
        if n > 1:
            problems.append(f"run name {name!r} appears {n} times")
    return problems


def load(path: Path) -> dict:
    """Parse and validate a manifest; raise ManifestError listing every problem."""
    path = Path(path)
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    problems = validate(doc)
    if problems:
        raise ManifestError(f"{path}: {len(problems)} problem(s):\n  "
                            + "\n  ".join(problems))
    return doc


def results_dir(system: str, md_root: Path = MD_ROOT) -> Path:
    return Path(md_root).absolute() / system / "results"


def systems(md_root: Path = MD_ROOT) -> list[str]:
    """The systems under `md_root`: every folder, one or two deep, with a
    results/manifest.yaml, as its path under md_root (`agi`, `es/agi`)."""
    root = Path(md_root)
    return sorted(p.parent.parent.relative_to(root).as_posix()
                  for g in SYSTEM_GLOBS for p in root.glob(g))


def get_run(system: str, run: str, md_root: Path = MD_ROOT) -> dict:
    doc = load(results_dir(system, md_root) / "manifest.yaml")
    for r in doc["runs"]:
        if r["name"] == run:
            return r
    known = [r["name"] for r in doc["runs"]]
    raise KeyError(f"md/{system}: no run {run!r}; the manifest has: {known}"
                   f"{_hint(run, system, md_root)}")


def _hint(run: str, system: str, md_root: Path) -> str:
    """'; a run of that name is <system>/<run>' when another system's manifest has the run; '' otherwise."""
    other = []
    for s in systems(md_root):
        if s == system:
            continue
        try:
            names = [r.get("name") for r in yaml.safe_load(
                (results_dir(s, md_root) / "manifest.yaml").read_text())["runs"]]
        except (OSError, yaml.YAMLError, KeyError, TypeError):
            continue
        if run in names:
            other.append(f"{s}/{run}")
    return f"; a run of that name is {' and '.join(other)}" if other else ""


def _missing(path: Path) -> str | None:
    if path.exists():
        return None
    if path.is_symlink():
        return (f"{path} is a dangling link to {os.readlink(path)}; fix "
                f"md/results_map.yaml and {LINK_HINT}")
    return f"{path} is missing; {LINK_HINT}"


def run_files(system: str, run: str, md_root: Path = MD_ROOT) -> list[Path]:
    """Absolute paths of `run`'s files, in the manifest's (trajectory) order.

    Raises MissingLinkError naming the first file that is absent or dangling.
    """
    r = get_run(system, run, md_root)
    res = results_dir(system, md_root)
    paths = [res / rel for rel in r["files"]]
    for p in paths:
        why = _missing(p)
        if why:
            raise MissingLinkError(f"md/{system} run {run!r}: {why}")
    return paths


def companion_files(system: str, run: str, key: str, md_root: Path = MD_ROOT) -> list[Path]:
    """Absolute paths of `run`'s companion `key` (one, or the cv_models list).

    Raises KeyError for a key outside COMPANION_KEYS or one the run lacks, and
    MissingLinkError naming the first path that is absent or dangling.
    """
    r = get_run(system, run, md_root)
    comp = companions_of(r)
    if key not in COMPANION_KEYS:
        raise KeyError(f"{key!r} is not a companion key; the contract's keys are "
                       f"{', '.join(COMPANION_KEYS)}")
    if key not in comp:
        raise KeyError(f"md/{system} run {run!r} has no companion {key!r}; it has "
                       f"{sorted(comp) or 'none'}")
    paths = [results_dir(system, md_root) / rel for rel in comp[key]]
    for p in paths:
        why = _missing(p)
        if why:
            raise MissingLinkError(f"md/{system} run {run!r} companion {key}: {why}")
    return paths


@dataclass
class Frame:
    timestep: int
    n_atoms: int
    columns: list[str]
    types: set[int] = field(default_factory=set)


def _expect(fh, prefix: str, path: Path) -> str:
    line = fh.readline()
    if not line:
        raise EOFError
    if not line.startswith(prefix):
        raise ValueError(f"{path}: expected {prefix!r}, got {line[:60]!r}")
    return line


def read_frames(path: Path, n: int = 2) -> list[Frame]:
    """Up to `n` leading frames of a LAMMPS text dump: header, columns, atom types.

    Reads only those frames (a few kB for 512 atoms), never the whole file.
    """
    frames: list[Frame] = []
    with open(path) as fh:
        while len(frames) < n:
            try:
                _expect(fh, "ITEM: TIMESTEP", path)
            except EOFError:
                break
            step = int(fh.readline())
            _expect(fh, "ITEM: NUMBER OF ATOMS", path)
            natoms = int(fh.readline())
            _expect(fh, "ITEM: BOX BOUNDS", path)
            for _ in range(3):
                fh.readline()
            cols = _expect(fh, "ITEM: ATOMS", path).split()[2:]
            ti = cols.index("type") if "type" in cols else None
            types: set[int] = set()
            for k in range(natoms):
                line = fh.readline()
                fields = line.split()
                if len(fields) != len(cols):
                    raise ValueError(f"{path}: frame at step {step}, atom line {k + 1} "
                                     f"has {len(fields)} fields for {len(cols)} columns")
                if ti is not None:
                    types.add(int(fields[ti]))
            frames.append(Frame(step, natoms, cols, types))
    return frames


def last_timestep(path: Path, first_read: int = 128 * 1024,
                  max_read: int = 64 * 1024 * 1024):
    """The TIMESTEP of the last frame, found by seeking to the end of the file.

    Reads a growing tail (128 kB, then x4, at most 64 MB) until it holds a complete
    `ITEM: TIMESTEP` line; never reads the file from the start. None if none is
    found within `max_read`.
    """
    size = Path(path).stat().st_size
    marker = b"ITEM: TIMESTEP\n"
    n = first_read
    with open(path, "rb") as fh:
        while True:
            n = min(n, size)
            fh.seek(size - n)
            buf = fh.read(n)
            i = buf.rfind(marker)
            while i >= 0:
                line = buf[i + len(marker):].split(b"\n", 1)
                if len(line) == 2 and line[0].strip().isdigit():
                    return int(line[0])
                i = buf.rfind(marker, 0, i)
            if n >= size or n >= max_read:
                return None
            n *= 4


class CheckReport:
    """What `--check` found for one system: problems fail it, warnings do not."""

    def __init__(self):
        self.problems: list[str] = []
        self.warnings: list[str] = []
        # (run, earlier file, its last step, later file, its first step, verdict)
        self.seams: list[tuple] = []


def _check_run(system: str, run: dict, res: Path, rep: CheckReport) -> None:
    name = run["name"]
    dt = run.get("integration_timestep_fs")
    nominal = (run["timestep_fs"] / dt) if dt else None    # steps between frames
    spans: list = []    # per file: (first step, last step or None, spacing or None)
    for rel in run["files"]:
        path = res / rel
        where = f"md/{system} run {name!r} file {rel}"
        spans.append(None)
        why = _missing(path)
        if why:
            rep.problems.append(f"{where}: {why}")
            continue
        try:
            frames = read_frames(path, 2)
            last = last_timestep(path) if frames else None
        except (ValueError, OSError) as e:
            rep.problems.append(f"{where}: unreadable header: {e}")
            continue
        if not frames:
            rep.problems.append(f"{where}: no frame")
            continue
        f0 = frames[0]
        if f0.n_atoms != run["n_atoms"]:
            rep.problems.append(f"{where}: {f0.n_atoms} atoms, manifest says {run['n_atoms']}")
        for c in ("id", "type"):
            if c not in f0.columns:
                rep.problems.append(f"{where}: no {c} column ({' '.join(f0.columns)})")
        if not any(all(c in f0.columns for c in trip) for trip in _POSITIONS):
            rep.problems.append(f"{where}: no position columns ({' '.join(f0.columns)})")
        has_v = all(c in f0.columns for c in _VELOCITIES)
        if has_v != run["has_velocities"]:
            rep.problems.append(f"{where}: velocities {'present' if has_v else 'absent'} "
                                f"({' '.join(f0.columns)}), manifest has_velocities "
                                f"{run['has_velocities']}")
        unknown = sorted(f0.types - set(run["type_map"]))
        if unknown:
            rep.problems.append(f"{where}: atom type(s) {unknown} not in type_map "
                                f"{run['type_map']}")
        spacing = None
        if len(frames) == 2:
            spacing = frames[1].timestep - f0.timestep
            if dt is not None and not math.isclose(spacing * dt, run["timestep_fs"],
                                                   rel_tol=1e-9):
                rep.problems.append(f"{where}: frame spacing {spacing * dt} fs "
                                    f"({spacing} steps x {dt} fs), manifest "
                                    f"timestep_fs {run['timestep_fs']}")
        else:
            rep.warnings.append(f"{where}: only one frame, so the frame spacing is "
                                "not checked")
        if last is None:
            rep.warnings.append(f"{where}: no complete TIMESTEP line in the tail; "
                                "last step unknown")
        spans[-1] = (f0.timestep, last, spacing)

    if all(spans):
        firsts = [s[0] for s in spans]
        if any(b <= a for a, b in zip(firsts, firsts[1:])):
            rep.problems.append(f"md/{system} run {name!r}: files are not in trajectory "
                                f"order (first timesteps {firsts})")
            return
    repeats = 0
    for rel_a, a, rel_b, b in zip(run["files"], spans, run["files"][1:], spans[1:]):
        if a is None or b is None or a[1] is None:
            continue
        step = a[2] or nominal
        gap = b[0] - a[1]
        if step and gap == step:
            verdict = "consecutive"
        elif gap == 0:
            verdict = "repeated frame"
            repeats += 1
            rep.warnings.append(f"md/{system} run {name!r}: step {a[1]} is both the last "
                                f"frame of {rel_a} and the first of {rel_b}; drop one")
        elif not step and gap > 0:
            verdict = "spacing unknown"
            rep.warnings.append(f"md/{system} run {name!r}: seam {rel_a} -> {rel_b} not "
                                "checked (frame spacing unknown)")
        else:
            verdict = "gap" if gap > 0 else "overlap"
            rep.problems.append(f"md/{system} run {name!r}: {verdict} at the seam "
                                f"{rel_a} (last step {a[1]}) -> {rel_b} (first step "
                                f"{b[0]}); frame spacing {step} steps")
        rep.seams.append((name, rel_a, a[1], rel_b, b[0], verdict))

    # n_frames from first/last timestep and spacing, when every file's span is known.
    nf = run.get("n_frames")
    if nf is None or not all(s and s[1] is not None and (s[2] or nominal) for s in spans):
        return
    counts = [int(round((s[1] - s[0]) / (s[2] or nominal))) + 1 for s in spans]
    if isinstance(nf, list):
        for rel, c, n in zip(run["files"], counts, nf):
            if n is not None and c != n:
                rep.problems.append(f"md/{system} run {name!r} file {rel}: first/last "
                                    f"timesteps give {c} frames, manifest says {n}")
    elif sum(counts) - repeats != nf:
        rep.problems.append(f"md/{system} run {name!r}: first/last timesteps give "
                            f"{sum(counts) - repeats} frames, manifest n_frames {nf}")


def _plumed_head(path: Path, n_rows: int = 2, max_lines: int = 1000):
    """The first line of a PLUMED output file and its first `n_rows` data rows (lines
    that are neither blank nor a `#` comment); reads at most `max_lines` lines."""
    first, rows = None, []
    with open(path, errors="replace") as fh:
        for i, line in enumerate(fh):
            if first is None:
                first = line
            if line.strip() and not line.lstrip().startswith("#"):
                rows.append(line)
            if len(rows) >= n_rows or i + 1 >= max_lines:
                break
    return first or "", rows


def _starts_with_fields_time(first: str, where: str, rep: CheckReport) -> bool:
    if first.split()[:3] == _FIELDS_TIME:
        return True
    rep.problems.append(f"{where}: does not start with '#! FIELDS time' (first line "
                        f"{first.rstrip()[:60]!r})")
    return False


def _check_colvar(path: Path, run: dict, where: str, rep: CheckReport) -> None:
    first, rows = _plumed_head(path)
    if not _starts_with_fields_time(first, where, rep):
        return
    if len(rows) < 2:
        rep.warnings.append(f"{where}: fewer than two data rows, so the time spacing "
                            "is not checked")
        return
    try:
        t0, t1 = (float(r.split()[0]) for r in rows)
    except (ValueError, IndexError):
        rep.problems.append(f"{where}: the first column of rows 1-2 is not a time "
                            f"({rows[0].strip()[:40]!r}, {rows[1].strip()[:40]!r})")
        return
    dt = run.get("integration_timestep_fs")
    gap = t1 - t0
    if not dt:
        rep.warnings.append(f"{where}: the run gives no integration_timestep_fs, so the "
                            f"time spacing ({gap:.6g} ps) is not checked")
        return
    step = dt / 1000.0                       # ps; PLUMED prints time in ps
    k = round(gap / step)
    # the times are printed to 1e-6 ps (PLUMED's %f), so a gap is good to 1e-6 ps
    if not (k >= 1 and abs(gap - k * step) <= 1e-6 + 1e-9 * abs(gap)):
        rep.problems.append(f"{where}: rows 1 and 2 are {gap:.6g} ps apart, not a "
                            f"positive multiple of the integration step {dt} fs "
                            f"= {step:g} ps")


def _check_start_data(path: Path, run: dict, where: str, rep: CheckReport) -> None:
    """A LAMMPS data file: after its title line, header lines up to the first section
    keyword (Masses, Atoms, ...); one of them must be `<N> atoms`."""
    n = None
    with open(path, errors="replace") as fh:
        fh.readline()                        # the title line, free text
        for i, line in enumerate(fh):
            text = line.split("#", 1)[0].strip()
            if text[:1].isalpha() or i >= 200:
                break                        # a section keyword: the header is over
            m = _DATA_ATOMS.match(text)
            if m:
                n = int(m.group(1))
                break
    if n is None:
        rep.problems.append(f"{where}: no LAMMPS '<N> atoms' header line")
    elif n != run["n_atoms"]:
        rep.warnings.append(f"{where}: {n} atoms, the run's n_atoms is {run['n_atoms']}")


def _check_companions(system: str, run: dict, res: Path, rep: CheckReport) -> None:
    for key, rels in companions_of(run).items():
        for rel in rels:
            path = res / rel
            where = f"md/{system} run {run['name']!r} companion {key} {rel}"
            why = _missing(path)
            if why:
                rep.problems.append(f"{where}: {why}")
                continue
            try:
                if key == "colvar":
                    _check_colvar(path, run, where, rep)
                elif key == "hills":
                    _starts_with_fields_time(_plumed_head(path, 0)[0], where, rep)
                elif key == "start_data":
                    _check_start_data(path, run, where, rep)
            except OSError as e:
                rep.problems.append(f"{where}: unreadable: {e}")


def check_report(system: str, md_root: Path = MD_ROOT) -> CheckReport:
    """Problems, warnings and chunk seams of md/<system>'s linked files and companions."""
    rep = CheckReport()
    res = results_dir(system, md_root)
    try:
        doc = load(res / "manifest.yaml")
    except ManifestError as e:
        rep.problems.append(str(e))
        return rep
    if doc["system"] != system:
        rep.problems.append(f"md/{system}: manifest says system {doc['system']!r}")
    for run in doc["runs"]:
        _check_run(system, run, res, rep)
        _check_companions(system, run, res, rep)
    return rep


def check_system(system: str, md_root: Path = MD_ROOT) -> list[str]:
    """Every disagreement between md/<system>'s manifest and its linked files."""
    return check_report(system, md_root).problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("systems", nargs="*", help="default: every md/<system>/")
    ap.add_argument("--check", action="store_true",
                    help="also read each linked file's first frames and last timestep, "
                         "and each companion's first lines")
    ap.add_argument("--seams", action="store_true",
                    help="with --check: print every chunk seam (last step | first step)")
    ap.add_argument("--md-root", type=Path, default=MD_ROOT)
    args = ap.parse_args(argv)
    names = args.systems or systems(args.md_root)
    failed = False
    for system in names:
        path = results_dir(system, args.md_root) / "manifest.yaml"
        if not path.is_file():
            known = systems(args.md_root)
            near = [s for s in known if s.endswith("/" + system)]
            print(f"FAIL {system}: no md/{system}/results/manifest.yaml; the systems are "
                  f"{known}" + (f" (did you mean {' or '.join(near)}?)" if near else ""))
            failed = True
            continue
        try:
            doc = load(path)
        except (ManifestError, OSError) as e:
            print(f"FAIL {system}: {e}")
            failed = True
            continue
        nfiles = sum(len(r["files"]) for r in doc["runs"])
        ncomp = sum(len(rels) for r in doc["runs"] for rels in companions_of(r).values())
        line = f"{system}: {len(doc['runs'])} runs, {nfiles} files"
        if ncomp:
            line += f", {ncomp} companion files"
        if not args.check:
            print(f"ok   {line}")
            continue
        rep = check_report(system, args.md_root)
        kinds: dict[str, int] = {}
        for s in rep.seams:
            kinds[s[5]] = kinds.get(s[5], 0) + 1
        seams = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) or "none"
        if rep.problems:
            failed = True
            print(f"FAIL {line}, {len(rep.problems)} problem(s); seams: {seams}")
        else:
            print(f"ok   {line}, every file checked; seams: {seams}")
        for p in rep.problems:
            print(f"  {p}")
        for w in rep.warnings:
            print(f"  warning: {w}")
        if args.seams:
            for run, fa, la, fb, fb0, verdict in rep.seams:
                print(f"  seam {run}: {fa} ends at step {la} | {fb} starts at step "
                      f"{fb0} ({verdict})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
