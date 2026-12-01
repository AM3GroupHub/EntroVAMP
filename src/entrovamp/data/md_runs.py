"""Read one run of an ``md/<system>/results/manifest.yaml`` (contract: ``docs/md.md``, "Manifest fields"): :func:`read_md_run`.

A config names a run ``md_run: <system>/<run>``, ``<system>`` one or two folders (``agi``, ``es/agi``).
``timestep_fs`` is the time between saved frames; frames after ``t_eq_ps`` (strictly) are analysed.
``md/`` is ``$ENTROVAMP_MD``, else the nearest ancestor ``md/`` that holds a manifest. Only the types of
the fields read are checked; ``md/manifest.py --check`` validates the whole manifest.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

#: The environment variable that names the ``md/`` folder, overriding the search.
MD_ENV = "ENTROVAMP_MD"
#: What to do about a missing or dangling link; the same words as md/manifest.py.
LINK_HINT = "run `python md/link_results.py` (see md/README.md)"
#: The companion keys of the manifest contract; ``cv_models`` is a list of paths, every other key one path.
COMPANION_KEYS = ("colvar", "hills", "deck", "cv_models", "log", "start_data")
_COMPANION_LISTS = ("cv_models",)
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
#: Where the systems are: ``md/<system>/results/manifest.yaml``, ``<system>`` one or two folders deep.
SYSTEM_GLOBS = ("*/results/manifest.yaml", "*/*/results/manifest.yaml")


class MdRunError(ValueError):
    """An ``md_run`` that does not name a readable run of an ``md/`` manifest."""


class MdRunMissingLink(FileNotFoundError):
    """A file the manifest names is not linked (absent, or a dangling link)."""


def skip_frames_after(t_eq_ps: float, dt_fs: float) -> int:
    """The index of the first frame with time strictly greater than ``t_eq_ps`` (frame k at ``k * dt_fs``)."""
    # + 1e-9: a product that is an integer in exact arithmetic may round to just below it
    return math.floor(float(t_eq_ps) * 1000.0 / float(dt_fs) + 1e-9) + 1


def find_md_root(start: str | Path | None = None) -> Path:
    """The ``md/`` folder: ``$ENTROVAMP_MD``, else the nearest one holding a manifest at or above
    ``start`` (a config file or a directory; None: the working directory)."""
    env = os.environ.get(MD_ENV)
    if env:
        root = Path(env)
        if not root.is_dir():
            raise MdRunError(f"${MD_ENV} = {env} is not a directory; point it at the "
                             f"repository's md/ folder")
        return root
    here = Path.cwd() if start is None else Path(start).absolute()
    if not here.is_dir():
        here = here.parent
    for d in (here, *here.parents):
        # a stray md/ without a manifest must not shadow the repository's
        if (d / "md").is_dir() and any(next((d / "md").glob(g), None) is not None
                                       for g in SYSTEM_GLOBS):
            return d / "md"
    raise MdRunError(f"no md/*/results/manifest.yaml at or above {here} (an md/ folder "
                     f"counts only if it holds one); set ${MD_ENV} to the "
                     f"repository's md/ folder")


def _is_num(x) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x))


@dataclass(frozen=True)
class MdRun:
    """One run of ``md/<system>/results/manifest.yaml``, the fields the analysis uses."""

    system: str
    name: str
    md_root: Path
    files: tuple[str, ...]
    n_atoms: int
    type_map: dict
    timestep_fs: float
    temperature_K: float
    has_velocities: bool
    t_eq_ps: float | None = None
    n_frames_used: int | None = None
    #: companion key -> its paths relative to ``results/`` (one, or the cv_models)
    companions: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """``<system>/<run>``, the form a config names it by."""
        return f"{self.system}/{self.name}"

    @property
    def results_dir(self) -> Path:
        return Path(self.md_root).absolute() / self.system / "results"

    def md_files(self) -> list[str]:
        """The files relative to the ``md/`` folder: ``<system>/results/<file>``."""
        return [f"{self.system}/results/{f}" for f in self.files]

    def paths(self, check: bool = True) -> list[Path]:
        """Absolute paths of the files, in trajectory order; ``check`` raises :class:`MdRunMissingLink`."""
        out = [self.results_dir / f for f in self.files]
        if check:
            self._check_links(out, f"md/{self.system} run {self.name!r}")
        return out

    def companion(self, key: str) -> list[Path]:
        """Absolute paths of the companion ``key`` (one path; the list for ``cv_models``), links checked."""
        if key not in COMPANION_KEYS:
            raise MdRunError(f"{key!r} is not a companion key; the manifest contract's "
                             f"keys are {', '.join(COMPANION_KEYS)}")
        if key not in self.companions:
            raise MdRunError(f"md/{self.system} run {self.name!r} has no companion "
                             f"{key!r}; it has {sorted(self.companions) or 'none'}")
        out = [self.results_dir / f for f in self.companions[key]]
        self._check_links(out, f"md/{self.system} run {self.name!r} companion {key}")
        return out

    @staticmethod
    def _check_links(paths: list[Path], where: str) -> None:
        for p in paths:
            if p.exists():
                continue
            if p.is_symlink():
                why = (f"{p} is a dangling link to {os.readlink(p)}; fix "
                       f"md/results_map.yaml and {LINK_HINT}")
            else:
                why = f"{p} is missing; {LINK_HINT}"
            raise MdRunMissingLink(f"{where}: {why}")

    def skip_frames(self) -> int | None:
        """The first frame after ``t_eq_ps`` (:func:`skip_frames_after`), or None without a cut."""
        if self.t_eq_ps is None:
            return None
        return skip_frames_after(self.t_eq_ps, self.timestep_fs)


def _elsewhere(root: Path, name: str, skip: str) -> list[str]:
    """``<system>/<name>`` of every other system under ``root`` whose manifest has a run ``name``."""
    out = []
    for g in SYSTEM_GLOBS:
        for path in sorted(root.glob(g)):
            system = path.parent.parent.relative_to(root).as_posix()
            if system == skip:
                continue
            try:
                doc = yaml.safe_load(path.read_text())
            except (OSError, yaml.YAMLError):
                continue
            runs = doc.get("runs") if isinstance(doc, dict) else None
            if isinstance(runs, list) and any(isinstance(r, dict) and r.get("name") == name
                                              for r in runs):
                out.append(f"{system}/{name}")
    return sorted(out)


def _hint(root: Path, name: str, skip: str) -> str:
    other = _elsewhere(root, name, skip)
    return f"; a run of that name is {' and '.join(other)}" if other else ""


def read_md_run(md_run: str, md_root: str | Path | None = None,
                start: str | Path | None = None) -> MdRun:
    """The run ``md_run`` (``"<system>/<run>"``, e.g. ``es/agi/alpha_380K_npt``) of the ``md/`` folder
    ``md_root`` (None: :func:`find_md_root` from ``start``); the files are not opened."""
    text = str(md_run) if md_run is not None else ""
    parts = text.split("/")
    if len(parts) not in (2, 3) or not all(_NAME.match(p) for p in parts):
        raise MdRunError(f"md_run must be <system>/<run>, the system a folder of md/ "
                         f"(agi, es/agi) and the run a name of its manifest; got "
                         f"{md_run!r}")
    system, name = "/".join(parts[:-1]), parts[-1]
    root = Path(md_root) if md_root is not None else find_md_root(start)
    path = root / system / "results" / "manifest.yaml"
    if not path.is_file():
        known = sorted(p.parent.parent.relative_to(root).as_posix()
                       for g in SYSTEM_GLOBS for p in root.glob(g))
        raise MdRunError(f"md_run {text}: no manifest at {path}; the systems under "
                         f"{root} are {known}{_hint(root, name, system)}")
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, dict) or not isinstance(doc.get("runs"), list):
        raise MdRunError(f"{path} is not a manifest (no runs list); see md/README.md")
    runs = [r for r in doc["runs"] if isinstance(r, dict)]
    found = [r for r in runs if r.get("name") == name]
    if not found:
        raise MdRunError(f"md/{system}: no run {name!r}; the manifest has "
                         f"{[r.get('name') for r in runs]}{_hint(root, name, system)}")
    if len(found) > 1:
        raise MdRunError(f"md/{system}: run {name!r} appears {len(found)} times")
    r = found[0]
    where = f"md/{system} run {name!r}"

    def need(key, ok, what):
        if key not in r or not ok(r[key]):
            raise MdRunError(f"{where}: {key} must be {what}, got {r.get(key)!r} "
                             f"(python md/manifest.py validates the whole manifest)")
        return r[key]

    files = need("files", lambda v: isinstance(v, list) and v
                 and all(isinstance(f, str) and f for f in v), "a non-empty list of paths")
    n_atoms = need("n_atoms", lambda v: isinstance(v, int) and not isinstance(v, bool)
                   and v > 0, "a positive integer")
    tmap = need("type_map", lambda v: isinstance(v, dict) and v and all(
        isinstance(k, int) and isinstance(e, str) for k, e in v.items()),
        "a mapping LAMMPS type (int) -> element symbol")
    dt = need("timestep_fs", lambda v: _is_num(v) and v > 0, "a positive number")
    temp = need("temperature_K", lambda v: _is_num(v) and v > 0, "a positive number")
    has_v = need("has_velocities", lambda v: isinstance(v, bool), "true or false")
    t_eq = r.get("t_eq_ps")
    if t_eq is not None and not (_is_num(t_eq) and t_eq >= 0):
        raise MdRunError(f"{where}: t_eq_ps must be a number >= 0, got {t_eq!r}")
    used = r.get("n_frames_used")
    if used is not None and not (isinstance(used, int) and not isinstance(used, bool)
                                 and used > 0):
        raise MdRunError(f"{where}: n_frames_used must be a positive integer, got "
                         f"{used!r}")
    return MdRun(system=system, name=name, md_root=root, files=tuple(files),
                 n_atoms=n_atoms, type_map=dict(tmap), timestep_fs=dt,
                 temperature_K=temp, has_velocities=has_v, t_eq_ps=t_eq,
                 n_frames_used=used, companions=_read_companions(r, where))


def _read_companions(r: dict, where: str) -> dict[str, tuple[str, ...]]:
    """A run's ``companions`` as ``{key: (path, ...)}`` in manifest order (``{}``: none); shapes checked."""
    if "companions" not in r:
        return {}
    comp = r["companions"]

    def refuse(why):
        raise MdRunError(f"{where}: companions {why} (python md/manifest.py validates "
                         f"the whole manifest)")

    if not isinstance(comp, dict) or not comp:
        refuse(f"must be a non-empty mapping key -> path, got {comp!r}")
    out: dict[str, tuple[str, ...]] = {}
    for key, val in comp.items():
        if key not in COMPANION_KEYS:
            refuse(f"has unknown key {key!r}; the keys are {', '.join(COMPANION_KEYS)}")
        vals = val if key in _COMPANION_LISTS else [val]
        if not (isinstance(vals, list) and vals
                and all(isinstance(v, str) and v for v in vals)):
            refuse(f"{key} must be " + ("a non-empty list of paths"
                                        if key in _COMPANION_LISTS else "one path")
                   + f", got {val!r}")
        out[key] = tuple(vals)
    return out
