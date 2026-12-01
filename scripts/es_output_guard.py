"""Where an enhanced-sampling run may be written; used by `scripts/es_launch.sh`.

A run folder is refused inside (links resolved on both sides): each root of `ROOT_VARIABLES`
that is set; the repository's `md/` and `$ENTROVAMP_MD`; the potential's real folder; the
folders on the way to any input read through a link; and the repository, except
`experiments/<experiment>/_runs/` (git-ignored).
"""
from __future__ import annotations

import os
from pathlib import Path

#: the variables whose folders are protected as whole trees, when set
ROOT_VARIABLES = ("ENTROVAMP_DATA", "ENTROVAMP_LINK_ES_RUNS_ROOT", "ENTROVAMP_LINK_ES_REPO_ROOT")

#: the one folder of the repository a run may be written in (git-ignored, read by nothing)
REPO_RUNS = "_runs"


def linked_folders(p) -> list[Path]:
    """For each link on the path of input ``p``: the folder holding it and its real target
    (a file's folder), both read-only."""
    p = Path(p).absolute()
    cur, found = Path(p.anchor), []
    for part in p.parts[1:]:
        cur = cur / part
        if cur.is_symlink():
            real = Path(os.path.realpath(cur))
            found.append(Path(os.path.realpath(cur.parent)))
            found.append(real if real.is_dir() else real.parent)
    return found


def inside(child: Path, root: Path) -> bool:
    """``child`` is ``root`` or below it, as written or with links resolved."""
    return any(c == r or r in c.parents
               for c in {child, Path(os.path.realpath(child))}
               for r in {root, Path(os.path.realpath(root))})


def _in_repo_runs(path: Path, repo: Path) -> bool:
    """``path`` is in experiments/<experiment>/_runs/ (as written and resolved)."""
    for p in {path, Path(os.path.realpath(path))}:
        try:
            parts = p.relative_to(repo).parts
        except ValueError:
            continue
        if not (len(parts) >= 3 and parts[0] == "experiments" and parts[2] == REPO_RUNS):
            return False
    return True


def output_refusals(out, rundir, repo, env, pot=None, inputs=()) -> list[str]:
    """One refusal line per forbidden root for writing ``rundir`` under ``out`` (``RUNS_OUT``);
    empty if allowed. ``inputs``: every file the run reads (None entries skipped)."""
    out = Path(os.path.normpath(Path(out).absolute()))
    rundir = Path(os.path.normpath(Path(rundir).absolute()))
    repo = Path(repo).resolve()
    forbidden = {}
    for var in ROOT_VARIABLES:
        if env.get(var):
            forbidden[Path(os.path.normpath(Path(env[var]).absolute()))] = f"${var}"
    forbidden[repo / "md"] = "the repository's md/ (links to MD runs)"
    if env.get("ENTROVAMP_MD"):
        forbidden[Path(env["ENTROVAMP_MD"]).absolute()] = "$ENTROVAMP_MD (links to MD runs)"
    if pot is not None and Path(pot).is_file():
        forbidden.setdefault(Path(os.path.realpath(pot)).parent,
                             f"the folder holding the potential {pot}")
    for p in inputs:
        if p is not None:
            for folder in linked_folders(p):
                forbidden.setdefault(folder, f"a folder the input {p} is reached through by "
                                             f"a link")
    refusals = [f"RUNS_OUT={out} lies inside {why} ({root}): read-only; choose a folder of "
                f"your own"
                for root, why in forbidden.items() if inside(out, root) or inside(rundir, root)]
    if not refusals and any(inside(p, repo) and not _in_repo_runs(p, repo)
                            for p in (out, rundir)):
        refusals.append(
            f"RUNS_OUT={out} lies inside the repository ({repo}): a run there is one "
            f"`git add -A` from being committed; choose a folder outside it, or "
            f"experiments/<experiment>/{REPO_RUNS}/ (git-ignored, read by no step)")
    return refusals
