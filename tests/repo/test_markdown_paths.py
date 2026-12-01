"""Every repository path a committed Markdown file names in backticks exists.

A sentence that points a reader at a file or folder that is gone (a figure folder
removed, a script renamed, a layout moved) is false the day it is left behind. This
test reads every tracked ``*.md`` file (``git ls-files``), takes each backticked span
that looks like a repository-relative path -- one word that starts with a top-level
entry of the repository (``src/``, ``experiments/``, ``README.md``, ...) -- and checks
that the path exists in the checkout.

What is not checked, and why:

* Spans holding a placeholder or a pattern (``<system>``, ``*``, ``{a,b}``, ``$VAR``,
  ``...``): they name a family of paths, not one.
* Paths git ignores (``git check-ignore``): outputs a run writes, machine-local maps
  and links (``figures/out/``, ``checkpoints/<run>``, ``md/<system>/results/<file>``,
  ``md/results_map.yaml``), which a fresh clone does not have.
* ``EXEMPT`` below: paths that are named on purpose although they are not in the tree,
  each with its reason and the Markdown files allowed to name it.

Bare mode: it needs only the checkout and ``git``.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

#: Where a path is also looked up: a document may name the package's modules
#: relative to the package (``data/lammps_dump.py`` is ``src/entrovamp/data/...``).
ALSO_UNDER = ("src/entrovamp",)

#: Paths named on purpose that are not in a fresh checkout (and are not git-ignored):
#: path -> (reason, the Markdown files allowed to name it). The same path named in any
#: other file fails. Keep this list short; a new entry needs a reason a reader accepts.
EXEMPT: dict[str, tuple[str, tuple[str, ...]]] = {
    # --- not a path of this tree: a path of another project, named with it ---
    'src/PYTHON/python_impl.cpp': ('a LAMMPS source file',
        ('docs/env_es.md',)),
    'src/fix_nh.cpp': ('a LAMMPS source file',
        ('docs/md.md',)),
    'src/metatomic/metatomic.cpp': ('a PLUMED source file',
        ('THIRD_PARTY.md',)),
    # --- a path of this tree named as gone, in a sentence that says so ---
    'figures/earlier': ('the folder for earlier versions of current figures; none today',
        ('docs/figures.md',)),
}

_SPAN = re.compile(r"`([^`\n]+)`")
_PLACEHOLDER = re.compile(r"[<>*{}$\[\]]|\.\.\.|…")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"not a git checkout ({exc})")


def _markdown_files() -> list[str]:
    return [f for f in _git("ls-files", "-z", "--", "*.md").split("\0")
            if f]


def _top_level() -> set[str]:
    return {f.split("/", 1)[0] for f in _git("ls-files", "-z").split("\0") if f}


def _candidate(span: str, top: set[str]) -> str | None:
    """The repository path a backticked span names, or None if it names none."""
    s = span.strip()
    if " " in s or "=" in s or _PLACEHOLDER.search(s) or "://" in s:
        return None
    s = s.split("::", 1)[0]                       # tests/test_x.py::test_name
    s = re.sub(r":[0-9][0-9,\-]*$", "", s)        # file.py:12 / file.py:12-30
    s = s.rstrip(".,;:)").rstrip("/")
    if s.startswith("./"):
        s = s[2:]
    if not s or s.split("/", 1)[0] not in top:
        return None
    if "/" not in s and "." not in s:             # a bare word such as `data` or `md`
        return None
    return s


def _ignored(paths: list[str]) -> set[str]:
    if not paths:
        return set()
    out = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=REPO,
                         input="\n".join(paths), capture_output=True, text=True)
    return set(out.stdout.split())


def _missing() -> list[str]:
    top = _top_level()
    named: dict[str, list[str]] = {}
    for md in _markdown_files():
        text = (REPO / md).read_text(encoding="utf-8", errors="replace")
        for m in _SPAN.finditer(text):
            p = _candidate(m.group(1), top)
            if p is None or md in EXEMPT.get(p, ("", ()))[1] or (REPO / p).exists() \
                    or (REPO / md).parent.joinpath(p).exists() \
                    or any((REPO / d / p).exists() for d in ALSO_UNDER):
                continue
            named.setdefault(p, []).append(md)
    ignored = _ignored(sorted(named))
    # a path under an ignored folder (e.g. figures/out/x/y.pdf) is ignored too
    ignored |= {p for p in named
                if _ignored(["/".join(p.split("/")[:i]) + "/"
                             for i in range(1, p.count("/") + 2)])}
    return [f"{p}  (named in {', '.join(sorted(set(named[p])))})"
            for p in sorted(named) if p not in ignored]


def test_every_backticked_repository_path_of_the_markdown_exists():
    missing = _missing()
    assert not missing, ("a committed Markdown file names a path that is not in the "
                         "tree (fix the sentence, or add the path to EXEMPT with its "
                         "reason):\n  " + "\n  ".join(missing))


def test_the_check_finds_a_missing_path_and_skips_what_it_should():
    top = {"figures", "src", "README.md"}
    assert _candidate("figures/earlier/lps_stability/", top) == "figures/earlier/lps_stability"
    assert _candidate("src/entrovamp/cli.py:115-125", top) == "src/entrovamp/cli.py"
    assert _candidate("README.md", top) == "README.md"
    for span in ("figures/<name>/draw.py", "figures/*/figdata", "pip install -e .",
                 "md/{agi,li3ps4}", "ENTROVAMP_DATA=x", "run/07_md.sh", "figures"):
        assert _candidate(span, top) is None, span
    assert not (REPO / "figures/earlier/lps_stability").exists()


def test_every_exemption_is_still_needed():
    """An EXEMPT entry whose path now exists, or that its files no longer name, is
    dead: it would let a later, wrong mention of that path pass unseen."""
    for p, (_, files) in EXEMPT.items():
        assert not (REPO / p).exists(), f"{p} exists now: drop its exemption"
        for md in files:
            assert f"`{p}" in (REPO / md).read_text(), (
                f"{md} no longer names {p}: drop it from the exemption")
