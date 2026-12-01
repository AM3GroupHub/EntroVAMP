"""The repository's binding invariants, enforced rather than reviewed.

The package knows HOW, an experiment knows WHICH. A system name or an absolute
path in src/ is how that erodes -- one comment at a time, each individually
harmless.

And the repository's rule (.github/CONTRIBUTING.md): no absolute path of a machine, user name or
person's name in a committed file. Checked here over EVERY tracked file (``git
ls-files``), with no file exempt: the only allowance is hit by hit, for the fake paths
other guards' tests feed their own checkers (:data:`EXEMPT_HITS`). The machine paths
the repository's people need live in git-ignored, machine-local files
(:data:`MACHINE_LOCAL_FILES`).

The planted lines this file tests its checkers with are assembled at run time from
:data:`_S`, :data:`_H`, :data:`_U`, :data:`_ID` and :data:`_ID7`, so that the file
itself holds no literal path or account id and needs no exemption of its own.
"""
import re
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "entrovamp"
REPO = SRC.parents[1]
PY_FILES = sorted(SRC.rglob("*.py"))

# Systems we have run. A package that mentions them by name is one an outsider
# cannot tell is general.
SYSTEM_NAMES = ("AgI", "Li3PS4", "LPS", "a-Li3PS4", "b-Li3PS4", "g-Li3PS4")
# Checkpoint- and run-directory names from our campaigns. A temperature on its
# own is allowed: a docstring example needs concrete numbers, and "800 K" does
# not tell anyone which system this package was built for.
RUN_SPECIFIC = re.compile(r"_persite_|_lag\d+_seed\d+|checkpoints_[A-Za-z]")
# Lines that cite a source file are provenance, not hardcoding, for the system-name and
# run-name checks ONLY: an absolute path is never provenance. Bare `enhanced_sampling` is
# the data tree's directory (`enhanced_sampling/AgI_380K/...`), which is exactly what a
# hardcoded path in src/ would name, so it must not exempt a line.
PROVENANCE = re.compile(r"[Pp]orted|``scripts/|source says")
ABSOLUTE_PATH = re.compile(r"[\"'`(\s](/home/|/scratch/|/Users/|~/)")

#: Path roots and an account id, joined at run time (see the module docstring).
_S, _H, _U = "/scr" "atch", "/ho" "me", "/Us" "ers"
_ID = "e0" "123456"
#: A made-up id of the cluster's general form (a letter and seven digits).
_ID7 = "a" "7654321"


def _line_offends(line: str, pattern, is_regex=False) -> bool:
    """One src/ line: does it hit ``pattern`` without being a provenance line?"""
    hit = (pattern.search(line) if is_regex
           else any(name in line for name in pattern))
    return bool(hit) and not PROVENANCE.search(line)


def _offenders(pattern, is_regex=False):
    bad = []
    for path in PY_FILES:
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if _line_offends(line, pattern, is_regex):
                bad.append(f"{path.relative_to(SRC)}:{i}: {line.strip()[:90]}")
    return bad


def _src_line_offends(line: str) -> bool:
    """Any of the three src/ checks: system name, run-specific string, absolute path.
    The provenance exemption applies to the first two only."""
    return (_line_offends(line, SYSTEM_NAMES)
            or _line_offends(line, RUN_SPECIFIC, is_regex=True)
            or bool(ABSOLUTE_PATH.search(line)))


def test_no_system_names_in_the_package():
    assert not _offenders(SYSTEM_NAMES), (
        "system names belong in an experiment's system.yaml:\n" + "\n".join(_offenders(SYSTEM_NAMES)))


def test_no_run_specific_strings_in_the_package():
    bad = _offenders(RUN_SPECIFIC, is_regex=True)
    assert not bad, "run-specific strings in src/:\n" + "\n".join(bad)


def test_no_absolute_paths_in_the_package():
    bad = [f"{p.relative_to(SRC)}:{i}: {line.strip()[:90]}" for p in PY_FILES
           for i, line in enumerate(p.read_text().splitlines(), 1)
           if ABSOLUTE_PATH.search(line)]
    assert not bad, "absolute paths in src/:\n" + "\n".join(bad)


#: The holes the provenance exemption had. Bare ``enhanced_sampling`` (the data tree's
#: directory name) used to exempt the first two; ``ported`` and the like exempted an
#: absolute path (the last four).
PLANTED_SRC_LINES = [
    'DEFAULT_NPZ = "enhanced_sampling/AgI_380K/datasets/agi_joint_mh1_380.npz"',
    f'ARCHIVE = "{_S}/users/someone/entrovamp_data/enhanced_sampling/AgI_380K"',
    f'ARCHIVE = "{_S}/users/someone/research/Data/AgI/alpha-AgI-NVT-400K.dump"',
    f'OLD_SRC = Path("{_H}/users/someone/research")',
    f'CKPT = "{_S}/users/someone/research/checkpoints/x/y_lag30_seed42"',
    f'x = load("{_S}/users/someone/data/AgI.npz")  # ported',
]
#: A genuine provenance line says the code is ported.
PROVENANCE_SRC_LINES = [
    "# ported from the research code, as it did for the AgI campaign",
]


@pytest.mark.parametrize("line", PLANTED_SRC_LINES)
def test_a_data_tree_path_in_src_is_not_provenance(line):
    assert _src_line_offends(line), line


@pytest.mark.parametrize("line", PROVENANCE_SRC_LINES)
def test_a_line_citing_the_source_repository_is_provenance(line):
    assert any(name in line for name in SYSTEM_NAMES)      # it would hit without it
    assert not _src_line_offends(line), line


def test_the_provenance_pattern_has_no_dead_alternative():
    """``\\\\.py:\\\\d+`` in a raw string never matched ``file.py:123``;
    it was removed rather than fixed, which would have widened the exemption."""
    assert not PROVENANCE.search("see encoder.py:123")
    assert PROVENANCE.search("ported from the research code")


# ------------------------------------------------- every tracked file: paths, ids, names
#: A path on a machine: below /scratch, /home or /Users, or home-relative (~/...). The
#: path is judged by its components: one that only names the tree's layout ("users") or
#: elides it ("...") is prose about a path, not a path; any other component makes it a
#: path of some machine. So "/scratch/users/..." and "/home/users/" pass, and a user's
#: folder under /home or /Users, a "~/" path and "/scratch/users/<user>/..." with a real
#: name in place of <user> do not.
MACHINE_PATH = re.compile(r"(?:/scratch|/home|/Users)((?:/[\w.@+-]+)+)"
                          r"|(?<![\w$])~((?:/[\w.@+-]+)+)")
LAYOUT_COMPONENTS = frozenset({"users"})
#: An account id of the university cluster this repository was written on: a lower-case
#: letter and seven digits. Bounded by "not a letter or digit" before, not by ``\b``:
#: ``\b`` fails next to ``_`` and letters, so a joined id (``<id>_runs``, ``run_<id>``)
#: slipped by. After it: for the ``e0`` form "not a digit", so ``<id>x`` is caught; for
#: any other letter "not a hex digit", so that the first eight characters of a sha256 or
#: a commit hash (``a5617222c906...``) are not taken for an id.
ACCOUNT_ID = re.compile(r"(?<![A-Za-z0-9])(?:e0\d{6}(?!\d)|[a-z]\d{7}(?![0-9A-Fa-f]))")


def machine_path_hits(line: str) -> list[str]:
    """The machine paths and account ids in one line (none: [])."""
    hits = []
    for m in MACHINE_PATH.finditer(line):
        parts = (m.group(1) or m.group(2)).split("/")[1:]
        if any(p not in LAYOUT_COMPONENTS and set(p) != {"."} for p in parts):
            hits.append(m.group(0))
    hits += ACCOUNT_ID.findall(line)
    return hits


def cluster_path_lines(text: str) -> list[str]:
    """Lines of one text that name a machine path or an account id. No prose
    exemption: a comment recording a real path publishes it as much as code does."""
    return [f"{i}: {line.strip()[:90]}" for i, line in enumerate(text.splitlines(), 1)
            if machine_path_hits(line)]


#: No tracked file is exempt from the scan. Until 2026-11-17 a list of exempt files
#: covered the internal design and hand-off documents (removed) and four pointer lists
#: of md/ (moved to the machine-local md/local_pointers.md); a list of that kind is
#: not to come back. A machine path somebody needs goes in a file of
#: MACHINE_LOCAL_FILES.
#:
#: Planted fixtures of OTHER guards: a fake path or id a test feeds its own checker.
#: ``{file: {exact hit}}``; any other hit in the same file still fails.
EXEMPT_HITS = {
    "tests/experiments/test_experiment_contract.py": {f"{_S}/users/someone/Data/AgI/alpha.dump"},
}

#: The machine-local files that may hold this machine's paths and people: git-ignored,
#: never committed (.gitignore says why for each).
MACHINE_LOCAL_FILES = ("md/local_pointers.md", "md/results_map.yaml",
                       "tests/machine_paths.yaml", "tests/private_names.txt")


def _tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True,
                             check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"not a git checkout, no list of tracked files ({exc})")
    return [p for p in out.stdout.decode().split("\0") if p]


def _text(path: Path) -> str | None:
    """A tracked file's text, or None for a binary (NUL byte, or not UTF-8)."""
    data = path.read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _scan(files, hits_of, read: set | None = None) -> list[str]:
    """The hits of ``hits_of`` in every text file of ``files``; each file read is added
    to ``read`` when given (what the coverage test checks)."""
    bad = []
    for rel in files:
        path = REPO / rel
        if not path.is_file():           # deleted in the working tree, not yet committed
            continue
        text = _text(path)
        if text is None:
            continue
        if read is not None:
            read.add(rel)
        allowed = EXEMPT_HITS.get(rel, set())
        for i, line in enumerate(text.splitlines(), 1):
            hits = [h for h in hits_of(line) if h not in allowed]
            if hits:
                bad.append(f"{rel}:{i}: {hits}")
    return bad


def test_no_machine_path_in_a_tracked_file():
    """Every tracked file, not a list of globs: the guard used to read 265 of 515,
    and md/, docs/, tests/, every README and the launch decks were
    outside it."""
    bad = _scan(_tracked_files(), machine_path_hits)
    assert not bad, ("machine paths or account ids in tracked files (.github/CONTRIBUTING.md: none in a "
                     "committed file, no file exempt; a path somebody needs goes in a "
                     "machine-local file, MACHINE_LOCAL_FILES):\n" + "\n".join(bad))


def test_no_file_level_exemption_exists():
    """The file-level exemption list is gone and stays gone: the module defines none,
    and the scan reads every tracked text file, among them the files that now hold what
    the four md/ pointer lists' files held (the system READMEs and docs/md.md)."""
    assert "EXEMPT_FILES" not in globals() and "_is_exempt_file" not in globals()
    files = _tracked_files()
    read: set[str] = set()
    _scan(files, lambda line: [], read)
    text_files = {f for f in files if (REPO / f).is_file() and _text(REPO / f) is not None}
    assert read == text_files
    for expect in ("md/agi/README.md", "md/li3ps4/README.md", "md/es/agi/README.md",
                   "docs/md.md", ".github/CONTRIBUTING.md"):
        assert expect in read, f"{expect} is not scanned"


#: Folders of local tool state (an editor's or a tool's settings, plans, worktrees): they
#: hold a developer's machine paths, so every hidden folder at the top is ignored as a
#: whole. A file inside each of two such folders stands for them.
LOCAL_TOOL_STATE = (".tool/settings.local.json", ".notes/notes.md")


def test_the_machine_local_files_stay_out_of_git():
    """Each machine-local file, and each tool-state folder, is untracked and ignored BY
    THE COMMITTED .gitignore: a fresh clone has no .git/info/exclude or global excludes
    file of this machine, so neither may be what keeps the file out here."""
    files = set(_tracked_files())
    for rel in MACHINE_LOCAL_FILES:
        assert rel not in files, f"{rel} is tracked"
    for rel in LOCAL_TOOL_STATE:
        folder = rel.split("/")[0] + "/"
        assert not any(f.startswith(folder) for f in files), f"{folder} is tracked"
    for rel in MACHINE_LOCAL_FILES + LOCAL_TOOL_STATE:
        r = subprocess.run(["git", "-c", "core.excludesFile=/dev/null", "check-ignore",
                            "-v", "--no-index", rel], cwd=REPO, capture_output=True,
                           text=True)
        # "<source>:<line>:<pattern>\t<path>"; .gitignore outranks .git/info/exclude
        source, _, pattern = r.stdout.split("\t")[0].split(":", 2) if r.stdout else ("", "", "")
        assert r.returncode == 0 and source == ".gitignore" and not pattern.startswith("!"), (
            f"{rel} is not ignored by .gitignore (git: {r.stdout.strip() or 'not ignored'})")


#: Folders a machine may make a symlink (into scratch, an archive or a venv prefix): the
#: run scripts' outputs beside an experiment's configs, the figures' output, the
#: environment prefixes and the tool-state folders. A link's target is an absolute path.
SYMLINKABLE_FOLDERS = ("experiments/es_agi/_traj", "experiments/es_agi/_runs",
                       "experiments/es_agi/_reproduce", "experiments/es_agi/data",
                       "experiments/es_agi/diagnose", "figures/out", ".venv-entrovamp",
                       ".venv-entrovamp_plumed_build", ".tool", ".notes")


def _untracked(repo: Path) -> list[str]:
    out = subprocess.run(["git", "-c", "core.excludesFile=/dev/null", "status",
                          "--porcelain", "--untracked-files=all"], cwd=repo,
                         capture_output=True, text=True, check=True).stdout
    return sorted(ln[3:] for ln in out.splitlines() if ln.startswith("?? "))


def test_a_symlinked_output_folder_is_ignored(tmp_path):
    """git applies a .gitignore pattern that ends in "/" to a real folder only: a symlink
    of that name shows as untracked, and ``git add -A`` would commit a link to a machine
    path. In a scratch repository holding the committed .gitignore, a link of each name
    of SYMLINKABLE_FOLDERS is ignored, and a file beside them is not."""
    import shutil
    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    shutil.copy(REPO / ".gitignore", repo / ".gitignore")
    (tmp_path / "elsewhere").mkdir()
    for rel in SYMLINKABLE_FOLDERS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    (repo / "experiments" / "es_agi" / "README.md").write_text("x\n")
    assert _untracked(repo) == [".gitignore", "experiments/es_agi/README.md"]


def tracked_symlinks(repo: Path, *paths: str) -> list[str]:
    """The paths the index of ``repo`` holds as a symlink (mode 120000), under ``paths``
    (the whole tree when none is given)."""
    try:
        out = subprocess.run(["git", "ls-files", "-s", "-z", "--", *paths], cwd=repo,
                             capture_output=True, check=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"not a git checkout, no list of tracked files ({exc})")
    # "<mode> <blob> <stage>\t<path>"
    return [e.split("\t", 1)[1] for e in out.split("\0") if e.startswith("120000 ")]


def test_no_tracked_symlink():
    """No tracked file anywhere is a symlink: its target is an absolute path valid on one
    machine (md/<system>/results/, checkpoints/<system>/, an experiment's _traj/ are
    links made per machine and git-ignored). The path guard reads a file's text, not a
    link's target, so this is what keeps such a path out."""
    links = tracked_symlinks(REPO)
    assert links == [], f"tracked symlinks (make them per machine, git-ignored): {links}"


def test_the_symlink_guard_finds_a_planted_link(tmp_path):
    """A link staged in a scratch repository, under any folder, is found; a file is not."""
    repo = tmp_path / "r"
    (repo / "experiments" / "es_agi").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "experiments" / "es_agi" / "_traj").symlink_to(tmp_path)
    (repo / "README.md").write_text("x\n")
    subprocess.run(["git", "add", "-f", "."], cwd=repo, check=True)
    assert tracked_symlinks(repo) == ["experiments/es_agi/_traj"]
    assert tracked_symlinks(repo, "md") == []


def test_the_exemptions_are_live():
    """Every exempt hit is still in its file: an entry that covers nothing is a hole
    waiting for a new file of that name."""
    for rel, allowed in EXEMPT_HITS.items():
        text = (REPO / rel).read_text()
        seen = {h for line in text.splitlines() for h in machine_path_hits(line)}
        assert allowed <= seen, (rel, sorted(allowed - seen))


#: A file holding the forbidden names, one token per line: git-ignored and machine-local,
#: so that forbidding a name does not write it into the repository.
PRIVATE_NAMES = REPO / "tests" / "private_names.txt"


def _private_names() -> list[str]:
    if not PRIVATE_NAMES.is_file():
        return []
    return [t.strip() for t in PRIVATE_NAMES.read_text().splitlines()
            if t.strip() and not t.lstrip().startswith("#")]


def name_hits(line: str, names) -> list[str]:
    """The tokens of ``names`` in ``line``, case-insensitive, bounded by anything but a
    letter or digit: ``_`` and ``-`` bound a word too, so a name joined into a file or
    folder name (``baseline_<name>``, ``main_<initials>.tex``) is found. A line of a
    notebook's stored image (``"image/png": "<base64>"``) is not read: two letters of
    base64 match an initial by chance."""
    if '"image/png"' in line:
        return []
    return [n for n in names if re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])",
                                          line, re.IGNORECASE)]


def test_no_private_name_in_a_tracked_file():
    names = _private_names()
    if not names:
        pytest.skip("no tests/private_names.txt: to run this guard, write that file "
                    "(git-ignored, never committed) with one name, surname or set of "
                    "initials to forbid per line ('#' starts a comment line)")
    bad = _scan(_tracked_files(), lambda line: name_hits(line, names))
    assert not bad, ("a private name in tracked files (.github/CONTRIBUTING.md):\n"
                     + "\n".join(bad))


def test_the_name_check_finds_a_planted_name():
    """On a synthetic list (the real one is machine-local and never committed)."""
    names = ["zebedee", "qx"]
    assert name_hits("as Q. Zebedee said", names) == ["zebedee"]
    assert name_hits("a zebedeean forge", names) == []
    assert name_hits("src/baseline_zebedee/quests.py", names) == ["zebedee"]
    assert name_hits("main_qx.tex and zebedee-notes", names) == ["zebedee", "qx"]
    assert name_hits("Qx2 or aqx", names) == []
    assert name_hits('     "image/png": "iVBORw0KGgoAAAqx+AAA/qx/zebedee"', names) == []


#: Words that name a person of the project instead of the data: the repository says what
#: a source is and where (the reference tree, a figure's figdata/, the iso exp-cell
#: chains), never whose. Assembled at run time, so that this file holds none of them.
#: The nouns take a plural; the pronouns are matched as written ("hiss" is no hit).
PERSON_NOUNS = ("co" "-author", "co" "author", "co" "_author", "col" "laborator")
PERSON_WORDS = PERSON_NOUNS + ("co" "-authored", "co" "authored", "h" "er", "h" "ers",
                               "sh" "e", "h" "is", "h" "im", "h" "erself", "h" "imself")
#: Bounded by anything but a letter: ``_``, ``-`` and a digit bound a word (``<word>_sieve``,
#: ``<word>2``).
_PERSON = re.compile(
    r"(?<![A-Za-z])("
    + "|".join(re.escape(w) + ("s?" if w in PERSON_NOUNS else "") for w in PERSON_WORDS)
    + r")(?![A-Za-z])", re.IGNORECASE)
#: The pronoun "h" "e", case-sensitive: lower case or capitalised, not an all-capitals
#: name (a figure's height constant); helium's symbol quoted as a mapping key ('He': 2,
#: the periodic table of the package) is removed from the line before the match.
_HE = re.compile(r"(?<![A-Za-z])[hH]" "e(?![A-Za-z])")
_HELIUM = re.compile(r"""(["'])H""" r"""e\1""")
_TOKEN = re.compile(r"[A-Za-z0-9_.-]+")
#: camelCase is split before matching: ``<Word>Count`` holds the word.
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")

#: Allowed remainders, ``{file: {exact token}}``: names of external things that hold a
#: word, kept as they are. Authors of a cited published work and upstream licence or
#: copyright notices would be listed here too; none holds a word today.
PERSON_WORD_REMAINDERS: dict[str, set[str]] = {}


def person_word_hits(line: str) -> list[str]:
    """The tokens of ``line`` (runs of letters, digits, ``_ . -``) holding a word of
    :data:`PERSON_WORDS`, bounded by anything but a letter or digit: ``_`` bounds a word,
    so a key or a test name built on one (``<word>_sieve``, ``test_..._<word>s``) is found,
    and camelCase is split first.
    A notebook's stored image line is not read (base64 matches a short word by chance)."""
    if '"image/png"' in line:
        return []
    line = _HELIUM.sub(" ", line)
    out = []
    for t in _TOKEN.findall(line):
        split = _CAMEL.sub("_", t)
        if (_PERSON.search(split) or _HE.search(split)
                or _NOUN_UNHYPHENATED.search(split.replace("-", ""))):
            out.append(t)
    return out


#: The nouns with every hyphen of a token dropped, so that a noun split by a hyphen
#: inside a line is found; nouns only (a pronoun is short enough to form by chance).
_NOUN_UNHYPHENATED = re.compile(
    r"(?<![A-Za-z])("
    + "|".join(sorted({re.escape(w.replace("-", "")) + ("s?" if w in PERSON_NOUNS else "")
                       for w in PERSON_WORDS if "author" in w or "laborator" in w}))
    + r")(?![A-Za-z])", re.IGNORECASE)
#: A word hyphenated at a line's end: ``<left>-`` and, on the next line after indentation
#: and any comment, quote, list or string marker, ``<right>``. A notebook's JSON keeps a
#: cell's line break as ``\n",`` before the next line's opening quote.
_BROKEN = re.compile(r"([A-Za-z0-9_.]*[A-Za-z])-[ \t]*(?:\\n)?(?:\",)?[ \t]*\r?\n"
                     r"[ \t#>*/\"]*([A-Za-z][A-Za-z0-9_.'-]*)")


def text_person_word_hits(text: str) -> list[tuple[int, str]]:
    """``(line number, token)`` for every hit of :func:`person_word_hits` in ``text``,
    line by line, and for every word hyphenated over a line break that forms a word of
    PERSON_WORDS joined with or without its hyphen (``co-`` / ``author``) where neither
    half is a hit on its own line already."""
    out = [(i, t) for i, line in enumerate(text.splitlines(), 1)
           for t in person_word_hits(line)]
    for m in _BROKEN.finditer(text):
        left, right = m.group(1), m.group(2)
        if person_word_hits(left) or person_word_hits(right):
            continue
        for joined in (f"{left}-{right}", left + right):
            hits = person_word_hits(joined)
            if hits:
                out.append((text.count("\n", 0, m.start()) + 1, hits[0]))
                break
    return out


def test_no_tracked_file_names_a_person_of_the_project():
    """Every tracked text file: provenance is what and where (which run set, script,
    file, commit; recomputed here or taken as data), never who. The only hits allowed
    are the external names of PERSON_WORD_REMAINDERS, token by token. A word hyphenated
    over a line break counts as written whole."""
    bad = []
    for rel in _tracked_files():
        path = REPO / rel
        text = _text(path) if path.is_file() else None
        if text is None:
            continue
        allowed = PERSON_WORD_REMAINDERS.get(rel, set())
        for i, t in text_person_word_hits(text):
            if t not in allowed:
                bad.append(f"{rel}:{i}: {t}")
    assert not bad, ("a word naming a person of the project in tracked files (name the "
                     "data by what and where it is: the reference tree, the reference "
                     "values, a figure's figdata/):\n" + "\n".join(bad))


def test_the_person_word_remainders_are_live():
    """Every allowed token is still in its file: an entry that covers nothing is a hole."""
    for rel, allowed in PERSON_WORD_REMAINDERS.items():
        text = (REPO / rel).read_text()
        seen = {t for line in text.splitlines() for t in person_word_hits(line)}
        assert allowed <= seen, (rel, sorted(allowed - seen))


@pytest.mark.parametrize("line, hits", [
    ("the " + "co" "-author's table", 1),
    ("ours against " + "h" "ers", 1),
    ('expected["' + "h" "ers" + '"]["points"]', 1),
    ("point['" + "h" "er" + "_sieve']", 1),
    ("def test_the_" + "co" "authors" + "_saved_spectra():", 1),
    ("a " + "Col" "laborator" + "'s VDOS folder", 1),
    ("as " + "sh" "e" + " wrote " + "h" "is" + " script", 2),
    ("here, there, Hermite, shell, thesis, other_than_42, ushers, hiss", 0),
    ('     "image/png": "iVBORw0K' + "h" "er" + '+AAA"', 0),
    ("n = " + "H" "ers" + "Count + " + "co" "author" + "Table", 2),
    ("the " + "co" "_author" + " key and " + "h" "er" + "2", 2),
    ("a paper " + "co" "-authored" + " by them; " + "co" "authored", 2),
    ("H" "e" + " ran it; " + "s/" "h" "e" + " did", 2),
    ("then " + "h" "e" + " wrote", 1),
    ("""Z = {"H": 1, '""" + "H" "e" + """': 2, "Li": 3}""", 0),
    ("H" "E" + " = 2.43 + DH; the, them, hex 0xbe1f", 0),
])
def test_the_person_word_check_finds_a_planted_word(line, hits):
    """On planted lines: a word alone, in a key, in an identifier, in a test name; and
    words that only contain the letters are not hits."""
    assert len(person_word_hits(line)) == hits, (line, person_word_hits(line))


@pytest.mark.parametrize("text, hits", [
    ("the " + "co" "-\n" "author's table", 1),
    ("a " + "col" "lab-\n" "orator's VDOS folder", 1),
    ("# written by a " + "co" "-\n" "#   " + "authored script", 1),
    ("> the " + "Co" "-  \r\n" "> " + "Authors", 1),
    ('    "the ' + "co" '-\\n",\n' + '    "' + "author" "s' data\\n\",", 1),   # notebook JSON
    ("a " + "col" "lab-orator", 1),
    ("well-\nhere, a self-\nconsistent co-\nefficient, ot-\nhello, an x-\n- list", 0),
])
def test_the_person_word_check_finds_a_word_split_over_a_line(text, hits):
    """A word hyphenated at a line's end (in prose, a comment, a quote, a notebook's
    JSON lines) or split by a hyphen within a line is found; a hyphenated word that is
    not one of PERSON_WORDS is not."""
    found = text_person_word_hits(text)
    assert len(found) == hits, (text, found)


#: Lines each checker missed at some point, built at run time. The first two are the
#: violations of 2026-09 (a config's checkpoint_dir, a script's sys.path.insert); the
#: rest are the holes found after them: a default after an ENTROVAMP variable,
#: a home-style or macOS path, a comment that records a real path, a bare account id.
PLANTED_MACHINE_LINES = [
    f"checkpoint_dir: {_S}/users/org/{_ID}/entrovamp_work/lps_train",
    f'    sys.path.insert(0, "{_H}/users/org/{_ID}/research/src")',
    f'DATA="${{ENTROVAMP_DATA:-{_S}/users/org/{_ID}/entrovamp_data}}"',
    f'Path(os.environ.get("ENTROVAMP_OLD", "{_H}/users/org/{_ID}/research"))',
    f"cp run.log {_H}/me/x",
    f"open('{_U}/me/x')",
    "cd ~" "/x",
    f"# It used to name {_S}/users/org/{_ID}/entrovamp_work on this cluster",
    f"the account {_ID} on the cluster",
    # an id joined to a word by "_" or a letter
    f"out_dir: {_ID}_runs/lps",
    f"see run_{_ID} for the log",
    f"tag = '{_ID}x'",
    f"{_ID}-scratch",
    # the general form: another letter, seven digits
    f"the account {_ID7} on the cluster",
    f"out_dir: {_S}/users/org/{_ID7}/runs",
    f"see run_{_ID7}_lps for the log",
    f"tag = '{_ID7}x'",
]

# Prose about a path, and a checker's own pattern, are not a machine's path.
ALLOWED_PROSE = [
    f'        "Point ENTROVAMP_DATA at {_S}/users/... , then rerun")',
    f'# ("{_S}/..." is the transcription\'s prose for a removed path)',
    f'        assert "{_S}/users/" not in text, path.name',
    f'        for bad in (r"{_S}/\\w", r"{_H}/\\w", r"~/"):',
    "a hash e0123456789abcdef and units J/(K mol)",
    # a digest or a commit hash that starts with a letter and seven digits
    f"sha256 {_ID7}c0ffee12 and commit {_ID7}d4e5f6, version v1.2.3, e = 1.602e-19 C",
]


@pytest.mark.parametrize("line", PLANTED_MACHINE_LINES)
def test_the_checker_catches_the_lines_it_missed(line):
    assert cluster_path_lines(line + "\n"), line


@pytest.mark.parametrize("line", ALLOWED_PROSE)
def test_the_checker_allows_prose_about_a_path(line):
    assert cluster_path_lines(line + "\n") == [], line


def test_the_scan_covers_the_whole_tree():
    """The premise of the scan: it reads md/, docs/, tests/, the READMEs, env/ and the
    launch decks -- what the old glob list left out -- and a notebook's stored outputs."""
    read: set[str] = set()
    _scan(_tracked_files(), lambda line: [], read)
    for expect in ("README.md", "md/README.md", "md/manifest.py", "env/build_lammps.sh",
                   "experiments/es_agi/run/md/es_agi.in",
                   "tests/unit/test_cv_path.py", "docs/md.md",
                   "scripts/fetch_data.py", "figures/paper_figures.ipynb"):
        assert expect in read, f"{expect} is not scanned"


def npz_hits(path: Path, names=()) -> list[str]:
    """What one ``.npz`` must not hold: an array that needs pickle to load (an object
    array, or a pickle in place of the archive), and a string (an element of a ``U`` or
    ``S`` array, or of such a field of a structured array) naming a machine path, an
    account id, a person word or a name of ``names``. The text scans read a compressed
    archive as binary and skip it, so this is the only check of its strings."""
    import numpy as np
    try:
        z = np.load(path, allow_pickle=False)
    except (ValueError, OSError) as exc:
        return [f"does not load without pickle: {exc}"]
    if not isinstance(z, np.lib.npyio.NpzFile):
        return ["not an .npz archive"]
    out = []
    with z:
        for key in z.files:
            try:
                arr = z[key]
            except ValueError as exc:
                out.append(f"{key}: {exc}")
                continue
            fields = ([(f"{key}.{f}", arr[f]) for f in arr.dtype.names] if arr.dtype.names
                      else [(key, arr)])
            for where, a in fields:
                if a.dtype.kind not in "US":
                    continue
                for idx, v in np.ndenumerate(a):
                    s = v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
                    hits = [h for line in s.splitlines() for h in
                            machine_path_hits(line) + name_hits(line, names)]
                    hits += [t for _, t in text_person_word_hits(s)]
                    if hits:
                        out.append(f"{where}{list(idx)}: {hits}")
    return out


def test_no_tracked_npz_needs_pickle_or_names_a_machine_or_a_person():
    """Every tracked .npz loads with ``allow_pickle=False``, and no string in it names a
    machine path, an account id, a person word, or a private name when this machine has
    tests/private_names.txt."""
    files = [f for f in _tracked_files() if f.endswith(".npz") and (REPO / f).is_file()]
    assert files, "no tracked .npz: the premise of this check is gone"
    names = _private_names()
    bad = [f"{rel}: {h}" for rel in files for h in npz_hits(REPO / rel, names)]
    assert not bad, "tracked .npz files that fail the guards:\n" + "\n".join(bad)


def test_the_npz_check_finds_a_planted_string_and_a_pickle(tmp_path):
    """A path, a person word and a private name in string arrays (also bytes, also a
    structured field) are found element by element; an object array, and a pickle saved
    under an .npz name, are refused; numbers and clean strings pass."""
    import pickle

    import numpy as np
    a = tmp_path / "a.npz"
    rec = np.array([(1, "agi_alpha"), (2, f"{_H}/someone/x")],
                   dtype=[("n", "i4"), ("s", "U40")])
    np.savez(a, runs=np.array(["agi_alpha", f"{_S}/users/org/{_ID}/run", "hcp"]),
             who=np.array([("the " + "co" "-author's").encode(), b"ABC"]),
             rec=rec, x=np.arange(3.0), name=np.array([["zebedee", "ok"]]))
    hits = npz_hits(a, ["zebedee"])
    assert [h.split(":")[0] for h in hits] == ["runs[1]", "who[0]", "rec.s[1]", "name[0, 0]"]
    b = tmp_path / "b.npz"
    np.savez(b, obj=np.array([{"k": 1}], dtype=object))
    assert len(npz_hits(b)) == 1 and npz_hits(b)[0].startswith("obj:")
    c = tmp_path / "c.npz"
    c.write_bytes(pickle.dumps({"k": 1}))
    assert npz_hits(c)[0].startswith("does not load without pickle")
    d = tmp_path / "d.npz"
    np.savez(d, x=np.arange(3), s=np.array(["agi_alpha", "J/(K mol)"]))
    assert npz_hits(d, ["zebedee"]) == []


#: The committed result files: pins, figure data, goldens.
COMMITTED_JSON_GLOBS = ("experiments/*/expected/*.json",
                        "figures/*/figdata/*.json",
                        "figures/si/*/figdata/*.json", "tests/golden/*.json")


#: A string that IS an absolute path ("/tmp/...", "/data/...") or a home-relative one.
#: Units such as "J/(K mol)" do not start with a slash.
_ABSOLUTE = re.compile(r"^(/[A-Za-z0-9_.@+-]+/|~/)")


def _machine_path_strings(obj, where="") -> list[str]:
    """Every string in a parsed JSON document (keys too) naming /scratch/ or /home/, or
    that is an absolute or home-relative path: a committed report names its inputs by
    file name only."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += _machine_path_strings(k, f"{where}/<key>")
            bad += _machine_path_strings(v, f"{where}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += _machine_path_strings(v, f"{where}[{i}]")
    elif isinstance(obj, str) and ("/scratch/" in obj or "/home/" in obj
                                   or _ABSOLUTE.match(obj)):
        bad.append(f"{where}: {obj[:90]}")
    return bad


def test_no_machine_paths_in_committed_result_files():
    """A pin, a figure's data or a golden carries no path of this machine: the
    research run_log paths of lps_own_motion.json were the case that slipped through."""
    import json
    files = sorted(f for g in COMMITTED_JSON_GLOBS for f in REPO.glob(g))
    assert files, "no committed result file found: the globs are stale"
    for want in ("experiments/entropy_agi/expected/agi_entropy.json",
                 "figures/si/tab_agi_entropy/figdata/tab_agi_entropy.json",
                 "tests/golden/entropy_runs.json"):
        assert REPO / want in files, f"the scan must see {want}"
    bad = []
    for f in files:
        bad += [f"{f.relative_to(REPO)}{b}"
                for b in _machine_path_strings(json.loads(f.read_text()))]
    assert not bad, "machine paths in committed result files:\n" + "\n".join(bad)


def test_the_result_file_scan_catches_a_planted_path():
    doc = {"models": {"a": {"research": {"run_log": f"{_S}/users/x/run.log"}}},
           "n": [1, {f"{_H}/y": 2}]}
    assert len(_machine_path_strings(doc)) == 2


@pytest.mark.parametrize("value, flagged", [
    (f"{_S}/users/someone/run/encode_ab12.npz", True),
    ("/tmp/pytest-of-x/traj.npz", True),
    ("~" "/runs/traj.npz", True),
    ("encode_ab12.npz", False),
    ("J/(K mol)", False),
])
def test_the_result_file_scan_flags_any_absolute_path(value, flagged):
    """The report keys run_entropy writes (probs_file, trajectory.files) must hold file
    names: an absolute path of any machine is flagged, not only /scratch/ and /home/."""
    doc = {"probs_file": value, "trajectory": {"files": [value]}}
    assert bool(_machine_path_strings(doc)) is flagged


@pytest.mark.parametrize("module", ["entrovamp.cv.wrappers", "entrovamp.cv.entropy_cv",
                                    "entrovamp.cv.floored_kl",
                                    "entrovamp.cv.metatomic_wrapper",
                                    "entrovamp.models.vampnet", "entrovamp.models.encoder",
                                    "entrovamp.models.head"])
def test_scripted_modules_avoid_postponed_annotations(module):
    """PEP 563 breaks torch.jit.script on CLASS-LEVEL attribute annotations.

    `from __future__ import annotations` turns `symbol: str` into the string
    'str', which the TorchScript compiler cannot resolve. Method annotations
    survive it, but these two modules declare scripted classes with attributes,
    so the import must stay out. It looks exactly like a tidy-up someone would
    later "restore", hence this test.

    `entrovamp.cv.metatomic_wrapper` is included by source-text check, not
    import: it needs metatomic (tests/unit/test_cv_metatomic.py owns the dynamic,
    metatomic-requiring checks), but the postponed-annotations trap that hit
    it -- metatomic's OWN signature check, not just TorchScript's -- is a
    plain text property this suite can pin everywhere, same as the other two.

    The three `entrovamp.models` modules are scripted too (the whole model is). None
    of them needs the import, and `models/vampnet.py` carried it until 2026-09-25:
    harmless then, but a class-level `k: Final[int]` in a module with it fails to
    script with "Unknown type annotation: 'Final[int]'", so it is pinned out here.
    """
    path = SRC / (module.split(".", 1)[1].replace(".", "/") + ".py")
    assert not re.search(r"^from __future__ import annotations",
                         path.read_text(), re.MULTILINE)


#: A module-level constant that names a system's classes or states: the partition of a
#: joint head into phases, the phase names, a K or an atomic number for one element.
#: The floored-KL CV's source carried all of them (STATE_PARTITION = (5, 5, 4),
#: PHASE_NAMES, K_AG, Z_AG, ...); here they are arguments, read from system.yaml.
SYSTEM_CONSTANT = re.compile(
    r"^(?:[A-Z0-9_]*PARTITION[A-Z0-9_]*|PHASE_NAMES|REF_STATES[A-Z0-9_]*|"
    r"CLASS_INDEX[A-Z0-9_]*|K_[A-Z][A-Za-z]*|Z_[A-Z][A-Za-z]*|N_[A-Z][A-Za-z_]*)"
    r"(?:\s*,\s*[A-Z][A-Z0-9_]*)*\s*(?::[^=]*)?=(?!=)", re.MULTILINE)
#: Generic tables that merely match the pattern: the periodic table is not a system.
GENERIC_CONSTANTS = ("Z_OF",)


def test_no_state_partition_style_constants_in_the_package():
    bad = [f"{p.relative_to(SRC)}: {m.group(0)}" for p in PY_FILES
           for m in SYSTEM_CONSTANT.finditer(p.read_text())
           if not m.group(0).startswith(GENERIC_CONSTANTS)]
    assert not bad, ("a system's partition / phase names / K / Z belong in its "
                     "system.yaml, not in src/:\n" + "\n".join(bad))


@pytest.mark.parametrize("line", ["STATE_PARTITION = (5, 5, 4)", "PHASE_NAMES = ('a',)",
                                  "K_AG = 14", "Z_AG, Z_I = 47, 53",
                                  "REF_STATES_ALPHA = class_block(P, 0)"])
def test_the_constant_guard_catches_the_sources_constants(line):
    assert SYSTEM_CONSTANT.search(line)


def test_the_head_and_the_constants_agree_on_elements():
    """One element vocabulary, even though the head keeps its own literal.

    The head's table stays a literal because that module is compiled by
    torch.jit.script and its element lookup is reached from `forward`; aliasing
    it to the shared dict broke scripting. The trap this guards against is real
    and was live: the head knew 38 elements and `constants.Z_OF` 11, so a Cu or
    Fe head trained happily and then the encode cache refused to name its
    element.
    """
    from entrovamp.constants import Z_OF
    from entrovamp.models.head import _SYMBOL_TO_Z

    missing = {sym: z for sym, z in _SYMBOL_TO_Z.items() if sym not in Z_OF}
    assert not missing, (
        f"the head routes elements the rest of the package cannot name: {missing}. "
        f"Add them to entrovamp.constants.Z_OF.")
    disagree = {sym: (z, Z_OF[sym]) for sym, z in _SYMBOL_TO_Z.items()
                if Z_OF[sym] != z}
    assert not disagree, f"atomic numbers disagree (head, constants): {disagree}"


def test_importing_the_cv_layer_does_not_drag_in_lightning():
    """The export has to run in the PLUMED environment, which has no lightning.

    `docs/env_es.md` has always claimed this, and it was false: `entrovamp.cv`
    reaches `entrovamp.models` for `PerSiteVAMPNet`, and that package imported
    `lit_module` eagerly. Measured on 2026-09-21 -- `import entrovamp.cv` in
    `envs/plumed_t26` died with `ModuleNotFoundError: No module named
    'lightning'`, so the CV could not be exported where it has to be exported.

    A subprocess, because by the time this test runs some other test has almost
    certainly imported lightning already, and then `sys.modules` proves nothing.
    """
    import subprocess
    import sys

    code = ("import sys; import entrovamp.cv; "
            "print('lightning' in sys.modules or 'pytorch_lightning' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=REPO)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", (
        "importing entrovamp.cv pulled in lightning; the metatomic export can no "
        "longer run in the PLUMED environment. See docs/env_es.md.")


# ---------------------------------------------------------------- entrovamp.es
#: The enhanced-sampling campaigns' thresholds and labels. ``entrovamp.es`` holds the
#: readers both ES experiments share (PLUMED COLVAR, LAMMPS dump frames); the rules
#: that turn their output into a verdict -- onsets, sustain windows, product classes
#: -- are an experiment's, read from its system.yaml. Floats that are a campaign's
#: whatever role they play: the per-atom qbar6 calibration (r_max 3.555, threshold
#: 0.383), the box-mean onset convention (r_max 3.7, threshold 0.28).
ES_CAMPAIGN_FLOATS = (0.383, 3.555, 3.7, 0.28)
#: Floats too generic to ban outright (a wrap subtracts 0.5), banned in the roles a
#: campaign threshold takes: a parameter default, a comparison operand, or a
#: module-level constant. h < 0.5 (the CV onset), 0.2 (bcc lost / "bcc survives"
#: in the census), 0.6 (a pure close-packed product), 20.0 ps (the sustain), 3.5 A
#: (the Ag-sublattice order cut), 4.0 ps (the structural onset's dwell).
ES_CAMPAIGN_ROLE_FLOATS = (0.5, 0.2, 0.6, 20.0, 3.5, 4.0)
#: The census's product labels.
ES_CAMPAIGN_STRINGS = ("sd", "gamma", "alpha", "beta", "mixed")


#: Sites where a census label is spelled for another meaning, by package file:
#: ``{(function, literal)}``. Each is named, explained and tested
#: (test_the_es_exemption_covers_its_one_site_only); nothing else is exempt.
#:   es/cv_replay.py rounding_model "sd": the STANDARD DEVIATION of a CV over the
#:   rounding draws, a key of the dict the function returns.
ES_LITERAL_EXEMPTIONS = {"es/cv_replay.py": frozenset({("rounding_model", "sd")})}


def _es_campaign_literals(source: str, exempt=frozenset()) -> list[str]:
    """Campaign constants written as literals in ``source``. Docstrings are prose.

    ``exempt``: ``(function name, literal)`` pairs not reported when the literal sits
    directly in that function (its innermost enclosing function)."""
    import ast

    tree = ast.parse(source)
    owner = {}
    for fn in ast.walk(tree):            # outer functions first: inner ones overwrite
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(fn):
                if sub is not fn:
                    owner[id(sub)] = fn.name
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    in_role = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            in_role.update(id(d) for d in node.args.defaults + node.args.kw_defaults
                           if d is not None)
        elif isinstance(node, ast.Compare):
            in_role.update(id(x) for x in [node.left, *node.comparators])
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            in_role.update(id(x) for x in ast.walk(node.value))
    # a negated literal (-0.5) is a UnaryOp around the Constant: judge the Constant
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and id(node) in in_role:
            in_role.add(id(node.operand))
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or id(node) in docstrings:
            continue
        v = node.value
        if isinstance(v, str):
            if v in ES_CAMPAIGN_STRINGS and (owner.get(id(node)), v) not in exempt:
                bad.append(f"{node.lineno}: {v!r}")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            # role floats only for a FLOAT literal: 4 == 4.0 in Python, and a field
            # count or a header length is an int, not the 4.0 ps dwell
            if any(v == c for c in ES_CAMPAIGN_FLOATS) or (
                    isinstance(v, float) and id(node) in in_role
                    and any(v == c for c in ES_CAMPAIGN_ROLE_FLOATS)):
                bad.append(f"{node.lineno}: {v!r}")
    return bad


def test_es_package_has_no_campaign_constants():
    """``entrovamp.es`` knows how to read a COLVAR and a dump, never what a campaign
    decided about them: ``classify``, ``first_conversion``, ``onset_cv`` and the
    temperature audit stay in experiments/es_*/analysis/, their numbers in
    system.yaml. A literal here is how that would erode."""
    files = sorted((SRC / "es").rglob("*.py"))
    assert files, "no entrovamp.es modules found: the guard would pass vacuously"
    bad = [f"{p.relative_to(SRC)}:{hit}" for p in files
           for hit in _es_campaign_literals(
               p.read_text(),
               ES_LITERAL_EXEMPTIONS.get(p.relative_to(SRC).as_posix(), frozenset()))]
    assert not bad, ("campaign thresholds / labels belong in an experiment's "
                     "system.yaml, not in src/entrovamp/es/:\n" + "\n".join(bad))


def test_the_es_exemption_covers_its_one_site_only():
    """The one exempt "sd" (a standard deviation in rounding_model) is really there
    and is the only one: without the exemption the file has exactly that hit; the same
    literal in any other function, or another label in rounding_model, still fails."""
    rel = "es/cv_replay.py"
    src = (SRC / rel).read_text()
    exempt = ES_LITERAL_EXEMPTIONS[rel]
    hits = _es_campaign_literals(src)
    assert len(hits) == 1 and hits[0].endswith("'sd'"), hits
    assert _es_campaign_literals(src, exempt) == []
    elsewhere = "def classify(x):\n    return {'sd': x}\n"
    assert _es_campaign_literals(elsewhere, exempt)
    other_label = "def rounding_model(x):\n    return {'sd': x, 'gamma': 1}\n"
    assert _es_campaign_literals(other_label, exempt) == ["2: 'gamma'"]
    nested = "def rounding_model(x):\n    def inner():\n        return 'sd'\n"
    assert _es_campaign_literals(nested, exempt)
    module_level = "SPREAD = 'sd'\n"
    assert _es_campaign_literals(module_level, exempt)
    assert set(ES_LITERAL_EXEMPTIONS) == {rel} and len(exempt) == 1


@pytest.mark.parametrize("source", [
    "def onset_cv(t, h, threshold=0.5):\n    pass\n",
    "def first_conversion(t, bcc, sustain_ps=20.0, bcc_lost=0.2):\n    pass\n",
    "def f(q):\n    return q > 0.28\n",
    "R_MAX = 3.555\n",
    "def f(x):\n    return x * 0.383\n",
    "def f(x):\n    return 'gamma' if x else 'sd'\n",
    "SUSTAIN_PS = 20.0\n",
    "def f(h, lo=-0.5):\n    pass\n",
    "def f(r):\n    return r < 3.7\n",
    "HALF = 0.5\n",
])
def test_the_es_constant_guard_catches_a_planted_literal(source):
    assert _es_campaign_literals(source), source


@pytest.mark.parametrize("source", [
    '"""The census calls a close-packed product sd below 0.5 hcp; h < 0.5 is the onset."""\n',
    "def wrap(frac):\n    return frac - 0.5\n",
    "def f(x):\n    return 20.0 * x\n",
])
def test_the_es_constant_guard_allows_prose_and_arithmetic(source):
    assert _es_campaign_literals(source) == [], source


@pytest.mark.parametrize("source", [
    "def f(parts):\n    if len(parts) < 4:\n        raise ValueError\n",
    "_HEADER_LINES = 20\n",
    "def f(lines, skip=4):\n    pass\n",
])
def test_the_es_constant_guard_allows_an_integer_in_a_role(source):
    """The role floats are floats: 4.0 ps and 20.0 ps are campaign times, but a field
    count of 4 or a 20-line header is not. ``4 == 4.0`` in Python, so the guard must
    compare only float literals against them, or a legitimate int fails the suite."""
    assert _es_campaign_literals(source) == [], source


def test_importing_the_es_readers_does_not_drag_in_torch():
    """es_agi's census measures its arms in fresh interpreters that must never touch
    torch (it makes fork() hang, and the workers do not need it); they import these
    readers, and every launch, census and replay script resolves an md/ run
    (entrovamp.data.md_runs, which must not load torch and lightning through
    entrovamp.data). A subprocess, for the reason the lightning test above gives."""
    import subprocess
    import sys

    code = ("import sys; import entrovamp.es.colvar, entrovamp.es.lammps_frames, "
            "entrovamp.es.cv_replay, entrovamp.data.md_runs; print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=REPO)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", "importing entrovamp.es pulled in torch"
