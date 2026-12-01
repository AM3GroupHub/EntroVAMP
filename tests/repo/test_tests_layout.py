"""The layout of ``tests/`` (docs/testing.md): eight test files at the top, the ones a
user runs to know a clone works and the paper's records hold, and every other test file
in the one folder named for what it tests. A test file dropped at the top or outside the
folders fails here with where it belongs; a new folder, a folder missing from the import
path, a file other than a test in a folder and a basename used twice fail with what to
do. Bare clone: it lists files, it collects nothing.
"""
from __future__ import annotations

import configparser
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]

#: the top of tests/, each with what it checks
TOP = {
    "test_smoke.py": "the package imports",
    "test_experiment_quickstart.py": "the quickstart, run on the bundled slice",
    "test_tiny_data.py": "the bundled data of data/tiny/",
    "test_reproduce.py": "every experiment's run/reproduce.sh",
    "test_figures.py": "the figures' contract, the notebook and each figure's numbers",
    "test_released_set.py": "the released enhanced-sampling files at their SHA-256",
    "test_licence.py": "the licences",
    "test_package_invariants.py": "the repository's invariants (no machine path, no name)",
}
#: the helpers and data beside them, which every test finds at the top
HELPERS = {"conftest.py", "_es.py", "_training_probe.py"}
DATA = {"fixtures", "golden"}
#: every other test file is in one of these, by what it tests
FOLDERS = {
    "unit": "the package's modules, src/entrovamp/",
    "experiments": "the entropy experiments of experiments/, their run/ steps and the "
                   "scripts those steps call",
    "es": "the enhanced-sampling chain: experiments/es_agi, its "
          "analysis, launch, models and release, and the environment recipe that builds "
          "its engine",
    "figures": "one figure or table of figures/, or the reduction that writes its figdata",
    "md": "the MD folders of md/",
    "repo": "the documents held to the tree and the records, the skip registry, this layout",
}
GUIDE = "; ".join(f"tests/{k}/ holds {v}" for k, v in FOLDERS.items())


def misplaced(tests: Path) -> list[str]:
    """Every test file of ``tests`` outside the layout, each with where it belongs."""
    problems = []
    for p in sorted(tests.glob("test_*.py")):
        if p.name not in TOP:
            problems.append(f"tests/{p.name} is not one of the {len(TOP)} files of the top of "
                            f"tests/; move it to the folder named for what it tests ({GUIDE})")
    for p in sorted(tests.rglob("test_*.py")):
        rel = p.relative_to(tests)
        if len(rel.parts) == 2 and rel.parts[0] not in FOLDERS:
            problems.append(f"tests/{rel} is in no folder of the layout ({GUIDE})")
        elif len(rel.parts) > 2:
            problems.append(f"tests/{rel} is nested: a test file is at the top of tests/ "
                            f"or directly in one folder ({GUIDE})")
    for folder in sorted(FOLDERS):
        for p in sorted((tests / folder).rglob("*")):
            rel = p.relative_to(tests)
            if p.is_dir() or any(part.startswith(("__pycache__", ".")) for part in rel.parts):
                continue
            if not (p.name.startswith("test_") and p.suffix == ".py"):
                problems.append(f"tests/{rel} is not a test file: a folder of tests/ holds only "
                                f"test_*.py files; helpers live at the top of tests/ (beside "
                                f"{', '.join(sorted(HELPERS))}), where a module cannot shadow a "
                                f"folder of the repository such as figures/common")
    return problems


def test_the_top_and_the_folders_hold_every_test_file_in_its_place():
    problems = misplaced(TESTS)
    assert not problems, "\n".join(problems)
    assert all((TESTS / name).is_file() for name in TOP)


def test_the_folders_are_the_listed_ones():
    dirs = {d.name for d in TESTS.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))}
    assert dirs == set(FOLDERS) | DATA, (
        f"tests/ holds the folders {sorted(FOLDERS)} and the data {sorted(DATA)}; a new "
        f"folder is a new entry of FOLDERS here, of pythonpath in pytest.ini and of "
        f"docs/testing.md")
    assert all(any((TESTS / f).glob("test_*.py")) for f in FOLDERS)
    assert all((TESTS / h).is_file() for h in HELPERS)


def test_every_folder_is_on_the_import_path():
    """pytest.ini puts tests/ and each folder on the import path, so that the helpers and
    the test modules other tests import from are found from any folder."""
    ini = configparser.ConfigParser()
    ini.read(TESTS.parent / "pytest.ini")
    want = {"tests"} | {f"tests/{f}" for f in FOLDERS}
    got = set(ini["pytest"]["pythonpath"].split())
    assert got == want, (f"pytest.ini's pythonpath is tests plus every folder of FOLDERS; "
                         f"add {sorted(want - got)}, remove {sorted(got - want)}")


def test_every_test_file_basename_is_used_once():
    """The test modules are imported by basename (no __init__.py): two files of one name
    in two folders cannot both be collected. (In a whole-suite run pytest stops at
    collection first, with its own "import file mismatch" hint; this test says it when a
    folder is run alone.)"""
    names = [p.name for p in TESTS.rglob("test_*.py")]
    dups = sorted({n for n in names if names.count(n) > 1})
    assert not dups, (f"{dups}: a basename is used once across tests/ (the test modules are "
                      f"imported by basename, no __init__.py); rename one")


def test_the_guard_names_where_a_planted_file_belongs(tmp_path):
    for name in TOP:
        (tmp_path / name).write_text("")
    (tmp_path / "unit").mkdir()
    (tmp_path / "unit" / "test_fine.py").write_text("")
    assert misplaced(tmp_path) == []
    (tmp_path / "test_new.py").write_text("")
    (tmp_path / "stray").mkdir()
    (tmp_path / "stray" / "test_elsewhere.py").write_text("")
    (tmp_path / "unit" / "deep").mkdir()
    (tmp_path / "unit" / "deep" / "test_deep.py").write_text("")
    (tmp_path / "unit" / "common.py").write_text("")
    got = misplaced(tmp_path)
    assert len(got) == 4
    assert got[0].startswith("tests/test_new.py is not one of the 8 files")
    assert "tests/unit/ holds the package's modules" in got[0]
    assert any(g.startswith("tests/stray/test_elsewhere.py is in no folder") for g in got)
    assert any(g.startswith("tests/unit/deep/test_deep.py is nested") for g in got)
    assert any(g.startswith("tests/unit/common.py is not a test file") and
               "helpers live at the top of tests/" in g for g in got)
