"""The skip registry cannot rot: every entry of ``tests/conftest.py::ALLOWED_SKIPS``
names a test file that exists and, when it names a test, at least one test function
whose name starts with it.

An entry that matches no test checks nothing, and a reason that outlives its test
reads as a claim about the suite that is no longer true (the enhanced-sampling stage
left six such entries behind when its tests were renamed ``test_archive_*``). Bare
clone: the check reads the test files' text, it collects nothing.
"""
from __future__ import annotations

import re
from pathlib import Path

from conftest import ALLOWED_SKIPS

REPO = Path(__file__).resolve().parents[2]


def _test_names(path: Path) -> set[str]:
    """Every ``def test_*`` of a file, module level or in a class."""
    return set(re.findall(r"^\s*(?:async\s+)?def\s+(test\w*)\s*\(", path.read_text(),
                          flags=re.M))


def test_every_registered_skip_matches_a_test():
    dead = []
    for key in ALLOWED_SKIPS:
        rel, _, name = key.partition("::")
        path = REPO / rel
        if not path.is_file():
            dead.append(f"{key}: no file {rel}")
            continue
        names = _test_names(path)
        if not names:
            dead.append(f"{key}: {rel} holds no test")
        elif name and not any(n.startswith(name) for n in names):
            dead.append(f"{key}: no test of {rel} starts with {name}")
    assert dead == [], "registry entries that match no test:\n" + "\n".join(dead)


def test_the_guard_sees_a_dead_entry(tmp_path):
    """The matcher itself: a prefix that matches, one that does not."""
    f = tmp_path / "test_x.py"
    f.write_text("def test_needs_data_a():\n    pass\n\nclass T:\n    def test_b(self):\n"
                 "        pass\n")
    names = _test_names(f)
    assert names == {"test_needs_data_a", "test_b"}
    assert any(n.startswith("test_needs_") for n in names)
    assert not any(n.startswith("test_the_census_regenerates") for n in names)


def test_every_registered_reason_is_a_sentence():
    """A reason, not an empty string: `pytest -rs` and the session's error print it."""
    assert all(isinstance(v, str) and len(v.split()) >= 5 for v in ALLOWED_SKIPS.values())


def test_no_key_is_a_prefix_of_another():
    """A key that is a prefix of another voids it: a whole-file key beside the file's
    ``test_archive_`` prefix accepts a skip of its ``test_committed_*`` test.
    Registry matching is by prefix, so a shorter key is all that counts."""
    keys = sorted(ALLOWED_SKIPS)
    shadowed = [f"{a!r} covers {b!r}" for a in keys for b in keys
                if a != b and b.startswith(a)]
    assert shadowed == [], "registry keys that void another:\n" + "\n".join(shadowed)


def _run_session(tmp_path, test_source: str):
    """A pytest session in ``tmp_path`` under this repository's conftest: (exit, output)."""
    import shutil
    import subprocess
    import sys

    (tmp_path / "tests").mkdir()
    shutil.copy(REPO / "tests" / "conftest.py", tmp_path / "tests" / "conftest.py")
    (tmp_path / "tests" / "test_planted.py").write_text(test_source)
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/test_planted.py"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def test_a_module_level_skip_is_held_to_the_registry(tmp_path):
    """``pytest.importorskip`` at module level skips the whole file at collection, where
    the per-test hook sees nothing; the collection hook must report it."""
    code, out = _run_session(tmp_path, "import pytest\n"
                             "pytest.importorskip('entrovamp_no_such_module')\n\n"
                             "def test_a():\n    pass\n")
    assert code == 1, out
    assert "skipped without being registered" in out and "tests/test_planted.py" in out


def test_an_xfail_is_held_to_the_registry_with_its_reason(tmp_path):
    code, out = _run_session(tmp_path, "import pytest\n\n"
                             "@pytest.mark.xfail(reason='planted xfail')\n"
                             "def test_a():\n    assert False\n")
    assert code == 1, out
    assert "skipped without being registered" in out and "xfail: planted xfail" in out
