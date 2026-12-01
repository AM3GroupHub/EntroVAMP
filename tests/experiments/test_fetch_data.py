"""scripts/fetch_data.py: the checksum path, tested without a network.

A truncated download is indistinguishable from a good one until the numbers come
out wrong, so verification is the whole point of this script and it gets tested
against a corrupted file rather than trusted.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "fetch_data", REPO / "scripts" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fetch_data = _load()


def test_the_committed_manifest_parses_and_names_every_experiment():
    manifest = json.loads((REPO / "data" / "released" / "manifest.json").read_text())
    names = set(manifest["experiments"])
    assert names == {"entropy_agi", "entropy_lps", "es_agi"}


def test_verify_accepts_a_good_file(tmp_path):
    payload = b"positions and cells\n"
    (tmp_path / "a.npz").write_bytes(payload)
    entry = {"path": "a.npz", "sha256": fetch_data.sha256(tmp_path / "a.npz"),
             "bytes": len(payload)}
    ok, why = fetch_data.verify(entry, tmp_path)
    assert ok, why


def test_verify_rejects_a_corrupted_byte(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"good payload")
    entry = {"path": "a.npz", "sha256": fetch_data.sha256(tmp_path / "a.npz"),
             "bytes": 12}
    (tmp_path / "a.npz").write_bytes(b"go0d payload")      # same length
    ok, why = fetch_data.verify(entry, tmp_path)
    assert not ok and "sha256" in why


def test_verify_rejects_a_truncated_file(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"0123456789")
    entry = {"path": "a.npz", "sha256": fetch_data.sha256(tmp_path / "a.npz"),
             "bytes": 10}
    (tmp_path / "a.npz").write_bytes(b"01234")
    ok, why = fetch_data.verify(entry, tmp_path)
    assert not ok and "size" in why


def test_verify_refuses_an_entry_with_no_checksum(tmp_path):
    """A manifest row without a checksum must not silently count as verified."""
    (tmp_path / "a.npz").write_bytes(b"x")
    for missing in (None, "", "TODO"):
        ok, why = fetch_data.verify({"path": "a.npz", "sha256": missing}, tmp_path)
        assert not ok and "checksum" in why


def test_a_mirror_copy_is_verified_like_a_download(tmp_path):
    """The offline path a compute node uses must not skip verification."""
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "a.npz").write_bytes(b"payload")
    dest = tmp_path / "dest"
    entry = {"path": "a.npz", "sha256": fetch_data.sha256(mirror / "a.npz"),
             "bytes": 7}
    fetch_data.fetch(entry, dest, mirror)
    ok, why = fetch_data.verify(entry, dest)
    assert ok, why


def test_a_missing_mirror_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="not in mirror"):
        fetch_data.fetch({"path": "nope.npz"}, tmp_path / "dest", tmp_path)
    assert not (tmp_path / "dest").exists()           # refused before any mkdir


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_an_entry_not_in_the_repository_without_a_mirror_creates_no_directory(tmp_path):
    """fetch() refuses before it creates the target's folder."""
    dest = tmp_path / "dest"
    dest.mkdir()
    entry = {"path": "enhanced_sampling/x/run/COLVAR", "sha256": "0" * 64, "bytes": 1}
    with pytest.raises(SystemExit, match="not in the repository: .*COLVAR"):
        fetch_data.fetch(entry, dest, None)
    assert _tree(dest) == []


def _pending_manifest(tmp_path, monkeypatch):
    """A toy manifest in tmp_path whose files are not in the repository, one of its two
    files already in dest."""
    mirror = tmp_path / "mirror"
    for d, n in (("b", "present"), ("c", "missing")):
        (mirror / "a" / d).mkdir(parents=True)
        (mirror / "a" / d / f"{n}.txt").write_bytes(f"{n}\n".encode())
    files = [{"path": f"a/{d}/{n}.txt", "bytes": len(n) + 1,
              "sha256": hashlib.sha256(f"{n}\n".encode()).hexdigest()}
             for d, n in (("b", "present"), ("c", "missing"))]
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"experiments": {"toy": {"doi": None, "files": files}}}))
    monkeypatch.setattr(fetch_data, "MANIFEST", man)
    dest = tmp_path / "dest"
    (dest / "a" / "b").mkdir(parents=True)
    (dest / "a" / "b" / "present.txt").write_bytes(b"present\n")
    return mirror, dest


def test_an_entry_with_no_source_is_refused_before_hashing_or_creating_anything(
        tmp_path, monkeypatch):
    mirror, dest = _pending_manifest(tmp_path, monkeypatch)
    before = _tree(dest)
    hashed = []
    monkeypatch.setattr(fetch_data, "sha256", lambda p: hashed.append(p) or "x")
    with pytest.raises(SystemExit, match=r"2 of 2 entries are not in the repository .*"
                                         r"nothing was copied"):
        fetch_data.main(["toy", "--dest", str(dest)])
    assert hashed == []                        # nothing was hashed
    assert _tree(dest) == before               # no new directory (a/c) under dest


def test_with_a_mirror_the_fetch_is_unchanged(tmp_path, monkeypatch):
    mirror, dest = _pending_manifest(tmp_path, monkeypatch)
    assert fetch_data.main(["toy", "--dest", str(dest), "--mirror", str(mirror)]) == 0
    assert (dest / "a" / "c" / "missing.txt").read_bytes() == b"missing\n"
    assert fetch_data.main(["toy", "--dest", str(dest), "--verify-only"]) == 0


def test_a_mirror_lacking_a_file_is_refused_before_anything_is_copied(
        tmp_path, monkeypatch):
    """With --mirror every source is checked first; a mirror without
    one of the files leaves the destination exactly as it was (no partial copy)."""
    mirror, dest = _pending_manifest(tmp_path, monkeypatch)
    (dest / "a" / "b" / "present.txt").write_bytes(b"stale!!\n")      # needs a copy
    (mirror / "a" / "c" / "missing.txt").unlink()                     # the mirror lacks it
    before = {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match=r"1 of 2 entries are not in the mirror .*"
                                         r"a/c/missing\.txt.*nothing was copied"):
        fetch_data.main(["toy", "--dest", str(dest), "--mirror", str(mirror)])
    assert {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()} == before
    assert _tree(dest) == ["a", "a/b", "a/b/present.txt"]


def _linked_dest(tmp_path, monkeypatch):
    """A destination whose folder `a/b` is a link to an outside 'research' folder,
    as in a data root made of links."""
    mirror, dest = _pending_manifest(tmp_path, monkeypatch)
    research = tmp_path / "research"
    research.mkdir()
    (research / "present.txt").write_bytes(b"research bytes\n")
    (dest / "a" / "b" / "present.txt").unlink()
    (dest / "a" / "b").rmdir()
    (dest / "a" / "b").symlink_to(research, target_is_directory=True)
    return mirror, dest, research


def test_a_file_under_a_linked_folder_is_never_overwritten(tmp_path, monkeypatch):
    """A recorded file that fails verify, under a folder of dest that is
    a link out of dest, is refused -- the research file keeps its bytes."""
    mirror, dest, research = _linked_dest(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match=r"refused: a/b/present\.txt: its folder "
                                         r"resolves outside"):
        fetch_data.main(["toy", "--dest", str(dest), "--mirror", str(mirror)])
    assert (research / "present.txt").read_bytes() == b"research bytes\n"
    assert sorted(p.name for p in research.iterdir()) == ["present.txt"]


def test_a_missing_file_under_a_linked_folder_is_refused_before_any_copy(
        tmp_path, monkeypatch):
    """A file that would be CREATED through the link is refused by the
    up-front pass, before the first copy (the other entry is not written either)."""
    mirror, dest, research = _linked_dest(tmp_path, monkeypatch)
    (research / "present.txt").unlink()                # now both entries are missing
    with pytest.raises(SystemExit, match=r"1 of 2 entries would be written outside "
                                         r"the destination .*nothing was copied"):
        fetch_data.main(["toy", "--dest", str(dest), "--mirror", str(mirror)])
    assert list(research.iterdir()) == []
    assert _tree(dest) == ["a", "a/b"]


def test_a_linked_file_or_a_climbing_path_is_refused(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"keep\n")
    (dest / "f.txt").symlink_to(outside)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "f.txt").write_bytes(b"new\n")
    with pytest.raises(SystemExit, match="is a link"):
        fetch_data.fetch({"path": "f.txt"}, dest, mirror)
    assert outside.read_bytes() == b"keep\n"
    assert "climbs out" in fetch_data.write_hazard({"path": "../outside.txt"}, dest)
    assert fetch_data.write_hazard({"path": "x/y.txt"}, dest) is None
    # a dangling directory link on the way: refused up front, not a mkdir traceback
    (dest / "gone").symlink_to(tmp_path / "no_such_folder")
    assert "dangling link" in fetch_data.write_hazard({"path": "gone/sub/y.txt"}, dest)
    with pytest.raises(SystemExit, match="nothing was copied"):
        fetch_data.check_targets([{"path": "gone/sub/y.txt"}], dest)


def test_a_destination_that_is_itself_a_link_is_allowed(tmp_path, monkeypatch):
    """The destination's own link is resolved first: a dest given as a link to a
    plain folder is that folder, not a hazard."""
    mirror, dest = _pending_manifest(tmp_path, monkeypatch)
    alias = tmp_path / "alias"
    alias.symlink_to(dest, target_is_directory=True)
    assert fetch_data.main(["toy", "--dest", str(alias), "--mirror", str(mirror)]) == 0
    assert (dest / "a" / "c" / "missing.txt").read_bytes() == b"missing\n"


def test_list_says_where_each_set_is_rather_than_none(capsys):
    assert fetch_data.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "None" not in out
    lines = {ln.split()[0]: ln for ln in out.splitlines()}
    for exp in ("es_agi",):
        assert "in the repository at data/released/" in lines[exp]
    for exp in ("entropy_agi", "entropy_lps"):
        assert "no model released" in lines[exp]


@pytest.mark.parametrize("exp, n", [("es_agi", 7)])
def test_the_repository_copies_are_verified_in_place_and_nothing_is_written(exp, n, capsys):
    before = _tree(REPO / "data" / "released")
    assert fetch_data.main([exp, "--quiet"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out == [f"{exp}: {n} released files in the repository, each of the size and "
                   f"sha256 data/released/manifest.json records"]
    assert _tree(REPO / "data" / "released") == before


def _in_repository_manifest(tmp_path, monkeypatch):
    """A toy manifest whose one file is in a toy repository (under data/released/)."""
    repo = tmp_path / "repo"
    (repo / "data" / "released" / "a").mkdir(parents=True)
    (repo / "data" / "released" / "a" / "f.txt").write_bytes(b"released\n")
    files = [{"path": "a/f.txt", "bytes": 9,
              "sha256": hashlib.sha256(b"released\n").hexdigest()}]
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"experiments": {"toy": {"files": files}}}))
    monkeypatch.setattr(fetch_data, "MANIFEST", man)
    monkeypatch.setattr(fetch_data, "REPO", repo)
    return repo / "data" / "released" / "a" / "f.txt"


def test_a_changed_byte_in_the_repository_copy_fails(tmp_path, monkeypatch, capsys):
    f = _in_repository_manifest(tmp_path, monkeypatch)
    assert fetch_data.main(["toy"]) == 0
    f.write_bytes(b"releaseD\n")                                   # same length
    assert fetch_data.main(["toy"]) == 1
    assert "FAIL     data/released/a/f.txt: sha256" in capsys.readouterr().out


def test_the_repository_copy_is_copied_into_a_data_root_and_verified(tmp_path, monkeypatch):
    _in_repository_manifest(tmp_path, monkeypatch)
    dest = tmp_path / "root"
    assert fetch_data.main(["toy", "--dest", str(dest)]) == 0
    assert (dest / "a" / "f.txt").read_bytes() == b"released\n"
    assert fetch_data.main(["toy", "--dest", str(dest), "--verify-only"]) == 0
    assert _tree(dest) == ["a", "a/f.txt"]                          # no .part left


def test_the_script_has_no_network_path():
    src = (REPO / "scripts" / "fetch_data.py").read_text()
    assert "urllib" not in src and "urlopen" not in src and "requests" not in src
