"""The one exception to "no model weights or checkpoints are committed": the released
enhanced-sampling set under data/released/, file for file data/released/manifest.json.

A committed model file must be one of the manifest's entries, at data/released/<path>,
with the bytes and SHA-256 the manifest records; an eighth one, anywhere, or a changed
byte fails. None of them holds MACE-MH-1 (the ASL-licensed foundation model, never
committed): no member of any of them names `mace`, `e3nn` or `cuequivariance`, and each is
a small fraction of the 26 MB potential export. No member of any of them names a machine
path or an account id.

Bare clone: it reads ``git ls-files`` and the committed files.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
#: the manifest of the released set: the one file under data/released/ that is not an entry
MANIFEST_REL = "data/released/manifest.json"
MANIFEST = json.loads((REPO / MANIFEST_REL).read_text())
#: suffixes of a model file: a checkpoint, a torch file, a foundation model
WEIGHT_SUFFIXES = (".ckpt", ".pt", ".pth", ".model", ".safetensors")
#: a module of the foundation model's stack
MACE_WORDS = re.compile(rb"mace|e3nn|cuequivariance", re.I)
#: a lower bound, in bytes, on a MACE-MH-1 potential's ML-IAP export (the size one head's
#: export measured)
SMALLEST_EXPORT = 26_383_226


def _tracked() -> list[str]:
    return subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.split()


def _released(manifest: dict) -> dict[str, dict]:
    """Each entry by its place in the repository, data/released/<path>."""
    return {f"data/released/{f['path']}": f for spec in manifest["experiments"].values()
            for f in spec.get("files", [])}


def released_problems(tracked: list[str], manifest: dict, read=None) -> list[str]:
    """What breaks the exception: a file under data/released/ or a model file anywhere
    that is not a released entry, a released entry not tracked, or one whose bytes are
    not the recorded ones. [] when the committed set is the manifest's."""
    read = read or (lambda rel: (REPO / rel).read_bytes())
    want = _released(manifest)
    bad = [f"not a released entry: {t}" for t in tracked
           if t not in want and t != MANIFEST_REL
           and (t.startswith("data/released/") or t.lower().endswith(WEIGHT_SUFFIXES))]
    for rel, f in want.items():
        if rel not in tracked:
            bad.append(f"not committed: {rel}")
            continue
        data = read(rel)
        if len(data) != f["bytes"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
            bad.append(f"bytes differ from the manifest: {rel}")
    return bad


def test_committed_the_released_set_is_the_manifests_and_nothing_else():
    assert len(_released(MANIFEST)) == 7
    assert released_problems(_tracked(), MANIFEST) == []


def test_committed_the_manifest_lists_the_released_files_only():
    """Each entry: path, bytes, sha256, one line of what it is (and, for an md/ companion,
    the md/ file it stands for); nothing else."""
    assert set(MANIFEST) == {"about", "experiments"}
    for spec in MANIFEST["experiments"].values():
        assert set(spec) == {"files"}
        for f in spec["files"]:
            assert {"path", "bytes", "sha256", "what"} <= set(f) <= {
                "path", "bytes", "sha256", "what", "md"}, f
            assert "\n" not in f["what"] and len(f["what"]) <= 100, f["what"]


#: fixed caps, not read from the manifest: a released file, and the set
RELEASED_FILE_CAP = 2_000_000
RELEASED_SET_CAP = 8_000_000
#: every other tracked file: under this, or named here with its own cap (bytes). The
#: largest file outside the list is figures/paper_figures.ipynb, under this cap (the
#: test below reads every size); md/ and figures/*/figdata/ keep their own, stricter rules.
TREE_FILE_CAP = 1_500_000
ALLOWED_LARGE = {
    "figures/si/alanine/figdata/states_k4.npz": 7_000_000,
    "data/tiny/hcp-AgI-400K-slice.dump": 5_000_000,
    "data/tiny/es_agi_demo_run/es380_agi_halpha_s2/traj.lammpstrj": 2_500_000,
    "data/tiny/agi_hcp_400K/traj.npz": 2_000_000,
}


def size_problems(sizes: dict[str, int], released: set[str]) -> list[str]:
    """Files over their cap: a released file over RELEASED_FILE_CAP, the set over
    RELEASED_SET_CAP, any other tracked file over its ALLOWED_LARGE cap or TREE_FILE_CAP."""
    bad = []
    for rel, n in sizes.items():
        cap = RELEASED_FILE_CAP if rel in released else ALLOWED_LARGE.get(rel, TREE_FILE_CAP)
        if n > cap:
            bad.append(f"{rel}: {n} bytes > {cap}")
    if sum(sizes.get(r, 0) for r in released) > RELEASED_SET_CAP:
        bad.append(f"the released set: over {RELEASED_SET_CAP} bytes")
    return bad


def _sizes() -> dict[str, int]:
    return {t: (REPO / t).stat().st_size for t in _tracked() if (REPO / t).is_file()
            and not (REPO / t).is_symlink()}


def test_committed_no_tracked_file_is_over_its_cap():
    assert size_problems(_sizes(), set(_released(MANIFEST))) == []
    assert all(t in _tracked() for t in ALLOWED_LARGE), "an allow-list entry is gone"


def test_committed_a_large_file_anywhere_is_caught():
    """MUTATION: a 50 MB npz under experiments/, a released file of 3 MB,
    a set grown past its cap."""
    sizes, released = _sizes(), set(_released(MANIFEST))
    assert size_problems({**sizes, "experiments/es_agi/weights.npz": 50_000_000}, released)
    one = next(iter(released))
    assert size_problems({**sizes, one: 3_000_000}, released)
    assert size_problems({**sizes, **{r: 1_900_000 for r in released}}, released)


def test_committed_a_twelfth_model_file_or_a_changed_byte_is_caught():
    """MUTATION: each edit makes the guard report."""
    tracked = _tracked()
    rel = next(iter(_released(MANIFEST)))
    real = (REPO / rel).read_bytes()
    flipped = bytes([real[0] ^ 1]) + real[1:]
    cases = [
        (tracked + ["data/released/checkpoints/x/best.ckpt"], None),   # a twelfth, there
        (tracked + ["experiments/es_agi/model.pt"], None),             # one elsewhere
        (tracked + ["env/mace-mh-1.model"], None),                     # the foundation model
        ([t for t in tracked if t != rel], None),                      # one lost
        (tracked, lambda r: flipped if r == rel else (REPO / r).read_bytes()),
    ]
    for t, read in cases:
        assert released_problems(t, MANIFEST, read), (len(t), read is None)


def _members(path: Path) -> dict[str, bytes]:
    if not zipfile.is_zipfile(path):
        return {path.name: path.read_bytes()}
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


@pytest.mark.parametrize("rel", sorted(_released(MANIFEST)))
def test_committed_no_released_file_holds_the_foundation_model(rel):
    """Size: under a tenth of the smallest MACE-MH-1 export. Content: no member name and
    no member's bytes (decompressed) name the foundation model's modules."""
    path = REPO / rel
    assert path.stat().st_size < SMALLEST_EXPORT / 10, rel
    raw = path.read_bytes()
    assert not MACE_WORDS.search(raw), rel
    for name, data in _members(path).items():
        assert not MACE_WORDS.search(name.encode()) and not MACE_WORDS.search(data), \
            (rel, name)


def test_committed_the_foundation_model_check_sees_a_planted_module(tmp_path):
    f = tmp_path / "x.pt"
    with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("x/code/__torch__/m.py", "class ScaleShiftMACE(Module):\n")
    assert any(MACE_WORDS.search(d) for d in _members(f).values())
    assert not MACE_WORDS.search(f.read_bytes())          # compressed: only a member read sees it


#: a tensor's raw bytes in a torch archive (<archive>/data/<n>): numbers, in which a tilde,
#: a slash and a character occur by chance, so only an absolute root is searched there
TENSOR_MEMBER = re.compile(r"/data/\d+$")
ROOTS = re.compile(r"/(?:scratch|home|Users)/[\w.@+-]")


def member_path_hits(name: str, data: bytes) -> list[str]:
    """The machine paths and account ids in one member's bytes (the repository guard's
    patterns, tests/test_package_invariants.py); in a tensor member, an absolute root."""
    from test_package_invariants import machine_path_hits
    text = data.decode("latin-1")
    if TENSOR_MEMBER.search(name):
        return ROOTS.findall(text)
    return machine_path_hits(text)


@pytest.mark.parametrize("rel", sorted(_released(MANIFEST)))
def test_committed_no_released_file_names_a_machine_path(rel):
    """Every member of every released file, decompressed, read whole."""
    for name, data in _members(REPO / rel).items():
        assert member_path_hits(name, data) == [], (rel, name)


@pytest.mark.parametrize("name, data", [
    ("m/data.pkl", b"\x80npz_path\x94/scr" b"atch/users/x/run/x.npz"),
    ("m/data.pkl", b"run_" b"e0" b"123456_dir"),
    ("m/data/7", b"\x00\x01/ho" b"me/x\x02"),
    ("m/data.pkl", b"\x10~" b"/abc\x00"),
])
def test_committed_the_member_scan_finds_a_planted_path(name, data):
    assert member_path_hits(name, data)


def test_committed_a_chance_tilde_in_a_tensor_is_not_a_hit():
    assert member_path_hits("m/data/7", b"\x10~/\xf5P\x00") == []
