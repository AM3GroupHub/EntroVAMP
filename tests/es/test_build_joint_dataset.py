"""scripts/build_joint_dataset.py: dumps in block order -> the JointDataModule layout.

Synthetic two-block dumps of different atom counts (a ragged pair, as in the joint
runs), with velocities drawn so that m <v^2> is equal across elements: a correct type
map passes the equipartition check, and the SAME dumps with the map inverted fail it.

``--md-run`` (blocks named as md/ runs): a synthetic md/ tree gives the same npz as the
``--dump`` route; an unlinked run stops with one line. The archive test rebuilds the
AgI training blocks from the runs linked under md/ and compares them bitwise
with the archived training set (pinned by sha256).
"""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from entrovamp.data import JointDataModule

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "build_joint_dataset.py"
MASS = {1: 107.8682, 2: 126.90447}          # LAMMPS types 1, 2 -> Ag, I (ase values)


def _load():
    spec = importlib.util.spec_from_file_location("build_joint_dataset", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_dump(path, n_frames, n_per_type, seed, velocities=True, step=10):
    """Orthorhombic dump, types alternating 1/2, ids shuffled per frame."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_type
    box = 12.0
    types = np.array([1, 2] * n_per_type)
    base = rng.random((n, 3)) * box
    cols = "id type x y z vx vy vz" if velocities else "id type x y z"
    lines = []
    for f in range(n_frames):
        pos = base + rng.normal(scale=0.05, size=base.shape)
        vel = rng.normal(size=(n, 3)) / np.sqrt([MASS[t] for t in types])[:, None]
        lines += ["ITEM: TIMESTEP", str(step * f), "ITEM: NUMBER OF ATOMS", str(n),
                  "ITEM: BOX BOUNDS pp pp pp", f"0 {box}", f"0 {box}", f"0 {box}",
                  f"ITEM: ATOMS {cols}"]
        for a in rng.permutation(n):
            row = f"{a + 1} {types[a]} {pos[a, 0]:.5f} {pos[a, 1]:.5f} {pos[a, 2]:.5f}"
            if velocities:
                row += f" {vel[a, 0]:.6f} {vel[a, 1]:.6f} {vel[a, 2]:.6f}"
            lines.append(row)
    path.write_text("\n".join(lines) + "\n")
    return path


def test_two_ragged_blocks_round_trip_through_the_datamodule(tmp_path):
    a = _write_dump(tmp_path / "a.dump", n_frames=60, n_per_type=4, seed=0)
    b = _write_dump(tmp_path / "b.dump", n_frames=50, n_per_type=3, seed=1)
    out = tmp_path / "joint.npz"
    assert _load().main(["--dump", f"alpha={a}", "--dump", f"hcp={b}",
                         "--type-map", "1=47,2=53", "--out", str(out)]) == 0

    with np.load(out) as d:
        assert d["phase"].tolist() == [0, 1]
        assert d["block_names"].tolist() == ["alpha", "hcp"]
        assert d["lengths"].tolist() == [60, 50]
        assert d["positions_1"].shape == (50, 6, 3)
        # atoms come back in id order: types alternate 1, 2 -> 47, 53
        assert d["z_0"].tolist() == [47, 53] * 4
    dm = JointDataModule(out, lag=2, batch_size=4, num_workers=0,
                         val_frac=0.1, test_frac=0.1)
    dm.setup()
    assert dm.phase_by_block == [0, 1]
    assert dm.n_atoms_by_block == {0: 8, 1: 6}
    assert torch.equal(dm.get_z(1), torch.tensor([47, 53] * 3))


def test_skip_and_stride_follow_the_dump_interval(tmp_path):
    a = _write_dump(tmp_path / "a.dump", n_frames=40, n_per_type=20, seed=0, step=10)
    out = tmp_path / "joint.npz"
    # dumped every 10 steps of 1 fs = 0.01 ps; 0.05 ps is 5 frames, then stride 2
    _load().main(["--dump", f"liquid={a}", "--type-map", "1=47,2=53", "--skip-ps", "0.05",
                  "--timestep-fs", "1", "--stride", "2", "--out", str(out)])
    with np.load(out) as d:
        assert d["lengths"].tolist() == [len(range(5, 40, 2))]


def test_an_inverted_type_map_fails_equipartition(tmp_path):
    a = _write_dump(tmp_path / "a.dump", n_frames=60, n_per_type=20, seed=0)
    with pytest.raises(ValueError, match="equipartition"):
        _load().main(["--dump", f"alpha={a}", "--type-map", "1=53,2=47",
                      "--out", str(tmp_path / "x.npz")])


def test_a_dump_without_velocities_warns_that_the_map_is_unchecked(tmp_path):
    a = _write_dump(tmp_path / "a.dump", n_frames=20, n_per_type=2, seed=0,
                    velocities=False)
    with pytest.warns(UserWarning, match="NOT verified"):
        _load().main(["--dump", f"alpha={a}", "--type-map", "1=47,2=53",
                      "--out", str(tmp_path / "x.npz")])


# ------------------------------------------------------------------ --md-run
def _frames(text):
    """A dump's text split into its frames (each starts with ITEM: TIMESTEP)."""
    return ["ITEM: TIMESTEP\n" + p for p in text.split("ITEM: TIMESTEP\n")[1:]]


def _synthetic_md_tree(tmp_path):
    """md/syn/results/: run_a in two chunks with the restart frame repeated at the
    seam, run_b in one file; and their one-file twins for the --dump route.

    run_a's first chunk (70 frames) is longer than the 5 + 50 frames the velocity
    check reads: a cap applied to every chunk would cut it short and make the second
    chunk look like a gap."""
    root = tmp_path / "md"
    res = root / "syn" / "results"
    (res / "run_a").mkdir(parents=True)
    (res / "run_b").mkdir(parents=True)
    full_a = _write_dump(tmp_path / "a_full.dump", n_frames=120, n_per_type=4, seed=0)
    full_b = _write_dump(tmp_path / "b_full.dump", n_frames=50, n_per_type=3, seed=1)
    fa = _frames(full_a.read_text())
    (res / "run_a" / "c1.dump").write_text("".join(fa[:70]))
    (res / "run_a" / "c2.dump").write_text("".join(fa[69:]))      # frame 69 twice
    shutil.copy(full_b, res / "run_b" / "traj.dump")
    common = {"format": "lammps-dump-text", "type_map": {1: "Ag", 2: "I"},
              # dumped every 10 steps of 1 fs: 10 fs between saved frames
              "timestep_fs": 10, "temperature_K": 380, "ensemble": "NVT",
              "has_velocities": True, "t_eq_ps": 0.04,
              "potential": {"name": "synthetic", "hash": None, "file": None},
              "produced_by": "test"}
    runs = [dict(name="run_a", files=["run_a/c1.dump", "run_a/c2.dump"], n_atoms=8,
                 n_frames=120, **common),
            dict(name="run_b", files=["run_b/traj.dump"], n_atoms=6, n_frames=50,
                 **common)]
    (res / "manifest.yaml").write_text(yaml.safe_dump({"contract": 1, "runs": runs}))
    return root, full_a, full_b


def _npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def test_committed_an_md_run_flag_reads_the_manifest(tmp_path):
    root, full_a, full_b = _synthetic_md_tree(tmp_path)
    mod = _load()
    via_md = tmp_path / "md.npz"
    assert mod.main(["--md-run", "alpha=syn/run_a", "--md-run", "hcp=syn/run_b",
                     "--md-root", str(root), "--out", str(via_md)]) == 0
    # the same blocks through --dump, with the type map, the skip and the MD step
    # stated by hand. t_eq_ps 0.04 on the 0.01 ps grid keeps the frames STRICTLY
    # after 0.04 ps: frames 0..4 go, 5 frames = 0.05 ps
    via_dump = tmp_path / "dump.npz"
    assert mod.main(["--dump", f"alpha={full_a}", "--dump", f"hcp={full_b}",
                     "--type-map", "1=47,2=53", "--skip-ps", "0.05",
                     "--timestep-fs", "1", "--out", str(via_dump)]) == 0
    got, want = _npz(via_md), _npz(via_dump)
    assert sorted(got) == sorted(want)
    for k in want:
        assert got[k].dtype == want[k].dtype, k
        assert np.array_equal(got[k], want[k]), k
    assert got["lengths"].tolist() == [120 - 5, 50 - 5]      # the seam frame once
    assert got["block_names"].tolist() == ["alpha", "hcp"]
    assert float(got["skip_ps"]) == 0.05
    assert got["z_0"].tolist() == [47, 53] * 4

    # --max-frames: the first N frames of every block after the cut, nothing else;
    # 70 after a cut of 5 runs over run_a's seam, and is more than run_b holds
    capped = tmp_path / "capped.npz"
    assert mod.main(["--md-run", "alpha=syn/run_a", "--md-run", "hcp=syn/run_b",
                     "--md-root", str(root), "--max-frames", "70",
                     "--out", str(capped)]) == 0
    c = _npz(capped)
    assert c["lengths"].tolist() == [70, 45]
    for b in (0, 1):
        assert np.array_equal(c[f"positions_{b}"], want[f"positions_{b}"][:70])
        assert np.array_equal(c[f"boxes_{b}"], want[f"boxes_{b}"][:70])


@pytest.mark.parametrize("extra, says", [
    (["--dump", "x=/nonexistent.dump"], "not allowed with argument"),   # argparse
    (["--type-map", "1=47,2=53"], "drop --type-map"),
    (["--skip-ps", "250", "--timestep-fs", "1"], "drop --skip-ps, --timestep-fs"),
])
def test_committed_an_md_run_takes_its_md_facts_from_the_manifest_only(
        tmp_path, capsys, extra, says):
    root, _, _ = _synthetic_md_tree(tmp_path)
    with pytest.raises(SystemExit) as e:
        _load().main(["--md-run", "alpha=syn/run_a", "--md-root", str(root),
                      "--out", str(tmp_path / "x.npz"), *extra])
    assert says in f"{e.value.code} {capsys.readouterr().err}"
    assert not (tmp_path / "x.npz").exists()


@pytest.mark.parametrize("cap", [1, 60, 63, 64, 65, 66, 69, 70, 71, 114, 115, 200])
def test_committed_a_cap_on_and_around_the_chunk_seam_reads_the_first_frames(tmp_path,
                                                                              cap):
    """--max-frames N on a two-chunk run gives the first N frames after the cut, for
    caps before, on and after the seam (run_a: chunk 1 holds frames 0-69, chunk 2
    69-119, frame 69 in both; the cut drops 5), now through the package's
    parse_lammps_chunks, whose cap is one budget over the files (no workaround)."""
    root, full_a, _ = _synthetic_md_tree(tmp_path)
    mod = _load()
    whole = tmp_path / "whole.npz"
    assert mod.main(["--dump", f"alpha={full_a}", "--type-map", "1=47,2=53",
                     "--skip-ps", "0.05", "--timestep-fs", "1", "--out", str(whole)]) == 0
    want = _npz(whole)
    capped = tmp_path / "capped.npz"
    assert mod.main(["--md-run", "alpha=syn/run_a", "--md-root", str(root),
                     "--max-frames", str(cap), "--out", str(capped)]) == 0
    got = _npz(capped)
    n = min(cap, 115)
    assert got["lengths"].tolist() == [n]
    for k in ("positions_0", "boxes_0"):
        assert np.array_equal(got[k], want[k][:n]), (cap, k)
    assert "parse_chunks_head" not in (REPO / "scripts" / "build_joint_dataset.py").read_text()


def test_committed_runs_cut_at_different_times_are_refused(tmp_path):
    """The npz records one skip_ps for every block: two md/ runs whose t_eq_ps cut them
    at different times are refused before anything is written (parked ledger 275)."""
    root, _, _ = _synthetic_md_tree(tmp_path)
    man = root / "syn" / "results" / "manifest.yaml"
    doc = yaml.safe_load(man.read_text())
    doc["runs"][1]["t_eq_ps"] = 0.08
    man.write_text(yaml.safe_dump(doc))
    with pytest.raises(SystemExit, match=r"the runs are cut at different times .*0\.05 ps.*"
                                         r"0\.09 ps"):
        _load().main(["--md-run", "alpha=syn/run_a", "--md-run", "hcp=syn/run_b",
                      "--md-root", str(root), "--out", str(tmp_path / "x.npz")])
    assert not (tmp_path / "x.npz").exists()


def test_committed_an_unlinked_md_run_stops_with_one_line_and_the_link_hint(tmp_path):
    md = tmp_path / "md"
    (md / "es" / "agi" / "results").mkdir(parents=True)
    shutil.copy(REPO / "md" / "es" / "agi" / "results" / "manifest.yaml",
                md / "es" / "agi" / "results" / "manifest.yaml")     # the manifest, no links
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    p = subprocess.run([sys.executable, str(SCRIPT), "--md-run",
                        "alpha=es/agi/alpha_380K_npt", "--md-root", str(md),
                        "--out", str(tmp_path / "x.npz")],
                       capture_output=True, text=True, env=env, cwd=tmp_path)
    assert p.returncode != 0
    lines = p.stderr.strip().splitlines()
    assert len(lines) == 1, p.stderr
    assert "Traceback" not in p.stderr
    assert "es/agi/alpha_380K_npt" in lines[0]
    assert "python md/link_results.py es/agi" in lines[0]
    assert not (tmp_path / "x.npz").exists()


N_CHECK = 2000                       # frames per AgI block compared (3 GB dumps)


def _build(tmp_path, runs, *extra):
    out = tmp_path / "rebuilt.npz"
    args = []
    for phase, label in runs.items():
        args += ["--md-run", f"{phase}={label}"]
    assert _load().main([*args, "--md-root", str(REPO / "md"), *extra,
                         "--out", str(out)]) == 0
    return _npz(out)
