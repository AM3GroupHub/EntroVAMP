"""The enhanced-sampling demo run, data/tiny/es_agi_demo_run/: a cut of the archived run
halpha_s2 on which the one-run analysis (experiments/es_agi/run/10_analyze_run.sh) runs.

Bare clone: the tool's record of the demo is the committed expected.json, its verdict is
the full run's committed census row, `--plot` draws the page with the released joint
checkpoint, and the folder is small, names no machine and holds no model file.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "data" / "tiny" / "es_agi_demo_run"
RUN = DEMO / "es380_agi_halpha_s2"
EXPECTED = json.loads((DEMO / "expected.json").read_text())
CENSUS = json.loads((REPO / "experiments/es_agi/expected/agi_es380.json").read_text())
CKPT = (REPO / "data/released/checkpoints/enhanced_sampling/training/"
        "agi_joint_kag14_mh1_380/best-epoch007-loss-6.8509.ckpt")
CAP = 4 * 1024 * 1024


def _analyze(tmp_path: Path, *args) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ENTROVAMP_")}
    env.update(ENTROVAMP_PY=sys.executable, PYTHONPATH=str(REPO / "src"),
               CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(tmp_path / "mpl"))
    return subprocess.run([shutil.which("bash"),
                           str(REPO / "experiments/es_agi/run/10_analyze_run.sh"), str(RUN),
                           *args], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=900)


def test_committed_the_tool_on_the_demo_gives_the_committed_record(tmp_path):
    p = _analyze(tmp_path, "--out", "demo.json")
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads((tmp_path / "demo.json").read_text()) == EXPECTED
    assert "product: gamma" in p.stdout


def test_committed_the_demo_verdict_is_the_full_runs_census():
    """First conversion, bias at conversion, the a-CNA class at conversion, the stacking
    verdict and the product: the committed census of the whole 1 ns run."""
    row, full = EXPECTED["row"], CENSUS["arms"]["halpha_s2"]
    for k in ("conv_ps", "bias_kT", "c_bcc", "c_fcc", "c_hcp", "c_peak", "c_ag", "c_product"):
        assert row[k] == full[k], k
    assert EXPECTED["first_conversion_ps"] == full["conv_ps"] == 90.0
    assert EXPECTED["stacking"] == CENSUS["stacking"]["halpha_s2"]
    assert EXPECTED["product_class"] == CENSUS["products"]["halpha_s2"] == "gamma"
    assert EXPECTED["window_complete"] and EXPECTED["statements"] == []
    # the frames read sit within half the demo's frame spacing of the window times
    win = EXPECTED["stacking_window"]
    assert all(abs(a - b) <= 0.5 for a, b in zip(win["times_ps"], win["frames_read_ps"]))


def test_committed_the_demo_readme_states_the_record():
    text = " ".join((DEMO / "README.md").read_text().split())
    read = ", ".join(f"{t:g}" for t in EXPECTED["stacking_window"]["frames_read_ps"][:-1])
    assert f"read at {read} and {EXPECTED['stacking_window']['frames_read_ps'][-1]:g} ps" in text
    assert f"first conversion at {EXPECTED['first_conversion_ps']:g} ps" in text
    assert f"bias at conversion ${EXPECTED['bias_kT_at_conversion']:g}\\,k_BT$" in text
    s = EXPECTED["stacking"]
    assert f"stacking unit {s['unit']} ({s['ramsdell']}) in 5 of 5 frames" in text
    assert "no number from it is a result" in text
    assert "`es/agi/gnn_halpha_s2`" in text and "every 10th saved frame" in text
    # the command writes its page into a git-ignored folder, not the repository root
    assert "--plot experiments/es_agi/_reproduce/diagnosis_halpha_s2.png" in text


def test_committed_plot_draws_the_page_with_the_released_checkpoint(tmp_path):
    p = _analyze(tmp_path, "--plot", "page.png", "--checkpoint", str(CKPT))
    assert p.returncode == 0, p.stdout + p.stderr
    page = tmp_path / "page.png"
    assert page.is_file() and page.stat().st_size > 100_000


def test_committed_the_demo_is_small_names_no_machine_and_holds_no_model():
    from test_package_invariants import machine_path_hits
    files = sorted(p for p in DEMO.rglob("*") if p.is_file())
    assert {p.relative_to(DEMO).as_posix() for p in files} == {
        "README.md", "expected.json", "es380_agi_halpha_s2/traj.lammpstrj",
        "es380_agi_halpha_s2/COLVAR", "es380_agi_halpha_s2/HILLS",
        "es380_agi_halpha_s2/lmp.log", "es380_agi_halpha_s2/plumed_agi_mh1_halpha_380.dat"}
    assert sum(p.stat().st_size for p in files) <= CAP
    for p in files:
        data = p.read_bytes()
        assert machine_path_hits(data.decode("latin-1")) == [], p
        assert not zipfile.is_zipfile(p) and not data.startswith(b"\x1f\x8b"), p  # no model
    head = (RUN / "traj.lammpstrj").read_text().split("ITEM: ATOMS", 2)[1].splitlines()[0]
    assert head.split() == ["id", "type", "x", "y", "z"]

