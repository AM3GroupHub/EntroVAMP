"""entrovamp.cv.replay on a bare clone: synthetic runs written by MetaD itself.

A replay of archived runs held the recorded bias,
walls and hills of a PLUMED or in-model run to print precision (the gridded
``metad.bias`` of a PLUMED run to a measured bound). Here the engine writes a short
run, the replay reads it back through the same code path as an archived one, and:

* a run the engine wrote replays at round-off (its walls compare engine against
  engine: the wall formula itself is pinned analytically by
  tests/unit/test_cv_metad.py::test_committed_walls_and_combine_are_plumeds, upper and lower
  walls with an odd exponent, EPS and OFFSET; on the archive the lower wall is never
  active);
* one planted wrong height is caught;
* only ``metad.bias`` of a gridded deck gets the grid tolerance: a wall error of 1e-6
  eV on a gridded deck fails although ``metad.bias`` passes 3e-5 off;
* a run printed with ``%f`` (6 decimals) loosens only the comparisons that read the
  printed CV and bias (``printed_cv_bias_abs``, ``printed_bias_height_rel``), not the
  bias at every deposit;
* :func:`entrovamp.cv.metad.read_hills` refuses a file it would misread (its first
  real consumer is the replay).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from entrovamp.cv.deck import parse_deck
from entrovamp.cv.metad import MetaD, read_hills
from entrovamp.cv.replay import bias_from_hills, check, read_colvar, replay

HILLS_HEADER = ("#! FIELDS time x sigma_x height biasf\n#! SET multivariate false\n"
                "#! SET kerneltype stretched-gaussian\n")


def test_committed_read_hills_refuses_what_it_would_misread(tmp_path: Path):
    ok = tmp_path / "HILLS"
    ok.write_text(HILLS_HEADER + "0.025 0.1 0.002 0.0330303 100\n"
                  + HILLS_HEADER + "0.05 0.2 0.002 0.0330303 100\n")    # a restart's header
    _, c, _, h, _ = read_hills(ok)
    np.testing.assert_array_equal(c, [0.1, 0.2])
    assert h[0] == pytest.approx(0.0330303 * 99 / 100, rel=1e-15)
    bad = {
        "six columns": HILLS_HEADER + "0.025 0.1 0.002 0.0330303 100 7\n",
        "four columns": HILLS_HEADER + "0.025 0.1 0.002 0.0330303\n",
        # 6 + 4 numbers: a blind reshape to 5 columns reads two plausible hills
        "six then four": HILLS_HEADER + "0.025 0.1 0.002 0.0330303 100 7\n"
                         "0.05 0.2 0.002 0.0330303\n",
        "not well-tempered": HILLS_HEADER + "0.025 0.1 0.002 0.0327 1\n",
        "two CVs": ("#! FIELDS time x y sigma_x sigma_y height biasf\n"
                    "0.025 0.1 0.2 0.002 0.002 0.0330303 100\n"),
        "no header": "0.025 0.1 0.002 0.0330303 100\n",
        "a changed header": HILLS_HEADER + "0.025 0.1 0.002 0.0330303 100\n"
                            + HILLS_HEADER.replace(" x ", " z ").replace("sigma_x", "sigma_z")
                            + "0.05 0.2 0.002 0.0330303 100\n",
    }
    for text in bad.values():
        p = tmp_path / "bad"
        p.write_text(text)
        with pytest.raises(ValueError, match="HILLS|columns|biasf|FIELDS"):
            read_hills(p)


# ------------------------------------------------------------------ synthetic runs
#: The tolerances of the archived replay record.
TOL = {"bias_abs": 1e-10, "grid_bias_abs": 1.5e-4, "wall_abs": 1e-10, "height_rel": 1e-9,
       "center_abs": 1e-15, "grid_height_rel": 4.7e-5}
N_STEPS = 3000


def _engine_run(deck_id: str, tmp_path: Path):
    """The engine writes a 3 ps run of `deck_id` on the driver test's seeded walk; the
    replay's inputs are read back from its files exactly as from an archived run."""
    from test_cv_metad import DT, walk, walk_start, write_deck
    deck_path = write_deck(deck_id, tmp_path / "deck")
    spec = parse_deck(deck_path)
    names, x = walk(spec, walk_start(deck_id, spec), N_STEPS, seed=4)
    run = tmp_path / "run"
    run.mkdir()
    md = MetaD(spec, dt_ps=DT, workdir=str(run))
    for step in range(N_STEPS + 1):
        xs = x[min(step, N_STEPS - 1)]
        md.update(step, md.values({n: torch.tensor(xs[j], dtype=torch.float64)
                                   for j, n in enumerate(names)}))
    md.close()
    hills = np.column_stack(read_hills(run / spec.metad.file))
    return spec, read_colvar(run / spec.print.file), hills, DT


@pytest.mark.parametrize("deck_id", ["gnn_halpha", "gnn_path_hcp"])
def test_committed_a_run_the_engine_wrote_replays_exactly(deck_id, tmp_path):
    spec, colvar, hills, dt = _engine_run(deck_id, tmp_path)
    r = replay(spec, colvar, hills, dt, engine_grid=False)   # the engine sums directly
    assert r["n_hills"] == N_STEPS // spec.metad.pace == 120 and r["n_rows"] == 31
    assert r["hills"]["n_center_rows"] == 30
    assert r["hills"]["first_height_recomputed"] == spec.metad.height == 0.0327
    assert check(r, TOL) == []
    # round-off, not merely inside the tolerance
    assert r["metad_bias"]["max_abs"] < 1e-13
    assert r["metad_bias"]["max_abs_recorded_hills"] < 1e-13
    assert r["metad_bias"]["deposit_max_abs_recorded_hills"] < 1e-13
    assert r["hills"]["height_max_rel"] < 1e-13
    assert r["hills"]["height_from_printed_bias_max_rel"] < 1e-13
    assert max(r["walls"].values(), default=0.0) < 1e-13
    # PLUMED prints the bias BEFORE the deposit of the same step: with that step's hill
    # included the bias differs by about a hill (HEIGHT = 0.0327 eV, tempered)
    assert r["metad_bias"]["max_abs_including_same_step_hill"] > 1e-3
    if spec.walls:                            # the walk hits both walls at printed rows
        assert np.any(colvar["uwall.bias"] > 0) and np.any(colvar["lwall.bias"] > 0)


def test_committed_a_planted_wrong_height_is_caught(tmp_path):
    spec, colvar, hills, dt = _engine_run("gnn_halpha", tmp_path)
    planted = hills.copy()
    planted[57, 3] *= 1 + 1e-8               # one recorded height, 10x the tolerance
    r = replay(spec, colvar, planted, dt)
    assert r["hills"]["height_max_rel"] == pytest.approx(1e-8, rel=1e-3)
    assert any(f.startswith("hills.height_max_rel") for f in check(r, TOL))
    # the heights the replay deposits never read the recorded ones
    clean = replay(spec, colvar, hills, dt)
    assert clean["metad_bias"]["max_abs"] == r["metad_bias"]["max_abs"]


def test_committed_only_the_gridded_metad_bias_gets_the_grid_tolerance(tmp_path):
    """A gridded run's metad.bias may differ by the grid bound; its walls,
    centres and heights from the printed bias may not."""
    spec, colvar, hills, dt = _engine_run("gnn_path_hcp", tmp_path)
    assert spec.metad.grid and spec.walls
    off_bias = {k: v.copy() for k, v in colvar.items()}
    off_bias["metad.bias"][1:] += 3e-5          # a spline-sized error in the bias only
    gridded = replay(spec, off_bias, hills, dt, engine_grid=True)
    assert gridded["metad_bias"]["max_abs"] == pytest.approx(3e-5, rel=1e-6)
    no_grid = replay(spec, off_bias, hills, dt, engine_grid=False)
    assert any(f.startswith("metad_bias.") for f in check(no_grid, TOL))
    # the heights the run tempered with its printed bias move by 3e-5/(k_B T 99) ~ 1e-5:
    # plant the bias only where no hill was deposited, so that check stays clean
    dep = np.isin(np.rint(colvar["time"] / dt), np.rint(hills[:, 0] / dt))
    off_bias = {k: v.copy() for k, v in colvar.items()}
    off_bias["metad.bias"][~dep & (np.arange(len(dep)) > 0)] += 3e-5
    assert check(replay(spec, off_bias, hills, dt, engine_grid=True), TOL) == []

    off_wall = {k: v.copy() for k, v in off_bias.items()}
    off_wall["uwall.bias"][7] += 1e-6           # a wall error 150x below the grid bound
    failures = check(replay(spec, off_wall, hills, dt, engine_grid=True), TOL)
    assert failures and all(f.startswith("walls.uwall_max_abs") for f in failures)

    # the heights the run tempered with its printed bias are not loosened either
    off_h = hills.copy()
    off_h[3::4, 3] *= 1 + 1e-8                  # the hills deposited at printed rows
    failures = check(replay(spec, off_bias, off_h, dt, engine_grid=True), TOL)
    assert any(f.startswith("hills.height_from_printed_bias") for f in failures)


def test_committed_a_coarse_print_loosens_only_the_comparisons_that_read_it(tmp_path):
    """A deck printing ``%f`` (6 decimals) rounds the CV the bias is summed at and the
    bias the printed-bias heights are read from; ``printed_cv_bias_abs`` and
    ``printed_bias_height_rel`` cover exactly those comparisons. The bias at every
    deposit (recorded hills, full precision) keeps ``bias_abs``."""
    import dataclasses
    spec, colvar, hills, dt = _engine_run("gnn_halpha", tmp_path)
    # the same run as a deck with PLUMED's default FMT would have printed it
    spec = dataclasses.replace(spec, print=dataclasses.replace(spec.print, fmt="%f"))
    coarse = {k: (np.round(v, 6) if k != "time" else v) for k, v in colvar.items()}
    r = replay(spec, coarse, hills, dt)
    assert r["hills"]["center_print_mismatch"] == 0
    fails = check(r, TOL)
    assert any(f.startswith("metad_bias.max_abs") for f in fails)
    assert any(f.startswith("hills.height_from_printed_bias") for f in fails)
    # the slope of the bias times the CV's rounding, the printed bias's own rounding
    assert 5e-7 < r["metad_bias"]["max_abs"] < 1e-3
    kbt99 = 8.617334924349956e-05 * spec.metad.temp * (spec.metad.biasfactor - 1.0)
    coarse_tol = {**TOL, "center_abs": 5e-7, "printed_cv_bias_abs": 1e-3,
                  "printed_bias_height_rel": 5e-7 / kbt99 * (1 + 1e-6)}
    assert check(r, coarse_tol) == []
    # the deposit comparison is not loosened: one recorded height 1e-8 off fails it
    planted = hills.copy()
    planted[57, 3] *= 1 + 1e-8
    fails = check(replay(spec, coarse, planted, dt), coarse_tol)
    assert fails and any(f.startswith("metad_bias.deposit_max_abs_recorded_hills") for f in fails)


def test_committed_bias_from_hills_is_the_engines_sum(tmp_path):
    from test_cv_metad import DT, _deck
    spec = _deck(tmp_path)
    rng = np.random.default_rng(5)
    c = 0.15 + rng.normal(0.0, 3 * spec.metad.sigma, 200)
    md = MetaD(spec, dt_ps=DT)
    for step, x in enumerate(np.repeat(c, spec.metad.pace)):
        md.update(step, {"x": float(x)})
    centers, sigma, heights = md.hills
    centers, heights = centers.numpy(), heights.numpy()
    for s in np.linspace(c.min() - 0.03, c.max() + 0.03, 41):
        ours = bias_from_hills(float(s), centers, heights, float(sigma))
        engine = float(md.metad_bias(torch.tensor(s, dtype=torch.float64)))
        assert ours == pytest.approx(engine, rel=1e-14, abs=1e-16)


def test_committed_one_colvar_reader_and_its_refusals(tmp_path):
    """entrovamp.cv.replay re-exports entrovamp.es.colvar's reader (one body,
    the refusals of both): a row before the header, a header and no rows."""
    import entrovamp.es.colvar as es_colvar
    assert read_colvar is es_colvar.read_colvar
    p = tmp_path / "COLVAR"
    p.write_text(" 0.0 1.0\n#! FIELDS time a\n")
    with pytest.raises(ValueError, match="before the '#! FIELDS' header"):
        read_colvar(p)
    p.write_text("#! FIELDS time a\n")
    with pytest.raises(ValueError, match="no rows"):
        read_colvar(p)


def test_committed_a_replay_with_no_hill_is_refused():
    """A HILLS file with no hill is refused, not an IndexError deep in the replay."""
    with pytest.raises(ValueError, match="no hill"):
        replay(None, {"time": np.zeros(1)}, np.zeros((0, 5)), 0.001)


def test_committed_the_cv_keys_are_kind_colon_label_with_unique_labels():
    """entrovamp.es.cv_replay keys are '<kind>:<label>' and two kinds may not
    share a label (their jumps and spreads are keyed by the label alone)."""
    from entrovamp.es.cv_replay import _labels, _load, flip_test, rounding_model
    with pytest.raises(ValueError, match="'<kind>:<label>'"):
        _load({"nolabel": ("export", "x.pt")}, 1)
    two = {"export:a": ("export", "x.pt"), "campaign:a": ("campaign", "y.pt")}
    assert _labels(two, unique=False) == ["a", "a"]        # evaluate keys by the whole key
    with pytest.raises(ValueError, match="share a label"):
        flip_test(None, 0, 0, {}, two, 1)
    with pytest.raises(ValueError, match="share a label"):
        rounding_model(None, 0, two, 2, 0, 1)


def test_committed_read_colvar_reads_by_field_name(tmp_path):
    p = tmp_path / "COLVAR"
    p.write_text("#! FIELDS time a b\n 0.000000 1.5 2.5\n 0.100000 3.5 4.5\n")
    col = read_colvar(p)
    assert list(col) == ["time", "a", "b"]
    np.testing.assert_array_equal(col["b"], [2.5, 4.5])
    p.write_text("#! FIELDS time a b\n 0.000000 1.5\n")
    with pytest.raises(ValueError, match="columns"):
        read_colvar(p)
