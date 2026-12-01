"""The eigenvalue half of the diagnose gate: over-split is judged over MANY lags.

A single lag is not enough. An over-split state that the chain flips across with a
short period has a POSITIVE smallest eigenvalue at some lags and a negative one at
others, so a check at the training lag alone can pass a model the scan rejects (a
Li3PS4 run did exactly that: lambda_3 = +0.76 at the training lag, -0.127 over the
32-lag grid, -0.70 on a dense one). What these tests pin:

* ``lag_grid``: without ``dense_upto`` it IS ``log_lags``; with it, every integer lag
  from ``lag_min`` to ``dense_upto`` is added, sorted and unique;
* a series whose lambda_K is positive at ``lag_min`` and negative at a later lag
  within ``tmax_ps`` is over-split, and the run is not usable;
* the report says how many lags were read and at how many lambda_K was below the
  threshold, so the verdict is visibly not a one-lag one;
* without a ``lag_scan`` block the eigenvalue check is "not run" -- never "passed" --
  ``usable`` is what it was before, and the short form says how to switch it on;
* ``dense_upto_frames`` finds a minimum the coarse log grid steps over.
"""
import numpy as np
import pytest

from entrovamp.diagnose import format_diagnosis, run_diagnose
from entrovamp.states.transition import lag_grid, lag_scan, log_lags


def _cache(tmp_path, probs, name="run"):
    run = tmp_path / name
    run.mkdir(parents=True, exist_ok=True)
    n_frames, n_atoms, _ = probs.shape
    np.savez(run / "probs.npz",
             **{"probs__Ag": probs.astype(np.float32),
                "traj_lengths": np.array([n_frames]),
                "element_symbols": np.array(["Ag"]),
                "n_per_e_keys": np.array(["Ag"]),
                "n_per_e_values": np.array([n_atoms])})
    return {"run_dir": str(run), "element": "Ag", "start_frac": 0.0, "sieve_frames": 10}


def _square_wave(period, n_frames=400, n_atoms=4):
    """One-hot K = 2 labels: each atom sits ``period // 2`` frames in state 0, then as
    many in state 1, atoms phase-shifted. With one-hot probabilities the soft matrix is
    the counted one, and its lambda_2 at lag L <= period / 2 is ``1 - 4 L / period``:
    positive below a quarter period, negative beyond it, -1 at half a period."""
    half = period // 2
    t = np.arange(n_frames)[:, None] + np.arange(n_atoms)[None, :] * 3
    lab = (t // half) % 2
    return np.eye(2)[lab]


# ------------------------------------------------------------------ the grid
@pytest.mark.parametrize("lo, hi, n", [(1, 50, 8), (30, 208333, 32), (5, 5, 4)])
def test_lag_grid_without_the_dense_part_is_log_lags(lo, hi, n):
    np.testing.assert_array_equal(lag_grid(lo, hi, n), log_lags(lo, hi, n))
    np.testing.assert_array_equal(lag_grid(lo, hi, n, dense_upto=None), log_lags(lo, hi, n))


def test_lag_grid_adds_every_integer_up_to_dense_upto():
    g = lag_grid(30, 208333, 32, dense_upto=100)
    assert set(range(30, 101)) <= set(g.tolist())
    assert set(log_lags(30, 208333, 32).tolist()) <= set(g.tolist())
    assert np.all(np.diff(g) > 0)                         # strictly increasing, unique
    assert g[0] == 30 and g[-1] == 208333
    # capped at lag_max: a dense part past the end of the scan adds nothing beyond it
    np.testing.assert_array_equal(lag_grid(1, 20, 3, dense_upto=500), np.arange(1, 21))


@pytest.mark.parametrize("bad", [0, 2, 3.5, "10", True])
def test_lag_grid_refuses_a_dense_upto_below_lag_min_or_not_an_integer(bad):
    with pytest.raises(ValueError, match="dense_upto"):
        lag_grid(3, 50, 8, dense_upto=bad)


# ------------------------------------------------------------------ the gate
def test_the_synthetic_series_has_the_eigenvalues_worked_out_above():
    probs = _square_wave(20)
    eig = lag_scan(probs, [1, 4, 5, 6, 10])
    np.testing.assert_allclose(eig[:, -1], [0.8, 0.2, 0.0, -0.2, -1.0], atol=0.03)


def test_positive_at_lag_min_negative_later_is_oversplit_and_not_usable(tmp_path):
    cfg = _cache(tmp_path, _square_wave(20))
    rep = run_diagnose({**cfg, "dt_ps": 0.01,
                        "lag_scan": {"lag_min": 1, "lag_max": 20, "n": 12}})
    scan = rep["lag_scan"]
    assert scan["eig"][0][-1] > 0.7, "lambda_K at lag_min alone would pass"
    assert scan["oversplit"] is True and scan["min_eig"] < -0.5
    assert scan["n_lags_upto_tmax"] == len(scan["lags_frames"]) > 1
    assert 1 < scan["n_lags_below_thresh"] < scan["n_lags_upto_tmax"]
    assert rep["usable"] is False
    gate = rep["gate"]
    assert gate["passes"] is False and gate["failed"] == ["oversplit"]
    assert gate["checks"]["oversplit"]["status"] == "failed"
    assert set(gate["checks"]) == {"oversplit", "confidence", "spectral_gap",
                                   "own_motion"}
    assert gate["checks"]["confidence"]["status"] == "passed"
    assert f"{scan['n_lags_below_thresh']} of the {scan['n_lags_upto_tmax']}" in \
        gate["checks"]["oversplit"]["reason"]
    text = format_diagnosis(rep)
    assert "OVER-SPLIT" in text and "NOT USABLE" in text and "oversplit" in text


def test_a_clean_scan_passes_the_eigenvalue_check(tmp_path):
    cfg = _cache(tmp_path, _square_wave(200, n_frames=800))
    rep = run_diagnose({**cfg, "dt_ps": 0.01,
                        "lag_scan": {"lag_min": 1, "lag_max": 30, "n": 8}})
    assert rep["lag_scan"]["oversplit"] is False
    assert rep["lag_scan"]["n_lags_below_thresh"] == 0
    assert rep["gate"]["checks"]["oversplit"]["status"] == "passed"
    assert rep["usable"] is True and rep["gate"]["passes"] is True
    assert "usable: every check that ran passed" in format_diagnosis(rep)


def test_without_the_block_the_eigenvalue_check_is_not_run_and_says_so(tmp_path):
    """Not "passed": a verdict that silently skipped the rule would read as a pass.
    `usable` then rests on the confidence check alone (a rare state only warns)."""
    cfg = _cache(tmp_path, _square_wave(20))
    rep = run_diagnose(cfg)
    assert "lag_scan" not in rep
    over = rep["gate"]["checks"]["oversplit"]
    assert over["status"] == "not run"
    assert "lag_scan: {lag_min:" in over["reason"]
    assert rep["usable"] is True and rep["gate"]["failed"] == []
    assert rep["usable"] == rep["confidence"]["passes"]
    text = format_diagnosis(rep)
    assert "eigenvalue gate NOT evaluated" in text
    assert "lag_scan: {lag_min: <training lag in frames>}" in text
    assert "lag scan of" not in text


def test_the_dense_grid_finds_a_minimum_the_log_grid_misses(tmp_path):
    """Period 20: lambda_2 = 1 - L/5 for L <= 10. The 3-point log grid 1, 4, 20 reads
    0.8, 0.2, 1.0 and passes; every lag 1..20 reaches -1 at L = 10."""
    cfg = _cache(tmp_path, _square_wave(20))
    block = {"lag_min": 1, "lag_max": 20, "n": 3}
    coarse = run_diagnose({**cfg, "dt_ps": 0.01, "lag_scan": block})["lag_scan"]
    assert coarse["lags_frames"] == [1, 4, 20]
    assert coarse["oversplit"] is False and coarse["min_eig"] > 0
    dense = run_diagnose({**cfg, "dt_ps": 0.01,
                          "lag_scan": {**block, "dense_upto_frames": 20}})
    scan = dense["lag_scan"]
    assert scan["lags_frames"] == list(range(1, 21))
    assert scan["dense_upto_frames"] == 20
    assert scan["oversplit"] is True and scan["min_eig"] == pytest.approx(-1.0, abs=0.03)
    assert scan["min_eig_lag_ps"] == pytest.approx(0.10)
    assert dense["usable"] is False


def test_lags_beyond_tmax_are_not_counted_below_thresh(tmp_path):
    """Period 20, dt 0.01 ps, tmax_ps 0.075: the grid is 1, 2, 3, 4, 5, 7, 9, 12, 15, 20
    frames; the rule reads lags <= 7 (0.07 ps), where only lag 7 is negative
    (lambda_2 = -0.4). Lags 9 and 12 are negative too but lie beyond tmax_ps, and must
    count neither in n_lags_below_thresh nor in the verdict's minimum."""
    cfg = _cache(tmp_path, _square_wave(20))
    rep = run_diagnose({**cfg, "dt_ps": 0.01,
                        "lag_scan": {"lag_min": 1, "lag_max": 20, "n": 12,
                                     "tmax_ps": 0.075}})
    scan = rep["lag_scan"]
    assert scan["lags_frames"] == [1, 2, 3, 4, 5, 7, 9, 12, 15, 20]
    lam = np.array(scan["eig"])[:, -1]
    beyond = np.array(scan["lags_ps"]) > 0.075
    assert (lam[beyond] < -0.02).sum() == 2, "negative lags exist past tmax_ps"
    assert scan["n_lags_upto_tmax"] == 6
    assert scan["n_lags_below_thresh"] == 1
    assert scan["min_eig"] == pytest.approx(-0.4, abs=0.03)
    assert scan["min_eig_lag_ps"] == pytest.approx(0.07)
    assert "1 of the 6" in rep["gate"]["checks"]["oversplit"]["reason"]


def test_a_dense_upto_frames_past_lag_max_is_capped_and_both_values_reported(tmp_path):
    cfg = _cache(tmp_path, _square_wave(20))
    scan = run_diagnose({**cfg, "dt_ps": 0.01,
                         "lag_scan": {"lag_min": 1, "lag_max": 20, "n": 3,
                                      "dense_upto_frames": 500}})["lag_scan"]
    assert scan["lags_frames"] == list(range(1, 21))
    assert scan["dense_upto_frames"] == 500
    assert scan["dense_upto_frames_effective"] == 20
    plain = run_diagnose({**cfg, "dt_ps": 0.01,
                          "lag_scan": {"lag_min": 1, "lag_max": 20, "n": 3}})["lag_scan"]
    assert plain["dense_upto_frames"] is None
    assert plain["dense_upto_frames_effective"] is None


def test_dense_upto_frames_is_refused_when_not_an_integer_at_least_lag_min(tmp_path):
    cfg = _cache(tmp_path, _square_wave(20))
    with pytest.raises(ValueError, match="dense_upto"):
        run_diagnose({**cfg, "dt_ps": 0.01,
                      "lag_scan": {"lag_min": 5, "dense_upto_frames": 2}})
