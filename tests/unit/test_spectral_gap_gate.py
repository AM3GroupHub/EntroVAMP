"""The spectral-gap check: decisive, and the gap half of the paper's K rule.

The rule keeps "the largest K for which the next eigenvalue is either negative or
separated from lambda_K by a large spectral gap". The sign half is the over-split
check. The gap half: from the implied timescales ``t_i = -tau / ln(lambda_i)`` at the
training lag, a model fails when any ratio of consecutive timescales exceeds
``gap_max`` (default 200): it resolves processes far faster than its slow ones, which
is what a population split along a fast internal mode looks like -- a real relaxing
process, so its eigenvalue stays positive and the sign rule cannot see it. No
occupancy enters. What these tests pin:

* the pure functions: timescales, consecutive ratios (lag-free), and
  ``spectral_gap_test`` on the examples (timescales 2004 / 1.39 ps fail; 361 / 2.8 ps
  pass at the default and fail at 100; 43 / 2.1 / 0.54 ps pass; an eight-state model
  with its gap after the fourth eigenvalue fails with ``gap_index`` 4, its four slow
  eigenvalues pass), and every undefined case;
* the gate check: failed (``usable`` False, the verdict names it) / passed / not
  applicable / not run / off, its JSON, and the text that says which frames and lag it
  reads;
* ``select_K``: the full rule by default, the sign rule alone with ``gap_max=None``.
"""
import json
import math

import numpy as np
import pytest

from entrovamp.diagnose import format_diagnosis, format_diagnosis_log, run_diagnose
from entrovamp.states import transition
from entrovamp.states.transition import (GAP_MAX, implied_timescales, select_K,
                                         spectral_gap_test, timescale_ratios)

#: Lags 1..20 frames at 0.01 ps: every lag within the default tmax_ps.
SCAN = {"dt_ps": 0.01, "lag_scan": {"lag_min": 1, "lag_max": 20, "n": 12}}


def _row(ts, tau=0.3):
    """A descending eigenvalue row from implied timescales at lag ``tau``."""
    return np.array([1.0] + [math.exp(-tau / t) for t in ts])


# ------------------------------------------------------------------ the pure functions
def test_implied_timescales_are_minus_lag_over_log_lambda():
    row = np.array([1.0, 0.9, 0.5, 0.1])
    t = implied_timescales(row, 30)
    np.testing.assert_allclose(t, [-30 / np.log(0.9), -30 / np.log(0.5),
                                   -30 / np.log(0.1)])
    assert t.shape == (3,)                      # K - 1: the stationary one is left out


def test_implied_timescales_are_infinite_at_one_and_nan_where_undefined():
    t = implied_timescales(np.array([1.0, 1.0, 0.5, 0.0, -0.2]), 1.0)
    assert t[0] == np.inf                       # lambda = 1: a process that never decays
    assert np.isnan(t[2]) and np.isnan(t[3])    # lambda <= 0: no timescale
    assert t[1] == pytest.approx(-1 / np.log(0.5))
    assert np.isnan(implied_timescales(np.array([1.0, np.nan]), 1.0)[0])


def test_timescale_ratios_are_consecutive_and_lag_free():
    row = np.array([1.0, 0.99, 0.9, 0.5, 0.1])
    r = timescale_ratios(row)
    assert r.shape == (3,)                      # K - 2
    for lag in (1, 30, 0.3, 0.006, 1234.5):
        t = implied_timescales(row, lag)
        np.testing.assert_allclose(t[:-1] / t[1:], r, rtol=1e-12)


def test_a_split_population_fails():
    """Three states, timescales (2004, 1.39) ps."""
    out = spectral_gap_test(_row([2004, 1.39]))
    assert out["why"] is None and out["n_left_out"] == 0
    assert out["ratios"] == [pytest.approx(2004 / 1.39, rel=1e-9)]
    assert out["largest_ratio"] == pytest.approx(2004 / 1.39, rel=1e-9)
    assert out["gap_index"] == 2 and out["passes"] is False
    assert out["timescales"] == pytest.approx([2004 / 0.3, 1.39 / 0.3])   # in lags


def test_a_ratio_between_100_and_200_passes_at_the_default_only():
    """Three states, timescales (361, 2.8) ps: a ratio of 129."""
    out = spectral_gap_test(_row([361, 2.8]))
    assert out["largest_ratio"] == pytest.approx(361 / 2.8) and out["passes"] is True
    assert spectral_gap_test(_row([361, 2.8]), gap_max=100)["passes"] is False
    assert GAP_MAX == 200.0


def test_small_ratios_pass():
    """Four states, timescales (43, 2.1, 0.54) ps: ratios 20 and 3.9."""
    out = spectral_gap_test(_row([43, 2.1, 0.54]))
    assert out["ratios"] == pytest.approx([43 / 2.1, 2.1 / 0.54])
    assert out["largest_ratio"] == pytest.approx(43 / 2.1) and out["gap_index"] == 2
    assert out["passes"] is True


#: Eight states: three slow processes, a gap of 200 / 0.8 = 250, four fast ones.
EIGHT = [500.0, 300.0, 200.0, 0.8, 0.6, 0.5, 0.4]


def test_the_gap_is_found_wherever_it_is():
    """The eight-state model's gap lies after lambda_4, not between the last pair (its
    last ratio is 1.25): it fails, and the eigenvalues above the gap support four
    states. Its four slow eigenvalues alone pass."""
    out = spectral_gap_test(_row(EIGHT))
    assert out["ratios"][-1] == pytest.approx(0.5 / 0.4)
    assert out["largest_ratio"] == pytest.approx(250.0)
    assert out["gap_index"] == 4 and out["passes"] is False
    assert spectral_gap_test(_row(EIGHT[:3]))["passes"] is True
    # the largest gap names gap_index, wherever it is
    two = spectral_gap_test(_row([500, 2.0, 1.5, 0.001]))
    assert two["gap_index"] == 4 and two["largest_ratio"] == pytest.approx(1500.0)


def test_the_threshold_is_a_parameter():
    row = _row([2004, 1.39])
    assert spectral_gap_test(row, gap_max=2000)["passes"] is True
    off = spectral_gap_test(row, gap_max=None)
    assert off["passes"] is True and off["largest_ratio"] == pytest.approx(2004 / 1.39)


def test_eigenvalues_outside_0_1_are_left_out_and_counted():
    """A timescale exists only for an eigenvalue in (0, 1): ratios are formed between
    defined consecutive timescales only, and the others are counted."""
    neg = spectral_gap_test(np.array([1.0, 0.9999, 0.5, -0.01]))
    assert neg["ratios"][0] > 200 and neg["ratios"][1] is None
    assert neg["n_left_out"] == 1 and neg["gap_index"] == 2 and neg["passes"] is False
    top = spectral_gap_test(np.array([1.0, 1.0, 0.9, 0.5]))      # see the test below
    assert top["ratios"][0] == np.inf and top["n_left_out"] == 0
    assert top["ratios"][1] == pytest.approx(np.log(0.5) / np.log(0.9))
    nan = spectral_gap_test(np.array([1.0, 0.9, 0.5, np.nan]))
    assert nan["n_left_out"] == 1 and nan["ratios"][1] is None


@pytest.mark.parametrize("row, words", [
    ([1.0, 0.8], "K = 2"),
    ([1.0], "K = 1"),
    ([1.0, 0.9, -0.01], "no two consecutive timescales are defined (1 of the 2"),
    ([1.0, 0.9, np.nan], "no two consecutive timescales are defined"),
    # several processes that never decay and nothing decaying after them: two infinite
    # timescales have no ratio
    ([1.0, 1.0, 1.0], "2 of the 2 non-trivial eigenvalues lie at or above 1"),
    ([1.0, 1.0, -0.01], "1 of the 2 non-trivial eigenvalues lie at or above 1"),
])
def test_undefined_cases_are_not_applicable_and_pass(row, words):
    out = spectral_gap_test(np.array(row))
    assert out["passes"] is True and out["gap_index"] is None and words in out["why"]


def test_an_eigenvalue_at_one_is_an_infinite_timescale_and_fails():
    """lambda_i >= 1 at a non-trivial position: a process that does not decay (no
    exchange at all between some states), an infinite timescale. Its ratio to the next
    defined timescale is infinite, so the test fails -- as it does for lambda_i a
    rounding error below 1, where the ratio is merely huge: no discontinuity at 1."""
    at_one = spectral_gap_test(np.array([1.0, 1.0, 0.5]))
    below = spectral_gap_test(np.array([1.0, 1.0 - 1e-12, 0.5]))
    for out in (at_one, below):
        assert out["passes"] is False and out["why"] is None and out["gap_index"] == 2
    assert at_one["largest_ratio"] == np.inf and at_one["ratios"] == [np.inf]
    assert at_one["timescales"][0] == np.inf and at_one["n_infinite"] == 1
    assert at_one["n_left_out"] == 0
    assert below["largest_ratio"] > 1e11 and below["n_infinite"] == 0
    # off: passes, the infinite ratio still reported
    off = spectral_gap_test(np.array([1.0, 1.0, 0.5]), gap_max=None)
    assert off["passes"] is True and off["largest_ratio"] == np.inf
    # an infinite run before decaying processes: the gap sits after the run
    run = spectral_gap_test(np.array([1.0, 1.0, 1.0, 0.5, 0.4]))
    assert run["ratios"][0] is None and run["ratios"][1] == np.inf
    assert run["gap_index"] == 3 and run["passes"] is False and run["n_infinite"] == 2


def test_an_infinite_timescale_in_the_gate_says_so_and_the_json_is_valid():
    from entrovamp.diagnose import _gap_summary, _spectral_gap_check

    rep = {"K": 3, "n_frames_cached": 100,
           "lag_scan": {"eig": [[1.0, 1.0, 0.5]], "lags_frames": [30],
                        "lags_ps": [0.3]}}
    check = _spectral_gap_check(rep, 200.0)
    assert check["status"] == "failed" and check["gap_index"] == 2
    assert check["largest_ratio"] is None and check["ratios"] == [None]
    assert check["n_infinite"] == 1 and check["timescales_ps"][0] is None
    assert "t_2 is infinite (lambda_2 = 1 >= 1" in check["reason"]
    assert "an infinite ratio" in check["reason"] and "use K <= 2" in check["reason"]
    json.dumps(check, allow_nan=False)
    summary = _gap_summary(check, 3, ".3g")
    assert "t_2..t_3 = [inf, " in summary and "ratios t_i/t_i+1 = [inf]" in summary
    assert "largest inf after lambda_2" in summary


def test_a_row_that_is_not_descending_is_refused():
    with pytest.raises(ValueError, match="descending"):
        spectral_gap_test(np.array([1.0, 0.2, 0.5]))


@pytest.mark.parametrize("bad", ["100", True, -1, 0.5, float("nan"), float("inf"), [3]])
def test_check_gap_max_refuses_what_is_not_a_threshold(bad):
    with pytest.raises(ValueError, match="gap_max"):
        transition.check_gap_max(bad)


def test_check_gap_max_accepts_off_and_numbers():
    assert transition.check_gap_max(0) is None and transition.check_gap_max(None) is None
    assert transition.check_gap_max(100) == 100.0 and transition.check_gap_max(1) == 1.0


def test_the_names_are_exported_and_spectral_gaps_is_kept():
    for name in ("implied_timescales", "timescale_ratios", "spectral_gap_test",
                 "GAP_MAX", "check_gap_max", "RARE_OCCUPANCY", "check_rare_occupancy"):
        assert name in transition.__all__
    np.testing.assert_allclose(transition.spectral_gaps(np.array([1.0, 0.5, 0.25])),
                               [2.0, 2.0])


# ------------------------------------------------------------------ the gate
def _simulate(P, n_frames=20000, n_atoms=10, seed=0):
    """Labels of a Markov chain with one-step matrix ``P``, one step per frame."""
    cum = np.cumsum(P, axis=1)
    rng = np.random.default_rng(seed)
    lab = np.empty((n_frames, n_atoms), dtype=int)
    lab[0] = rng.integers(0, 2, n_atoms)
    u = rng.random((n_frames, n_atoms))
    for t in range(1, n_frames):
        lab[t] = (u[t][:, None] > cum[lab[t - 1]]).sum(axis=1)
    return lab


def _split_matrix(eps=0.002, fast=0.3):
    """State 0 against {1, 2} slow (``eps``), 1 and 2 exchanging fast: one population
    split in two. Symmetric, so every state holds a third; eigenvalues 1,
    ``1 - 1.5 eps`` and ``1 - eps / 2 - 2 fast``."""
    return np.array([[1 - eps, eps / 2, eps / 2],
                     [eps / 2, 1 - eps / 2 - fast, fast],
                     [eps / 2, fast, 1 - eps / 2 - fast]])


def _rare_matrix(pi=(0.665, 0.333, 0.002), slow=0.001, leave=0.3):
    """Two stable populations exchanging slowly and a rare state left within a few
    steps; reversible with respect to ``pi``."""
    pa, pb, pr = pi
    T = np.zeros((3, 3))
    T[0, 1], T[2, 0], T[2, 1] = slow, leave, leave
    T[1, 0] = pa * slow / pb
    T[0, 2], T[1, 2] = pr * leave / pa, pr * leave / pb
    T[np.arange(3), np.arange(3)] = 1 - T.sum(axis=1)
    return T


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
    return {"run_dir": str(run), "element": "Ag", "start_frac": 0.0,
            "sieve_frames": 1000}


def _one_hot(lab, K=3):
    return np.eye(K)[lab]


@pytest.fixture(scope="module")
def split_chain():
    return _simulate(_split_matrix())


@pytest.fixture(scope="module")
def rare_chain():
    """A rare state left at 0.16 per step to each side: t_2 / t_3 about 130."""
    return _simulate(_rare_matrix(leave=0.16), seed=1)


def test_a_split_population_fails_the_gate(tmp_path, split_chain):
    rep = run_diagnose({**_cache(tmp_path, _one_hot(split_chain)), **SCAN})
    assert rep["lag_scan"]["oversplit"] is False            # the sign rule passes it
    gate = rep["gate"]
    assert rep["usable"] is False and gate["failed"] == ["spectral_gap"]
    check = gate["checks"]["spectral_gap"]
    assert check["status"] == "failed"
    row = rep["lag_scan"]["eig"][0]
    assert check["eigenvalues"] == row and (check["lag_frames"], check["lag_ps"]) == (1, 0.01)
    t = [-1 / math.log(x) for x in row[1:]]
    assert check["timescales_frames"] == pytest.approx(t, rel=1e-12)
    assert check["timescales_ps"] == pytest.approx([x * 0.01 for x in t], rel=1e-12)
    assert check["ratios"] == [pytest.approx(t[0] / t[1])]
    assert check["largest_ratio"] == pytest.approx(t[0] / t[1])
    assert check["ratios"][0] == pytest.approx(np.log(0.399) / np.log(0.997), rel=0.15)
    assert check["gap_index"] == 2 and check["n_left_out"] == 0
    assert check["gap_max"] == 200.0 and check["frames"] == [0, 20000]
    reason = check["reason"]
    assert (f"a spectral gap of {check['largest_ratio']:.3g} between t_2 = "
            f"{t[0] * 0.01:.3g} ps and t_3 = {t[1] * 0.01:.3g} ps") in reason
    assert "more than gap_max = 200 times faster than its slow ones" in reason
    assert "the eigenvalues above the gap support 2 states; use K <= 2" in reason
    json.dumps(check, allow_nan=False)

    text = format_diagnosis(rep)
    assert "NOT USABLE: failed spectral_gap" in text and "SPECTRAL GAP:" in text
    assert "(warning" not in text
    log = format_diagnosis_log(rep)
    assert "spectral_gap FAILED" in log
    assert "VERDICT: NOT USABLE -- failed: spectral_gap" in log


def test_occupancy_plays_no_role(tmp_path, rare_chain):
    """A rare, short-lived third state beside two stable populations, at a ratio of
    about 130: passes at the default, fails at gap_max 100, whatever its occupancy."""
    rep = run_diagnose({**_cache(tmp_path, _one_hot(rare_chain)), **SCAN})
    check = rep["gate"]["checks"]["spectral_gap"]
    assert 100 < check["largest_ratio"] < 200 and check["status"] == "passed"
    assert f"largest consecutive timescale ratio {check['largest_ratio']:.3g} <= " \
           f"gap_max 200" in check["reason"]
    assert rep["usable"] is True and rep["states"]["rare_states"] == [2]
    assert "rare_states" not in check and "K_populated" not in check
    low = run_diagnose({**_cache(tmp_path, _one_hot(rare_chain), name="low"), **SCAN,
                        "gap_max": 100})
    assert low["gate"]["failed"] == ["spectral_gap"] and low["usable"] is False


def test_the_timescales_are_the_markov_blocks_on_the_same_frames(tmp_path, split_chain):
    """With the report window = every frame (start_frac 0), the Markov block's report
    row is the lag scan's first row, and its timescales give the same ratio."""
    rep = run_diagnose({**_cache(tmp_path, _one_hot(split_chain)), **SCAN})
    ts = rep["markov_by_window"]["report"]["timescales_frames"][1:]
    assert rep["gate"]["checks"]["spectral_gap"]["ratios"][0] == pytest.approx(
        ts[0] / ts[1], rel=1e-9)


def test_a_small_ratio_passes(tmp_path):
    lab = _simulate(_split_matrix(fast=0.01))       # ratio about 7
    rep = run_diagnose({**_cache(tmp_path, _one_hot(lab)), **SCAN})
    check = rep["gate"]["checks"]["spectral_gap"]
    assert check["status"] == "passed" and check["gap_index"] == 2
    assert 3 < check["ratios"][0] < 15
    assert "largest consecutive timescale ratio" in check["reason"]
    assert "<= gap_max 200" in check["reason"]
    assert rep["usable"] is True
    # the same model under a lower gap_max fails
    low = run_diagnose({**_cache(tmp_path, _one_hot(lab), name="low"), **SCAN,
                        "gap_max": 2})
    assert low["gate"]["failed"] == ["spectral_gap"] and low["usable"] is False


@pytest.mark.parametrize("off", [0, 0.0, None])
def test_gap_max_zero_or_null_switches_the_check_off(tmp_path, split_chain, off):
    rep = run_diagnose({**_cache(tmp_path, _one_hot(split_chain)), **SCAN, "gap_max": off})
    check = rep["gate"]["checks"]["spectral_gap"]
    assert check["status"] == "passed" and check["gap_max"] is None
    assert "gap_max 0: check off" in check["reason"]
    assert check["ratios"][0] > 200                 # still reported
    assert rep["usable"] is True and rep["gate"]["not_run"] == []
    # a deciding check that did not decide is named in the verdict line
    assert format_diagnosis(rep).splitlines()[-1] == (
        "usable: every check that ran passed (off: spectral_gap)")
    assert ("VERDICT: USABLE -- every check that ran passed (off: spectral_gap)"
            in format_diagnosis_log(rep))


def test_two_states_are_not_applicable(tmp_path):
    t = np.arange(4000)[:, None] + 7 * np.arange(6)[None, :]
    lab = (t // 200) % 2
    rep = run_diagnose({**_cache(tmp_path, _one_hot(lab, K=2)), **SCAN})
    check = rep["gate"]["checks"]["spectral_gap"]
    assert check["status"] == "not applicable" and "K = 2" in check["reason"]
    assert check["ratios"] == [] and check["gap_index"] is None
    gate = rep["gate"]
    assert gate["not_run"] == [] and gate["failed"] == [] and rep["usable"] is True
    text = format_diagnosis(rep)
    assert "usable: every check that ran passed" in text and "(not run" not in text
    assert "implied timescale t_2 = [" in text
    log = " ".join(format_diagnosis_log(rep).split())
    assert "spectral_gap N/A" in log
    assert "t_2..t_2" not in log and "implied timescale t_2 = [" in log
    assert "no ratio to judge (not applicable)" in log


def _verdict(K, gap, conf_thresh=0.07, failed=()):
    """A report with just what verdict_line reads."""
    from entrovamp.diagnose import verdict_line

    checks = {"oversplit": {"status": "passed"},
              "confidence": {"status": "failed" if "confidence" in failed else "passed"},
              "spectral_gap": gap}
    rep = {"K": K, "confidence": {"conf_thresh": conf_thresh},
           "gate": {"passes": not failed, "failed": list(failed), "not_run": [],
                    "checks": checks}}
    return verdict_line(rep), verdict_line(rep, short=False)


def test_the_verdict_line_names_a_check_that_did_not_decide():
    """spectral_gap not applicable at K >= 3 (no ratio defined: e.g. lambda_3 in
    [-0.02, 0], inside the over-split tolerance) is named; at K <= 2, where there is
    never a ratio, it stays silent. Off checks are named whether the run passes or
    not."""
    na = {"status": "not applicable", "gap_max": 200.0}
    assert _verdict(3, na) == (
        "usable: every check that ran passed (not applicable: spectral_gap)",
        "USABLE -- every check that ran passed (not applicable: spectral_gap)")
    assert _verdict(2, na)[0] == "usable: every check that ran passed"
    off = {"status": "passed", "gap_max": None}
    assert _verdict(3, off, conf_thresh=0)[0] == (
        "usable: every check that ran passed (off: confidence, spectral_gap)")
    assert _verdict(3, off, failed=("confidence",))[0] == (
        "NOT USABLE: failed confidence (off: spectral_gap)")
    on = {"status": "passed", "gap_max": 200.0}
    assert _verdict(3, on)[0] == "usable: every check that ran passed"
    # K = 1 passes the confidence check by construction, not because it is off
    assert _verdict(1, na, conf_thresh=0)[0] == "usable: every check that ran passed"


def test_not_applicable_at_three_states_from_the_check_to_the_verdict():
    """K = 3 with lambda_3 = -0.01 at the training lag (inside the -0.02 tolerance, so
    the over-split rule passes it): the gap check has no ratio, and the verdict line
    built from that check says so."""
    from entrovamp.diagnose import _spectral_gap_check

    rep = {"K": 3, "n_frames_cached": 100,
           "lag_scan": {"eig": [[1.0, 0.9, -0.01]], "lags_frames": [30],
                        "lags_ps": [0.3]}}
    check = _spectral_gap_check(rep, 200.0)
    assert check["status"] == "not applicable"
    assert _verdict(3, check)[0].endswith("(not applicable: spectral_gap)")


def test_a_non_finite_eigenvalue_is_not_applicable_and_the_json_is_valid():
    from entrovamp.diagnose import _spectral_gap_check

    rep = {"K": 3, "n_frames_cached": 100,
           "lag_scan": {"eig": [[1.0, 0.9, float("nan")]], "lags_frames": [30],
                        "lags_ps": [0.3]}}
    check = _spectral_gap_check(rep, 200.0)
    assert check["status"] == "not applicable"
    assert "no two consecutive timescales are defined" in check["reason"]
    assert check["eigenvalues"][-1] is None
    json.dumps(check, allow_nan=False)


def test_without_a_lag_scan_the_check_is_not_run(tmp_path, split_chain):
    rep = run_diagnose(_cache(tmp_path, _one_hot(split_chain)))
    check = rep["gate"]["checks"]["spectral_gap"]
    assert check["status"] == "not run" and "lag_scan: {lag_min:" in check["reason"]
    assert rep["gate"]["not_run"] == ["oversplit", "spectral_gap"]
    assert rep["usable"] is True
    assert ("usable, but over-splitting was NOT checked "
            "(not run: oversplit, spectral_gap)") in format_diagnosis(rep)


@pytest.mark.parametrize("bad", ["100", True, -5, 0.5, float("nan")])
def test_a_bad_gap_max_is_refused_before_the_cache_is_read(tmp_path, bad):
    with pytest.raises(ValueError, match="gap_max"):
        run_diagnose({"run_dir": str(tmp_path / "nowhere"), "gap_max": bad})


def test_gap_max_through_the_command_line(tmp_path, split_chain, capsys):
    import yaml

    from entrovamp.cli import main

    cfg = _cache(tmp_path, _one_hot(split_chain))
    path = tmp_path / "diag.yaml"
    path.write_text(yaml.safe_dump({**cfg, **SCAN,
                                    "diagnose_out": str(tmp_path / "d.json")}))
    assert main(["diagnose", "-c", str(path)]) == 0
    assert "NOT USABLE: failed spectral_gap" in capsys.readouterr().out
    assert main(["diagnose", "-c", str(path), "--set", "gap_max=0"]) == 0
    assert "usable: every check that ran passed" in capsys.readouterr().out


def test_the_gap_lines_say_which_frames_and_lag(tmp_path, split_chain):
    rep = run_diagnose({**_cache(tmp_path, _one_hot(split_chain)), **SCAN})
    where = "from the lag scan's first row: every cached frame [0, 20000), lag = 1 frames"
    text = format_diagnosis(rep)
    assert where in text
    assert "the Markov block is on the report window and can differ" in text
    log = " ".join(format_diagnosis_log(rep).split())        # undo the wrapping
    assert where in log
    # the Markov block now precedes the Regime section, as in the research run.log
    assert "the Markov block above is on the report window and can differ" in log
    assert "largest" in log and "after lambda_2" in log


def test_a_lag_min_that_is_not_the_training_lag_is_said_in_the_reason(tmp_path,
                                                                     split_chain):
    cfg = _cache(tmp_path, _one_hot(split_chain))
    (tmp_path / "run" / "training_config.yaml").write_text("data:\n  lag: 2\n")
    rep = run_diagnose({**cfg, **SCAN})
    assert rep["markov_by_window"]["warning"]
    assert "lag_min = 1 frames is not the training lag 2" in \
        rep["gate"]["checks"]["spectral_gap"]["reason"]
    same = tmp_path / "same"
    cfg = _cache(same, _one_hot(split_chain))
    (same / "run" / "training_config.yaml").write_text("data:\n  lag: 1\n")
    assert "training lag" not in run_diagnose({**cfg, **SCAN})["gate"]["checks"][
        "spectral_gap"]["reason"]


# ------------------------------------------------------------------ select_K
def _scan_from_timescales(ts_ps, tau_ps=0.3):
    """A scan from implied timescales at the training lag ``tau_ps``: rows at tau,
    2 tau, ..., up to 10 ps with ``lambda_i = exp(-lag / t_i)``. The first row is the
    training lag's, as every scan here starts at lag_min."""
    lags_ps = tau_ps * np.arange(1, int(10 / tau_ps) + 1)
    eig = np.array([[1.0] + [math.exp(-lag / t) for t in ts_ps] for lag in lags_ps])
    return lags_ps, eig


#: Implied timescales (ps) of the measured examples, per trained K.
SPLIT = {2: [2004.0], 3: [2004.0, 1.39]}
RARE = {2: [361.0], 3: [361.0, 2.8]}
SMALL = {2: [2.8], 3: [2.8, 0.75]}


def _cands(table):
    return {K: _scan_from_timescales(ts) for K, ts in table.items()}


def test_select_K_takes_the_largest_K_passing_both_rules():
    assert select_K(_cands(SPLIT)) == 2          # the split K = 3 fails the gap
    assert select_K(_cands(RARE)) == 3           # 129 <= 200
    assert select_K(_cands(RARE), gap_max=100) == 2
    assert select_K(_cands(SMALL)) == 3          # no gap


def test_select_K_sign_rule_alone_reproduces_the_old_answers():
    for table in (SPLIT, RARE, SMALL):
        assert select_K(_cands(table), gap_max=None) == 3
        assert select_K(_cands(table), gap_max=0) == 3


def test_select_K_finds_the_gap_of_an_eight_state_model():
    cands = {4: _scan_from_timescales(EIGHT[:3]), 8: _scan_from_timescales(EIGHT)}
    assert select_K(cands) == 4
    assert select_K(cands, gap_max=None) == 8


def test_select_K_still_applies_the_other_rules():
    c = {**_cands(SPLIT), 4: (np.array([0.3]), np.array([[1.0, 0.9, 0.5, -0.4]]))}
    assert select_K(c) == 2                                  # 4 over-split, 3 split
    assert select_K(c, c_norm={2: 0.01, 3: 0.9, 4: 0.9}) == 2  # nothing: smallest K
    both = {3: _scan_from_timescales([2004.0, 1.39]),
            4: _scan_from_timescales([500.0, 2.0, 1.0])}
    assert select_K(both) == 3


def test_select_K_takes_the_largest_passing_K_when_passing_is_not_monotonic():
    """{2 passes, 3 fails, 4 passes} returns 4: the rule is the largest trained K that
    passes, not the last K before the first failure -- whichever check fails the
    middle one."""
    gap3 = {2: _scan_from_timescales([2004.0]), 3: _scan_from_timescales([2004.0, 1.39]),
            4: _scan_from_timescales([5.0, 2.0, 1.0])}
    assert select_K(gap3) == 4
    over3 = {**gap3, 3: (np.array([0.3]), np.array([[1.0, 0.9, -0.4]]))}
    assert select_K(over3) == 4
    assert select_K(gap3, c_norm={2: 0.9, 3: 0.9, 4: 0.01}) == 2   # 4 unconfident


def test_select_K_reads_the_gap_on_the_first_row_only():
    """The gap is read at the training lag, the scan's FIRST row, never a later one.
    K = 3 with a gap of about 1440 at the first lag and none at the last is not
    selectable; with no gap at the first lag and one of about 6600 at the last it is.
    Neither row is over-split."""
    lags_ps = np.array([0.3, 9.0])
    gap_first = np.array([[1.0] + [math.exp(-0.3 / t) for t in (2004.0, 1.39)],
                          [1.0, 0.9, 0.5]])
    gap_last = np.array([[1.0, 0.9, 0.5],
                         [1.0, 0.9999, 0.5]])
    assert spectral_gap_test(gap_first[0])["passes"] is False
    assert spectral_gap_test(gap_first[-1])["passes"] is True
    assert spectral_gap_test(gap_last[0])["passes"] is True
    assert spectral_gap_test(gap_last[-1])["passes"] is False
    two = (lags_ps, np.array([[1.0, 0.99], [1.0, 0.9]]))
    assert select_K({2: two, 3: (lags_ps, gap_first)}) == 2
    assert select_K({2: two, 3: (lags_ps, gap_last)}) == 3


def test_a_ratio_exactly_at_gap_max_passes():
    """The test fails ABOVE gap_max: a ratio equal to it passes, in the test and in
    select_K."""
    row = _row([361, 2.8])
    r = spectral_gap_test(row)["largest_ratio"]
    assert spectral_gap_test(row, gap_max=r)["passes"] is True
    assert spectral_gap_test(row, gap_max=float(np.nextafter(r, 0.0)))["passes"] is False
    cands = {2: _scan_from_timescales([361.0]), 3: _scan_from_timescales([361.0, 2.8])}
    assert select_K(cands, gap_max=r) == 3
    assert select_K(cands, gap_max=np.nextafter(r, 0.0)) == 2


@pytest.mark.parametrize("bad", ["100", True, 0.5, -1, float("nan")])
def test_select_K_refuses_a_bad_gap_max(bad):
    with pytest.raises(ValueError, match="gap_max"):
        select_K(_cands(SPLIT), gap_max=bad)
