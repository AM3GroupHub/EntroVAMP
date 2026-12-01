"""Regression gates for the one-body estimators, against 405 archived runs.

A note on what these can and cannot assert. `summary_entropy.json` reports S_pool
and S_atom on the REPORT window, while `sieve_ratio` was evaluated on the earlier,
shorter SIEVE window (for LPS, the first 1.4 ns of a 5 ns trajectory). So the
recorded ratio is deliberately NOT recomputable from the recorded S_pool and
S_atom, and asserting that equality would be wrong. What the data does pin down:

  * the decision rule itself — recorded ratio -> recorded regime, exactly, in
    every run whose operator did not override the sieve (`forced` flag);
  * the Jensen ordering S_pool >= S_atom, in every run;
  * S_loc <= S_atom, in every run.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from entrovamp.constants import R_GAS
from entrovamp.entropy import core

RUNS = json.loads((Path(__file__).parent.parent / "golden" / "entropy_runs.json").read_text())
UNFORCED = [r for r in RUNS if not r["forced"] and r["sieve_ratio"] is not None]


def test_the_golden_set_is_the_one_we_harvested():
    assert len(RUNS) == 405
    assert sum(r["forced"] for r in RUNS) == 8


@pytest.mark.parametrize("rec", UNFORCED, ids=[r["run"] for r in UNFORCED])
def test_sieve_rule_reproduces_the_recorded_regime(rec):
    """Feed the recorded ratio back through the rule and recover the verdict.

    The absolute floor (R * Delta > 0.01 J/(K mol)) cannot bind here: it is
    evaluated on the sieve window, whose Delta is not recorded. The relative gate
    alone reproduces every unforced verdict, which is what this asserts.
    """
    expected = "non-exchangeable" if rec["sieve_ratio"] > core.SIEVE_THRESH else "exchangeable"
    assert rec["regime"] == expected


def test_jensen_ordering_holds_in_every_run():
    for rec in RUNS:
        if rec["S_pool"] is None or rec["S_atom"] is None:
            continue
        assert rec["S_pool"] >= rec["S_atom"] - 1e-9, rec["run"]


def test_s_loc_never_exceeds_s_atom_in_any_run():
    for rec in RUNS:
        if rec["S_loc"] is None or rec["S_atom"] is None:
            continue
        assert rec["S_loc"] <= rec["S_atom"] + 1e-9, rec["run"]


def test_sieve_regime_thresholds():
    """Both gates must open before a system is called non-exchangeable."""
    # ratio 0.25, gap 0.5 nats * R = 4.2 J/(K mol): both gates open
    exch, ratio = core.sieve_regime(1.5, 2.0)
    assert exch is False and ratio == pytest.approx(0.25)

    # ratio 0.002 < 0.003: relative gate shut
    exch, ratio = core.sieve_regime(0.998, 1.0)
    assert exch is True and ratio == pytest.approx(0.002)

    # ratio 0.5 but the absolute gap is 0.0005 nats * R = 0.004 J/(K mol) < 0.01
    exch, _ = core.sieve_regime(0.0005, 0.001)
    assert exch is True

    # Jensen guard: a negative gap cannot make a system non-exchangeable
    exch, ratio = core.sieve_regime(2.0, 1.5)
    assert exch is True and ratio == 0.0


def test_per_atom_entropy_bounds_and_shape():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, size=(2000, 64))
    Ha = core.per_atom_entropy(labels, 5)
    assert Ha.shape == (64,)
    assert np.all(Ha <= np.log(5) + 1e-12)
    assert np.all(Ha >= 0.0)


def test_locked_atom_has_zero_entropy():
    labels = np.zeros((100, 3), dtype=np.int64)
    labels[:, 1] = 2                      # constant but different state
    labels[:50, 2] = 1                    # genuinely mobile
    Ha = core.per_atom_entropy(labels, 3)
    assert Ha[0] == pytest.approx(0.0)
    assert Ha[1] == pytest.approx(0.0)
    assert Ha[2] == pytest.approx(np.log(2))


def test_estimators_obey_jensen_and_report_shape():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, size=(500, 32))
    out = core.estimators(labels, 4)
    assert out["Spool"] >= out["Sa"] - 1e-12
    assert out["N"] == 32 and out["T"] == 500 and out["K"] == 4
    assert set(out) == {"N", "K", "T", "n_locked", "n_mobile", "Sa", "Spool",
                        "ceiling", "conf_med", "conf_norm"}


def test_withdrawn_estimators_are_gone():
    out = core.estimators(np.zeros((10, 4), dtype=np.int64), 2)
    assert "sxc" not in out and "sxe" not in out


def test_shannon_entropy_matches_hand_value():
    assert core.shannon_entropy(np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert core.shannon_entropy(np.array([0.5, 0.5]), base="2") == pytest.approx(1.0)


def test_stationary_distribution_averages_over_frames_and_atoms():
    probs = np.zeros((10, 4, 3))
    probs[..., 0] = 1.0
    pi = core.stationary_distribution(probs)
    assert pi == pytest.approx([1.0, 0.0, 0.0])


def test_alpha_agi_reported_value_matches_the_published_table():
    """The published AgI alpha S_config is half the run's per-mol S_atom.

    The table is per ATOM of AgI; the run reports per mol of the mobile element,
    and K_I = 1 contributes nothing, so halving is the whole conversion.
    """
    table = json.loads((Path(__file__).parent.parent / "golden" / "paper_table.json").read_text())
    alpha = next(r for r in RUNS if r["run"] == "AgI/alpha_400K_AgK5_lag30")
    assert alpha["regime"] == "exchangeable"      # so S_config = S_atom
    assert alpha["S_atom"] / 2.0 == pytest.approx(
        table["AgI_400K"]["alpha"]["S_config"], abs=5e-4)
