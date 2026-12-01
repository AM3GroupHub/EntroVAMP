"""The reporting rule that turns one-body estimates into S_config."""
import json
from pathlib import Path

import pytest

from entrovamp.constants import R_GAS
from entrovamp.entropy import assembly

GOLD = Path(__file__).parent.parent / "golden"


def test_sieve_picks_s_atom_when_the_relative_gap_is_tiny():
    """alpha-AgI, 400 K: recorded regime is exchangeable, so S_config = S_atom."""
    out = assembly.s_config_element(
        s_atom_nats=9.915554791380892 / R_GAS,
        s_pool_nats=9.937421650758639 / R_GAS,
        s_loc_nats=1.0,
    )
    assert out["estimator"] == "S_atom"
    assert out["S_config_nats"] * R_GAS == pytest.approx(9.915554791380892, rel=1e-12)


def test_sieve_picks_s_loc_when_both_gates_open():
    out = assembly.s_config_element(s_atom_nats=1.5, s_pool_nats=2.0, s_loc_nats=1.1)
    assert out["estimator"] == "S_loc"
    assert out["S_config_nats"] == pytest.approx(1.1)
    assert out["ratio"] == pytest.approx(0.25)


def test_absolute_floor_vetoes_a_large_ratio_on_a_vanishing_entropy():
    """Ratio 0.5 but the gap is 0.0005 nats * R = 0.004 J/(K mol) < 0.01."""
    out = assembly.s_config_element(s_atom_nats=0.0005, s_pool_nats=0.001, s_loc_nats=0.0)
    assert out["estimator"] == "S_atom"
    assert out["ratio"] == pytest.approx(0.5)
    assert out["gap_J"] < 0.01


def test_jensen_guard_clamps_a_negative_gap():
    out = assembly.s_config_element(s_atom_nats=2.0, s_pool_nats=1.5, s_loc_nats=0.1)
    assert out["estimator"] == "S_atom" and out["ratio"] == 0.0


def test_total_reproduces_the_published_agi_alpha_value():
    """AgI: K_I = 1 contributes nothing, so Ag carries it all, halved per atom."""
    table = json.loads((GOLD / "paper_table.json").read_text())
    per_element = {
        "Ag": {"S_config_nats": 9.915554791380892 / R_GAS},
        "I": {"S_config_nats": 0.0},
    }
    total = assembly.s_config_total(per_element, {"Ag": 0.5, "I": 0.5})
    assert total * R_GAS == pytest.approx(
        table["AgI_400K"]["alpha"]["S_config"], abs=5e-4)


def test_total_rejects_a_missing_weight():
    with pytest.raises(KeyError, match="Ag"):
        assembly.s_config_total({"Ag": {"S_config_nats": 1.0}}, {"I": 1.0})


def test_total_rejects_weights_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        assembly.s_config_total(
            {"Ag": {"S_config_nats": 1.0}, "I": {"S_config_nats": 0.0}},
            {"Ag": 0.5, "I": 0.2})


def test_every_unforced_golden_run_assembles_to_its_recorded_estimator():
    """Cross-check the real function against the published runs.

    The recorded regime IS the sieve verdict, so feeding the recorded one-body
    pair to s_config_element must reproduce the recorded estimator choice and
    return the matching value. The earlier version of this test re-implemented
    the threshold inline and never called the function, so it would have passed
    with the assembly wired wrongly.
    """
    runs = json.loads((GOLD / "entropy_runs.json").read_text())
    checked = 0
    for r in runs:
        if r["forced"] or r["S_loc"] is None or r["S_pool"] is None:
            continue
        # The verdict is made on the sieve window, whose one-body pair is not
        # recorded; the recorded ratio is its outcome. Reconstruct a decision
        # pair that carries exactly that ratio, so the function under test makes
        # the same call the pipeline made.
        d_pool = 1.0
        d_atom = d_pool * (1.0 - r["sieve_ratio"])
        out = assembly.s_config_element(
            r["S_atom"] / R_GAS, r["S_pool"] / R_GAS, r["S_loc"] / R_GAS,
            decision=(d_atom, d_pool))
        expected = "S_loc" if r["regime"] == "non-exchangeable" else "S_atom"
        assert out["estimator"] == expected, r["run"]
        value = r["S_loc"] if expected == "S_loc" else r["S_atom"]
        assert out["S_config_nats"] * R_GAS == pytest.approx(value, rel=1e-12), r["run"]
        checked += 1
    assert checked == 397


def test_decision_window_overrides_the_report_window_for_the_verdict():
    """The published protocol decides on one window and quotes on another."""
    # Report pair says exchangeable (ratio 0.001), decision pair says otherwise.
    out = assembly.s_config_element(
        s_atom_nats=0.999, s_pool_nats=1.0, s_loc_nats=0.5,
        decision=(1.0, 2.0))                       # ratio 0.5, gap 4.2 J/(K mol)
    assert out["estimator"] == "S_loc"
    assert out["S_config_nats"] == pytest.approx(0.5)
    assert out["ratio"] == pytest.approx(0.5)

    # ... and the reported value still comes from the report window.
    out = assembly.s_config_element(
        s_atom_nats=0.7, s_pool_nats=0.70001, s_loc_nats=0.5,
        decision=(1.0, 1.0))                       # ratio 0 -> exchangeable
    assert out["estimator"] == "S_atom"
    assert out["S_config_nats"] == pytest.approx(0.7)
