"""Own-motion site detection.

`cles(a, b)` is the common-language effect size P(a > b) + 0.5 P(a == b), so the
argument order matters: it answers "how often does a exceed b", not the reverse.
The 0.55 default cut in `own_motion_test` is read against that orientation.
"""
import numpy as np
import pytest

from entrovamp.states.own_motion import cles


def test_cles_is_one_half_for_identically_distributed_samples():
    rng = np.random.default_rng(0)
    a = rng.normal(size=4000)
    b = rng.normal(size=4000)
    assert cles(a, b) == pytest.approx(0.5, abs=0.02)


def test_cles_is_one_when_a_dominates_b():
    assert cles(np.ones(100), np.zeros(100)) == 1.0


def test_cles_is_zero_when_b_dominates_a():
    assert cles(np.zeros(100), np.ones(100)) == 0.0


def test_ties_count_half():
    assert cles(np.zeros(50), np.zeros(50)) == pytest.approx(0.5)


def test_empty_input_is_nan_not_an_exception():
    assert np.isnan(cles(np.array([]), np.ones(3)))
    assert np.isnan(cles(np.ones(3), np.array([])))


def test_cles_matches_the_brute_force_definition():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 5, size=200).astype(float)
    b = rng.integers(0, 5, size=150).astype(float)
    brute = (np.greater.outer(a, b).mean() + 0.5 * np.equal.outer(a, b).mean())
    assert cles(a, b) == pytest.approx(brute, rel=1e-12)
