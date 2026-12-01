"""Unit tests for the one-body estimators.

Ported from the authors' research code, plus the two sieve
behaviours of its sieve-verdict test. That file tested a driver script
(`scripts/test_persite_combine.py`) rather than the package, so its assertions are
re-expressed here against `core.estimators` / `core.sieve_regime`, which now own
the thresholds. Assertions on the withdrawn `sxc` / `sxe` estimators are dropped.
"""
import numpy as np

from entrovamp.constants import R_GAS
from entrovamp.entropy import core


def test_iid_field_all_estimators_near_lnK():
    rng = np.random.default_rng(0)
    K = 3
    labels = rng.integers(0, K, (4000, 64))
    out = core.estimators(labels, K)
    lnK = np.log(K)
    assert abs(out["Sa"] - lnK) < 0.01
    assert abs(out["Spool"] - lnK) < 0.01
    assert out["n_locked"] == 0


def test_frozen_field_Sa_zero_Spool_composition():
    labels = np.tile(np.array([0] * 32 + [1] * 32), (100, 1))
    out = core.estimators(labels, K=2)
    # per_atom_entropy clips freq to 1e-300, so a frozen atom reads
    # -1e-300*log(1e-300) ~ 6.9e-298, i.e. essentially (not exactly) zero.
    assert abs(out["Sa"]) < 1e-12
    assert abs(out["Spool"] - np.log(2)) < 1e-9
    assert out["n_locked"] == 64


def test_frozen_heterogeneous_fails_the_sieve():
    """Three groups frozen at three distinct states: Sa = 0, Spool = ln 3.

    Ratio is 1 and the gap is ln(3) nats = 9.13 J/(K mol), so both gates fire and
    the field is non-exchangeable: atom identity carries all the information.
    """
    labels = np.tile(np.repeat(np.arange(3), 4)[None, :], (50, 1))
    out = core.estimators(labels, K=3)
    exchangeable, ratio = core.sieve_regime(out["Sa"], out["Spool"])
    assert out["Sa"] < 1e-12
    assert abs(out["Spool"] - np.log(3)) < 1e-12
    assert ratio > 0.99
    assert abs((out["Spool"] - out["Sa"]) * R_GAS - np.log(3) * R_GAS) < 1e-9
    assert not exchangeable


def test_iid_labels_pass_the_sieve():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, size=(4000, 24))
    out = core.estimators(labels, K=3)
    exchangeable, ratio = core.sieve_regime(out["Sa"], out["Spool"])
    assert exchangeable and ratio < 0.02
