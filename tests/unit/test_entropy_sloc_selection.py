# tests/test_sloc_primary_selection.py
"""Unit tests for the pure helpers the entropy driver layers on the estimator.

The estimator (conditional.s_loc_sitefree) is untouched; these cover:
  · conditional.sloc_scan_grid       — the FIXED m grid of the information table,
                                       clipped to [1, N-1]
  · conditional.first_shell_rmin     — DIAGNOSTIC first-shell g(r) minimum
  · core.sieve_regime                — the shared exchangeability verdict

The m selectors these tests once covered (select_sloc_scanmin, the m*-based
select_sloc_primary and its sloc_m_grid) are removed: S_loc is quoted at the m the
caller gives (tests/unit/test_entropy_sloc_policy.py).
"""
import numpy as np

from entrovamp.entropy import core as basic
from entrovamp.entropy import labels as L
from entrovamp.entropy.conditional import (
    MM_GATE, first_shell_rmin, m_from_r, sloc_scan_grid)


def test_mm_gate_default_is_one_percent():
    assert MM_GATE == 0.01


# ---------------------------------------------------------------------------
# sloc_scan_grid  (the FIXED grid, clipped to [1, N-1])
# ---------------------------------------------------------------------------

def test_scan_grid_is_the_fixed_grid():
    assert sloc_scan_grid(1000) == [2, 4, 6, 8, 10, 12, 16, 24, 32, 48]


def test_scan_grid_clipped_to_N_minus_1():
    g = sloc_scan_grid(10)
    assert g == [2, 4, 6, 8]            # only m <= N-1 = 9 survive


# ---------------------------------------------------------------------------
# first_shell_rmin  (DIAGNOSTIC CN detector on a synthetic lattice)
# ---------------------------------------------------------------------------

def _fcc(nfr=5, nc=3, a=4.0, seed=0):
    base = np.array([[0, 0, 0], [0.5, 0.5, 0],
                     [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(nc) for j in range(nc)
                      for k in range(nc)], float)
    ref = ((cells[:, None, :] + base[None, :, :]).reshape(-1, 3)) * a
    Lv = np.array([nc * a] * 3, float)
    rng = np.random.default_rng(seed)
    P = (np.tile(ref, (nfr, 1, 1))
         + rng.normal(0, 0.03, (nfr, len(ref), 3))) % Lv
    return P, Lv


def test_first_shell_rmin_fcc_gives_cn_12():
    # FCC: nn shell = 12 atoms at a/sqrt(2) ~ 2.83; second shell = 6 at a = 4.0.
    # The first g(r) minimum sits in the gap between them, so m_from_r at that
    # radius counts exactly the 12 first-shell neighbours.
    P, Lv = _fcc(a=4.0, nc=3)
    r = first_shell_rmin(P, Lv)
    assert r is not None
    assert 2.83 < r < 4.0              # between the first and second FCC shells
    assert m_from_r(P, Lv, r) == 12    # FCC first-shell coordination


def test_first_shell_rmin_single_atom_returns_none():
    # < 2 atoms -> no pairs -> None (DIAGNOSTIC failure prints "n/a").
    Lv = np.array([10.0, 10.0, 10.0])
    P = np.zeros((3, 1, 3))
    assert first_shell_rmin(P, Lv) is None


# ---------------------------------------------------------------------------
# basic.sieve_regime  (shared exchangeability verdict, shared thresholds)
# ---------------------------------------------------------------------------

def test_sieve_regime_exchangeable_below_thresh():
    exch, ratio = basic.sieve_regime(Sa=1.0, Spool=1.001)
    assert exch and ratio < basic.SIEVE_THRESH


def test_sieve_regime_non_exchangeable_above_thresh_and_floor():
    Spool = 2.0                            # large enough that the gap clears the J floor
    Sa = Spool * (1.0 - 0.0379)
    exch, ratio = basic.sieve_regime(Sa, Spool)
    assert not exch and abs(ratio - 0.0379) < 1e-6


def test_sieve_regime_ratio_above_thresh_but_below_floor_is_exchangeable():
    # tiny absolute gap: ratio can exceed the relative gate yet stay within the
    # plug-in noise floor -> the floor keeps it exchangeable.
    Spool = 0.001
    Sa = Spool * (1.0 - 0.2)               # ratio 0.2 >> thresh, but gap ~ 0.0017 J < floor
    exch, ratio = basic.sieve_regime(Sa, Spool)
    assert ratio > basic.SIEVE_THRESH and exch


# ---------------------------------------------------------------------------
# labels.choose_spectrum_labels  (AUTO from the sieve regime; decay advisory)
# ---------------------------------------------------------------------------

class _LF:
    """Minimal LabelField stand-in carrying only mode + certificates."""

    def __init__(self, mode, decay=None):
        self.mode = mode
        self.certificates = {} if decay is None else {"decay_ratio": decay}










if __name__ == "__main__":
    import traceback

    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    n_pass = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except Exception:
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{n_pass}/{len(fns)} passed")
    raise SystemExit(0 if n_pass == len(fns) else 1)

# Tests for labels.choose_spectrum_labels were removed with that function: the
# sites-vs-atoms chooser existed only to feed the I2 spectrum, which is not
# ported.
