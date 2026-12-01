"""Triclinic minimum image in the estimators (see entropy/mic.py).

Two kinds of number are asserted here:

  · EXACT equality against the legacy orthorhombic call. Every converted entry
    point must accept a ``(3,3)`` cell and return, bit for bit, what it returned
    for the ``(3,)`` box lengths — the routing may not move a published number.
  · PHYSICAL invariance. The same crystal placed in a 120-degree hexagonal cell
    and in its orthohexagonal supercell (a x a*sqrt3, two copies of the
    hexagonal cell) is the same infinite crystal, so S_loc must agree. The
    legacy per-axis minimum image applied to the hexagonal cell's box LENGTHS
    does not reproduce it — that difference is asserted too, so the invariance
    test is known to have teeth.
"""
import logging

import numpy as np

from entrovamp.entropy import labels as L
from entrovamp.entropy.conditional import (
    first_shell_rmin, m_from_r, s_loc_sitefree,
)
from entrovamp.geometry import frac, is_diagonal, min_width, wrap

R_GAS = 8.314462618          # J/(K mol); the estimators return nats


# --------------------------------------------------------------------------
# synthetic systems
# --------------------------------------------------------------------------
def _cubic_traj(n=4, a=3.0, T=200, K=3, jitter=0.05, seed=0):
    """sc lattice, N = n^3 atoms, persistent per-atom states.

    state(t, i) = (tau_i + shift_t) % K with tau fixed in time: the neighbour
    count vector identifies the frame's shift (and so the centre's state)
    exactly when the neighbourhood is NOT invariant under a cyclic relabelling,
    which makes S_loc a sharp function of WHICH atoms are the m nearest.
    """
    g = np.arange(n) * a
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    site = np.stack([x, y, z], -1).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    pos = site[None] + rng.normal(0, jitter, (T, len(site), 3))
    tau = rng.integers(0, K, len(site))
    shift = rng.integers(0, K, T)
    states = (tau[None, :] + shift[:, None]) % K
    return pos, states, np.array([n * a] * 3, float)


def _hex_and_orthohexagonal(n=6, nz=6, a0=3.0, c0=4.0, T=120, seed=1,
                            frozen=0.1, thermal=0.0):
    """One triangular lattice (spacing a0, stacked along z), two boxes.

    Hexagonal box: rows a=(n*a0,0,0), b=n*a0*(-1/2, sqrt3/2, 0), c=(0,0,nz*c0),
    holding n*n*nz atoms at the lattice sites. Orthohexagonal supercell:
    rows a, a+2b = (0, n*a0*sqrt3, 0), c — twice the volume, so it holds the
    same atoms PLUS the copy translated by b, with the states repeated. The two
    boxes therefore describe the identical infinite crystal.

    tau = row index % 3: a site's six in-plane neighbours are two from its own
    row and two from each adjacent row, so tau is spatially structured across
    the b boundary — the boundary the per-axis minimum image gets wrong. Which
    three of those six are the NEAREST is decided by ``frozen``, a displacement
    field drawn once and held for the whole trajectory: with a frozen geometry
    each atom's count vector is a deterministic function of the frame's global
    state shift, so S_loc reads the geometry rather than the noise. ``thermal``
    adds independent per-frame displacement on top (for reference_geometry,
    which measures exactly that spread).
    """
    A = np.array([n * a0, 0.0, 0.0])
    B = np.array([-n * a0 / 2, n * a0 * np.sqrt(3) / 2, 0.0])
    C = np.array([0.0, 0.0, nz * c0])
    H_hex = np.stack([A, B, C])
    H_orth = np.stack([A, A + 2 * B, C])
    i, j, k = (v.ravel() for v in np.meshgrid(
        np.arange(n), np.arange(n), np.arange(nz), indexing="ij"))
    site = i[:, None] * A / n + j[:, None] * B / n + k[:, None] * C / nz
    rng = np.random.default_rng(seed)
    if frozen:
        site = site + rng.normal(0, frozen, site.shape)
    pos = np.broadcast_to(site, (T,) + site.shape).copy()
    if thermal:
        pos += rng.normal(0, thermal, pos.shape)
    shift = rng.integers(0, 3, T)
    st = ((j % 3)[None, :] + shift[:, None]) % 3
    P_hex = wrap(pos, H_hex)
    P_orth = wrap(np.concatenate([pos, pos + B], axis=1), H_orth)
    return (P_hex, st, H_hex), (P_orth, np.concatenate([st, st], axis=1), H_orth)


# --------------------------------------------------------------------------
# 1. s_loc_sitefree
# --------------------------------------------------------------------------
def test_s_loc_sitefree_cell_matrix_is_bit_identical_to_box_lengths():
    """(3,3) diagonal cell == (3,) lengths, exactly, on a real trajectory."""
    pos, states, Lv = _cubic_traj()
    a = s_loc_sitefree(pos, states, Lv, K=3, m=6)
    b = s_loc_sitefree(pos, states, np.diag(Lv), K=3, m=6)
    assert a["S_loc_nats"] == b["S_loc_nats"]
    assert a["scan"] == b["scan"]
    assert 0.0 < a["S_loc_nats"] < np.log(3)      # a live, unsaturated value


def test_s_loc_sitefree_hexagonal_matches_orthohexagonal_supercell():
    """Same crystal, two boxes, one S_loc — and the per-axis MIC misses it."""
    (P_hex, s_hex, H_hex), (P_orth, s_orth, H_orth) = _hex_and_orthohexagonal()
    assert not is_diagonal(H_hex) and is_diagonal(H_orth)
    assert P_orth.shape[1] == 2 * P_hex.shape[1]

    hexv = s_loc_sitefree(P_hex, s_hex, H_hex, K=3, m=3)["S_loc_nats"] * R_GAS
    orth = s_loc_sitefree(P_orth, s_orth, H_orth, K=3, m=3)["S_loc_nats"] * R_GAS
    # legacy per-axis MIC on the hexagonal cell's box lengths (the tilt dropped)
    legacy = s_loc_sitefree(P_hex, s_hex, np.diag(H_hex), K=3,
                            m=3)["S_loc_nats"] * R_GAS

    # the same tilted cell handed over per frame (mic_frac's stacked inverse)
    per_frame = s_loc_sitefree(P_hex, s_hex, np.repeat(H_hex[None], len(P_hex), 0),
                               K=3, m=3)["S_loc_nats"] * R_GAS

    assert abs(hexv - orth) < 2e-2                # J/(K mol)
    assert abs(per_frame - hexv) < 1e-9
    assert abs(legacy - orth) > 0.1               # J/(K mol): the test has teeth
    assert 0.1 * R_GAS * np.log(3) < orth < 0.9 * R_GAS * np.log(3)


def test_s_loc_sitefree_reports_the_scan_radius_inside_min_width_half():
    """r_scan_max certifies the m-scan against the exact-minimum-image radius.

    The fractional round-trip returns THE nearest image only inside
    min_width(H)/2; past it the neighbour RANKING can be wrong, so the scan's
    largest k-th neighbour distance is the number that has to be checked. On
    the hexagonal fixture the scan sits far inside it, and no warning fires."""
    (P_hex, s_hex, H_hex), _ = _hex_and_orthohexagonal()
    out = s_loc_sitefree(P_hex, s_hex, H_hex, K=3, m=3)
    r = out["r_scan_max"]
    assert np.isfinite(r) and r > 0.0
    assert r < min_width(H_hex) / 2.0

    # the same certificate under the per-frame (T,3,3) path
    per_frame = s_loc_sitefree(P_hex, s_hex,
                               np.repeat(H_hex[None], len(P_hex), 0), K=3, m=3)
    assert per_frame["r_scan_max"] == r


def test_s_loc_sitefree_warns_when_the_m_scan_leaves_the_exact_mic_radius(caplog):
    """A large m on a small box: r_scan_max > min_width/2 and a warning fires."""
    rng = np.random.default_rng(4)
    Lbox = 4.0
    H = np.diag([Lbox] * 3)
    pos = rng.uniform(0.0, Lbox, (5, 8, 3))
    states = rng.integers(0, 2, (5, 8))
    with caplog.at_level(logging.WARNING,
                         logger="entrovamp.entropy.conditional"):
        out = s_loc_sitefree(pos, states, H, K=2, m=7, m_grid=[7])
    assert out["r_scan_max"] > min_width(H) / 2.0
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(msgs) == 1                       # once per call, not per frame
    assert "r_scan_max" in msgs[0] and "min_width/2" in msgs[0]


# --------------------------------------------------------------------------
# 2. reference_geometry
# --------------------------------------------------------------------------
def test_reference_geometry_per_frame_cells_match_per_frame_lengths():
    """(T,3,3) diagonal cells == (T,3) lengths, exactly, under a breathing box."""
    pos, _, Lv = _cubic_traj(T=80)
    breathe = 1.0 + 0.01 * np.sin(np.linspace(0, 3.0, len(pos)))
    Lt = Lv[None, :] * breathe[:, None]                       # (T,3)
    P = pos * breathe[:, None, None]                          # fixed fractions
    ref_a, sig_a = L.reference_geometry(P, Lt)
    Ht = np.zeros((len(Lt), 3, 3))
    Ht[:, [0, 1, 2], [0, 1, 2]] = Lt
    ref_b, sig_b = L.reference_geometry(P, Ht)
    assert np.array_equal(ref_a, ref_b)
    assert np.array_equal(sig_a, sig_b)
    assert sig_a.max() < 0.3


def test_reference_geometry_hexagonal_cell_stays_inside_the_cell():
    """Tilted cell: ref lands in [0,1) fractional and sigma tracks the jitter."""
    (P_hex, _, H_hex), _ = _hex_and_orthohexagonal(frozen=0.0, thermal=0.1)
    ref, sigma = L.reference_geometry(P_hex, H_hex)
    f = frac(ref, H_hex)
    assert f.min() > -1e-9 and f.max() < 1.0
    assert sigma.max() < 0.3                       # 0.1 A jitter, COM removed

    # the per-frame path on the SAME (constant) cell is algebraically identical
    ref_t, sigma_t = L.reference_geometry(P_hex, np.repeat(H_hex[None], len(P_hex), 0))
    assert np.abs(ref_t - ref).max() < 1e-9
    assert np.abs(sigma_t - sigma).max() < 1e-9


# --------------------------------------------------------------------------
# 3. every other converted site: a (3,3) cell must change nothing
# --------------------------------------------------------------------------
