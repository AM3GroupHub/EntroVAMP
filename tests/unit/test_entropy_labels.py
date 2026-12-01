# tests/unit/test_entropy_labels.py
import numpy as np
import pytest
from entrovamp.entropy import labels as L


def _sc_lattice(n, a=3.0):
    g = np.arange(n) * a
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([x, y, z], -1).reshape(-1, 3), np.array([n * a] * 3)


def test_reference_geometry_recovers_lattice_under_com_drift():
    pos0, Lv = _sc_lattice(4)
    rng = np.random.default_rng(0)
    nfr = 200
    drift = np.cumsum(rng.normal(0, 0.05, (nfr, 1, 3)), axis=0)  # COM walk
    P = (pos0[None] + drift + rng.normal(0, 0.1, (nfr, len(pos0), 3))) % Lv
    ref, sigma = L.reference_geometry(P, Lv)
    d = ref - pos0
    d -= Lv * np.round(d / Lv)
    d -= d.mean(0)                       # global shift is gauge
    assert np.abs(d).max() < 0.1
    assert sigma.max() < 0.3             # COM drift removed from spread


def test_axis_density_contrast_flat_y():
    pos0, Lv = _sc_lattice(4)
    rng = np.random.default_rng(1)
    nfr = 200  # flat-axis min/max -> 1 only as sampling tightens; 100 is
    # underpowered (0.68 < 0.7), 200 reads 0.82 (peaked axes stay 0.0)
    P = np.tile(pos0, (nfr, 1, 1))
    P += rng.normal(0, 0.15, P.shape)
    P[:, :, 1] = rng.uniform(0, Lv[1], (nfr, len(pos0)))   # flat along y
    P %= Lv
    c = L.axis_density_contrast(P, Lv, mult=(4, 4, 4))
    assert c[0] < 0.3 and c[2] < 0.3     # peaked axes: deep valleys
    assert c[1] > 0.7                    # flat axis: no valley structure


def test_axis_density_contrast_triclinic_matches_the_full_fractional_array():
    """One streamed fractional column per axis == the old whole-array formula.

    The triclinic branch used to materialise F = frac(X, H) for the entire
    (T*N, 3) trajectory (~750 MB on a long AgI alpha run) and read a single
    column of it per axis; it now computes that column directly as
    X @ Hinv[:, ax]. Same arithmetic, a third of the peak footprint — asserted
    here against the previous expression, verbatim, on a 120-degree hexagonal
    cell (the diagonal fast path is covered by the bit-identity tests)."""
    n, nz, a0 = 5, 4, 3.0
    A = np.array([n * a0, 0.0, 0.0])
    B = np.array([-n * a0 / 2, n * a0 * np.sqrt(3) / 2, 0.0])
    C = np.array([0.0, 0.0, nz * a0])
    H = np.stack([A, B, C])
    i, j, k = (v.ravel() for v in np.meshgrid(
        np.arange(n), np.arange(n), np.arange(nz), indexing="ij"))
    site = i[:, None] * A / n + j[:, None] * B / n + k[:, None] * C / nz
    rng = np.random.default_rng(3)
    P = site[None] + rng.normal(0, 0.15, (40,) + site.shape)
    mult = (n, n, nz)

    got = L.axis_density_contrast(P, H, mult=mult)

    X = P.reshape(-1, 3)
    F = X @ np.linalg.inv(H)             # the previous full-array formula
    want = np.empty(3)
    for ax in range(3):
        fr = (F[:, ax] * mult[ax]) % 1.0
        h = np.histogram(fr, bins=120, range=(0.0, 1.0))[0].astype(float)
        kern = np.ones(5) / 5.0
        hs = np.convolve(np.concatenate([h[-2:], h, h[:2]]), kern, "valid")
        want[ax] = hs.min() / max(hs.max(), 1e-12)

    assert np.allclose(got, want, rtol=0.0, atol=1e-12)
    assert np.isfinite(got).all() and (got < 0.3).all()   # a peaked, live case


def _two_state_lattice_traj(exchange, nfr=400, seed=2):
    """Synthetic sc lattice; atoms vibrate about sites; states correlate
    with the site parity. If exchange=True, atoms swap sites midway."""
    pos0, Lv = _sc_lattice(4)
    N = len(pos0)
    rng = np.random.default_rng(seed)
    parity = (np.indices((4, 4, 4)).sum(0).reshape(-1)) % 2
    P = np.tile(pos0, (nfr, 1, 1)) + rng.normal(0, 0.15, (nfr, N, 3))
    S = np.where(rng.random((nfr, N)) < 0.9, parity[None, :],
                 1 - parity[None, :]).astype(np.int8)
    if exchange:
        perm = rng.permutation(N)
        P[nfr // 2:] = P[nfr // 2:, perm, :]
        S[nfr // 2:] = S[nfr // 2:, perm]
    return P % Lv, S, Lv, pos0


def test_label_decay_certificate_detects_exchange():
    P, S, Lv, pos0 = _two_state_lattice_traj(exchange=True)
    lf = L.build_labels("atoms", P, S, Lv, K=2, mult=(4, 4, 4))
    assert lf.certificates['decay_ratio'] < 0.5   # atom labels lose I2
    P2, S2, Lv2, _ = _two_state_lattice_traj(exchange=False)
    lf2 = L.build_labels("atoms", P2, S2, Lv2, K=2, mult=(4, 4, 4))
    assert lf2.certificates['decay_ratio'] > 0.5


def test_build_labels_rejects_sites_mode():
    """Site-mode labels were dropped with the I2 spectrum; the error must say so."""
    P = np.zeros((4, 8, 3))
    S = np.zeros((4, 8), dtype=np.int64)
    Lv = np.eye(3) * 10.0
    with pytest.raises(ValueError, match="atoms"):
        L.build_labels("sites", P, S, Lv, K=2)


def test_reference_geometry_is_invariant_to_rigid_drift():
    """A rigid drift of the whole cell is centre-of-mass motion, not structure."""
    rng = np.random.default_rng(0)
    base = rng.uniform(1.0, 9.0, size=(1, 16, 3))
    P = np.repeat(base, 40, axis=0)
    drift = np.linspace(0.0, 2.0, 40)[:, None, None] * np.array([1.0, 0.0, 0.0])
    Lv = np.eye(3) * 10.0
    ref_still, sig_still = L.reference_geometry(P, Lv)
    ref_drift, sig_drift = L.reference_geometry(P + drift, Lv)
    assert np.allclose(ref_still, ref_drift, atol=1e-8)
    assert np.allclose(sig_still, sig_drift, atol=1e-10)
    assert np.all(sig_still < 1e-9)          # a static crystal has no spread
