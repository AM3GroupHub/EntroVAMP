import numpy as np
import pytest

from entrovamp.geometry import (
    as_cells, is_diagonal, min_width, mic, mic_frac, wrap, frac, cart,
)


def test_diagonal_fast_path_is_bit_for_bit_legacy():
    """An orthorhombic cell must reproduce the per-axis formulas the entropy
    library used before triclinic support, to the last bit — otherwise routing
    the estimators through mic()/wrap() would move existing numbers."""
    rng = np.random.default_rng(0)
    Lv = np.array([26.1, 24.8, 18.6])
    d = rng.uniform(-3 * Lv, 3 * Lv, (1000, 3))
    assert np.array_equal(mic(d, np.diag(Lv)), d - Lv * np.round(d / Lv))

    x = rng.uniform(-2 * Lv, 3 * Lv, (1000, 3))
    assert np.array_equal(wrap(x, np.diag(Lv)), x - Lv * np.floor(x / Lv))


def test_diagonal_fast_paths_of_frac_and_min_width_are_exact():
    """frac() and min_width() carry the same bit-for-bit promise as mic()/wrap().

    The estimators divide by the box lengths (labels.site_catalog) and cap a
    radius at min(Lv)/2 (conditional.first_shell_rmin, twobody.two_body_mie);
    routing those through mic.py may not move a histogram edge, and neither
    ``x @ inv(diag(Lv))`` (multiplies by 1/Lv) nor ``V / max area`` reproduces
    the legacy value exactly."""
    rng = np.random.default_rng(3)
    Lv = np.array([26.1, 24.8, 18.6])
    x = rng.uniform(-2 * Lv, 3 * Lv, (1000, 3))
    assert np.array_equal(frac(x, np.diag(Lv)), x / Lv)
    assert not np.array_equal(x @ np.linalg.inv(np.diag(Lv)), x / Lv)

    assert min_width(np.diag(Lv)) == 18.6 == Lv.min()
    stack = np.stack([np.diag(Lv), np.diag(Lv * 0.5)])
    assert np.array_equal(min_width(stack), np.array([18.6, 9.3]))


def _hex_cell(a=28.18, c=23.08):
    """120 degree hexagonal cell, rows = lattice vectors."""
    return np.array([[a, 0.0, 0.0],
                     [-a / 2, a * np.sqrt(3) / 2, 0.0],
                     [0.0, 0.0, c]])


def test_hexagonal_lattice_translation_reduces_but_per_axis_does_not():
    """One lattice translation plus 1 A must come back as 1 A. The per-axis
    formula on the box lengths cannot do this: the tilt means a/2 of the b
    translation is left behind."""
    a, c = 28.18, 23.08
    H = _hex_cell(a, c)
    x1 = np.array([0.1, 0.1, 0.0])
    x2 = x1 + H[0] + H[1] + np.array([1.0, 0.0, 0.0])
    d = x2 - x1

    got = mic(d, H)
    assert abs(np.linalg.norm(got) - 1.0) < 1e-10
    assert np.linalg.norm(got - np.array([1.0, 0.0, 0.0])) < 1e-10

    Lv = np.diag(H)
    per_axis = d - Lv * np.round(d / Lv)
    assert np.linalg.norm(per_axis) > 5.0


def test_min_width_hexagonal_and_diagonal():
    """w_min = V / max_i |a_j x a_k|. For the hexagonal cell the two lateral
    perpendicular widths are a*sqrt(3)/2 and the third is c; c = 23.08 is the
    smaller of the two here, so w_min = c. (a*sqrt(3)/2, the smaller lateral width, is the
    tempting answer; both widths are asserted below so the arithmetic is on the record
    either way.)"""
    a, c = 28.18, 23.08
    H = _hex_cell(a, c)
    V = abs(np.linalg.det(H))
    w_a = V / np.linalg.norm(np.cross(H[1], H[2]))
    w_b = V / np.linalg.norm(np.cross(H[2], H[0]))
    w_c = V / np.linalg.norm(np.cross(H[0], H[1]))
    assert abs(w_b - a * np.sqrt(3) / 2) < 1e-9      # b-perpendicular width
    assert abs(w_a - a * np.sqrt(3) / 2) < 1e-9
    assert abs(w_c - c) < 1e-9
    assert abs(min_width(H) - min(a * np.sqrt(3) / 2, c)) < 1e-9
    assert abs(min_width(H) - c) < 1e-9

    Lv = np.array([26.1, 24.8, 18.6])
    assert abs(min_width(np.diag(Lv)) - Lv.min()) < 1e-9

    stack = np.stack([H, np.diag(Lv)])
    w = min_width(stack)
    assert w.shape == (2,)
    assert abs(w[0] - c) < 1e-9 and abs(w[1] - Lv.min()) < 1e-9


def test_as_cells_shapes_and_errors():
    """Every legacy box spec must still be accepted, and lengths must become
    diagonal cells."""
    Lv = np.array([26.1, 24.8, 18.6])

    H, per_frame = as_cells(Lv)
    assert H.shape == (3, 3) and per_frame is False
    assert np.array_equal(H, np.diag(Lv))

    Lt = np.stack([Lv, Lv * 1.01, Lv * 0.99, Lv * 1.02])   # (T,3) per-frame lengths
    H, per_frame = as_cells(Lt)
    assert H.shape == (4, 3, 3) and per_frame is True
    assert np.array_equal(H[1], np.diag(Lv * 1.01))
    assert float(H[0, 0, 1]) == 0.0

    # documented tie-break: a (3,3) input is ONE cell, never 3 frames of lengths
    H, per_frame = as_cells(np.stack([Lv, Lv * 1.01, Lv * 0.99]))
    assert H.shape == (3, 3) and per_frame is False
    assert float(H[0, 1]) == Lv[1]

    Hx = _hex_cell()
    H, per_frame = as_cells(Hx)
    assert H.shape == (3, 3) and per_frame is False
    assert np.array_equal(H, Hx)

    Hs = np.stack([Hx, Hx * 1.02])
    H, per_frame = as_cells(Hs)
    assert H.shape == (2, 3, 3) and per_frame is True
    assert np.array_equal(H, Hs)

    assert is_diagonal(np.diag(Lv)) is True
    assert is_diagonal(Hx) is False
    assert is_diagonal(np.stack([np.diag(Lv), np.diag(Lv * 1.01)])) is True

    for bad in (np.zeros(4), np.zeros((5, 2)), np.zeros((2, 3, 4)), np.zeros((2, 2, 3, 3))):
        with pytest.raises(ValueError):
            as_cells(bad)


def test_randomised_mic_recovers_displacements_in_tilted_cell():
    """Inside the validity radius w_min/2 the fractional round-trip is exact:
    adding any integer lattice translation must be undone."""
    rng = np.random.default_rng(7)
    L = np.array([26.1, 24.8, 18.6])
    H = np.diag(L).astype(float)
    H[1, 0] = 0.3 * L[0]            # xy
    H[2, 0] = -0.22 * L[0]          # xz
    H[2, 1] = 0.17 * L[1]           # yz
    assert not is_diagonal(H)

    w = min_width(H)
    n = 2000
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = rng.uniform(0.0, 0.49 * w, (n, 1))
    d = u * r
    assert np.linalg.norm(d, axis=1).max() < w / 2

    shift = rng.integers(-2, 3, (n, 3)).astype(float)
    got = mic(d + shift @ H, H)
    assert np.abs(got - d).max() < 1e-9

    # frac/cart round-trip, and wrap lands every position inside the cell
    f = frac(d, H)
    assert np.abs(cart(f, H) - d).max() < 1e-9
    xw = wrap(d + shift @ H, H)
    fw = frac(xw, H)
    assert fw.min() > -1e-12 and fw.max() < 1.0 + 1e-12


def test_stacked_cells_are_rejected_by_the_mic_entry_points():
    """`as_cells` and `min_width` accept (T,3,3), so a caller can easily hand a
    stack to mic()/wrap() by mistake. A stacked TRICLINIC cell would otherwise
    broadcast into a wrong answer of plausible shape instead of failing."""
    Hs, per_frame = as_cells(np.stack([_hex_cell(), _hex_cell(28.0, 23.0)]))
    assert Hs.shape == (2, 3, 3) and per_frame is True
    d = np.array([15.09, 24.4, 0.0])

    for fn in (lambda: mic(d, Hs),
               lambda: mic_frac(d, Hs, np.linalg.inv(Hs[0])),
               lambda: wrap(d, Hs)):
        with pytest.raises(ValueError):
            fn()

    # stacked diagonal cells too (these used to raise from inside np.diag)
    Ds, _ = as_cells(np.stack([[26.1, 24.8, 18.6], [26.0, 24.7, 18.5],
                               [26.2, 24.9, 18.7], [26.3, 25.0, 18.8]]))
    assert Ds.shape == (4, 3, 3)
    for fn in (lambda: mic(d, Ds),
               lambda: mic_frac(d, Ds, np.linalg.inv(Ds[0])),
               lambda: wrap(d, Ds)):
        with pytest.raises(ValueError):
            fn()

    # the per-frame cell itself still works, and is the documented way in
    assert abs(np.linalg.norm(mic(Hs[0][0] + Hs[0][1] + np.array([1.0, 0, 0]),
                                  Hs[0])) - 1.0) < 1e-10
