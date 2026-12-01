"""Minimum-image and wrapping helpers for orthorhombic and triclinic cells.

Cell convention for the whole package: the rows of ``H`` are the lattice vectors (LAMMPS's
lower-triangular cell), ``x = f @ H``. The triclinic minimum image is exact for
``|d| < min_width(H)/2``; callers with a larger cutoff check :func:`min_width`. Diagonal cells
take a per-axis fast path, bit-for-bit ``d - Lv*round(d/Lv)`` and ``x - Lv*floor(x/Lv)``.
"""
import numpy as np

_DIAG = np.arange(3)


def as_cells(Lv):
    """``(H, per_frame)`` from ``(3,)`` or ``(T,3)`` lengths or ``(3,3)`` or ``(T,3,3)`` cells;
    a ``(3,3)`` input is always one cell, never three frames of lengths."""
    A = np.asarray(Lv, float)
    if A.ndim == 1 and A.shape[0] == 3:
        return np.diag(A), False
    if A.ndim == 2 and A.shape == (3, 3):
        return A, False
    if A.ndim == 2 and A.shape[1] == 3:
        H = np.zeros((A.shape[0], 3, 3))
        H[:, _DIAG, _DIAG] = A
        return H, True
    if A.ndim == 3 and A.shape[1:] == (3, 3):
        return A, True
    raise ValueError(
        f"box spec of shape {A.shape}: expected (3,), (T,3), (3,3) or (T,3,3)")


def is_diagonal(H, rtol=0.0):
    """True if every off-diagonal element is exactly 0 (all frames, if stacked); ``rtol > 0``
    relaxes that to ``|off| <= rtol * max|diagonal|``."""
    A = np.asarray(H, float)
    if A.ndim == 2:
        A = A[None]
    off = A.copy()
    off[:, _DIAG, _DIAG] = 0.0
    if rtol <= 0.0:
        return bool(np.all(off == 0.0))
    scale = np.abs(A[:, _DIAG, _DIAG]).max()
    return bool(np.all(np.abs(off) <= rtol * scale))


def min_width(H):
    """Minimum perpendicular width ``V / max_i |a_j x a_k|``, scalar or ``(T,)``; the largest
    safe neighbour cutoff is half of it. Exactly ``min(Lv)`` for a diagonal cell."""
    A = np.asarray(H, float)
    single = A.ndim == 2
    if single:
        A = A[None]
    if is_diagonal(A):
        w = np.abs(A[:, _DIAG, _DIAG]).min(axis=1)
        return float(w[0]) if single else w
    V = np.abs(np.linalg.det(A))
    areas = np.stack([np.linalg.norm(np.cross(A[:, 1], A[:, 2]), axis=-1),
                      np.linalg.norm(np.cross(A[:, 2], A[:, 0]), axis=-1),
                      np.linalg.norm(np.cross(A[:, 0], A[:, 1]), axis=-1)])
    w = V / areas.max(axis=0)
    return float(w[0]) if single else w


def frac(x, H):
    """Cartesian -> fractional, ``f = x @ inv(H)``; one diagonal ``(3,3)`` cell gives ``x / Lv``
    bit-for-bit, a stacked ``(T,3,3)`` ``H`` takes no such fast path."""
    x = np.asarray(x, float)
    H = np.asarray(H, float)
    if H.ndim == 2 and is_diagonal(H):
        return x / np.diag(H)
    return x @ np.linalg.inv(H)


def cart(f, H):
    """Fractional -> Cartesian, ``x = f @ H``; one diagonal cell takes ``f * Lv`` (same bits,
    no BLAS call)."""
    f = np.asarray(f, float)
    H = np.asarray(H, float)
    if H.ndim == 2 and is_diagonal(H):
        return f * np.diag(H)
    return f @ H


def mic_frac(d, H, Hinv):
    """:func:`mic` with a precomputed ``Hinv = inv(H)``, for loops over frames."""
    H = np.asarray(H, float)
    if H.ndim != 2:
        raise ValueError(
            f"H of shape {H.shape}: mic_frac() takes ONE (3,3) cell; for "
            "per-frame boxes pass the cell of that frame, e.g. H[t]")
    if is_diagonal(H):
        return _diag_mic(d, np.diag(H))
    f = np.asarray(d, float) @ np.asarray(Hinv, float)
    f -= np.round(f)
    return f @ H


def mic(d, H):
    """Minimum-image displacement(s): ``d`` (...,3) Cartesian, ``H`` the (3,3) cell of that
    frame."""
    H = np.asarray(H, float)
    if H.ndim != 2:
        raise ValueError(
            f"H of shape {H.shape}: mic() takes ONE (3,3) cell; for "
            "per-frame boxes pass the cell of that frame, e.g. H[t]")
    if is_diagonal(H):
        return _diag_mic(d, np.diag(H))
    return mic_frac(d, H, np.linalg.inv(H))


def wrap(x, H):
    """Wrap positions into the cell: ``f = x @ inv(H); f -= floor(f); f @ H``."""
    H = np.asarray(H, float)
    if H.ndim != 2:
        raise ValueError(
            f"H of shape {H.shape}: wrap() takes ONE (3,3) cell; for "
            "per-frame boxes pass the cell of that frame, e.g. H[t]")
    x = np.asarray(x, float)
    if is_diagonal(H):
        Lv = np.diag(H)
        return x - Lv * np.floor(x / Lv)
    f = x @ np.linalg.inv(H)
    f -= np.floor(f)
    return f @ H


def _diag_mic(d, Lv):
    """The per-axis minimum image of a diagonal cell."""
    d = np.asarray(d, float)
    return d - Lv * np.round(d / Lv)
