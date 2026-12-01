"""Fixed-label fields (the label is atom identity) and their certificates.
The reference geometry is the unwrapped, COM-corrected time-mean of the positions, averaged in
fractional space when the cell breathes (NPT). Entry point :func:`build_labels`."""
from dataclasses import dataclass, field as dc_field

import numpy as np

from . import stats as gates
from ..geometry import as_cells, cart, is_diagonal, mic, wrap

# The unit cell of fractional space: mic(f, _FRAC_CELL) is f - round(f).
_FRAC_CELL = np.eye(3)

def _static_cell(Lv, who):
    """The single (3, 3) cell of a static geometry; per-frame cells are refused (average them first)."""
    H, per_frame = as_cells(Lv)
    if per_frame:
        raise ValueError(f"{who} takes ONE cell: Lv is (3,) box lengths or a "
                         f"(3,3) cell, not per-frame cells of shape "
                         f"{np.shape(Lv)}")
    return H


@dataclass
class LabelField:
    mode: str                     # "atoms"
    field: np.ndarray             # (nfr, M) int8, -1 = vacancy
    ref: np.ndarray               # (M, 3) reference positions
    K: int
    certificates: dict = dc_field(default_factory=dict)


def reference_geometry(P, Lv):
    """(ref (N, 3) wrapped into the box, sigma (N,) per-atom RMS spread): the unwrapped, COM-removed
    time-mean positions. With per-frame cells (NPT) the mean is taken in fractional space and mapped
    back through the mean cell."""
    H, per_frame = as_cells(Lv)
    if per_frame:
        Hbar = H.mean(axis=0)
        # divide, not multiply by inv(diag): keeps orthorhombic numbers to the last bit
        F = (P / np.diagonal(H, axis1=-2, axis2=-1)[:, None, :] if is_diagonal(H)
             else P @ np.linalg.inv(H))
        f0 = F[0]
        dr = F - f0[None, :, :]
        dr = mic(dr, _FRAC_CELL)                  # minimum image, fractional
        dr -= dr.mean(axis=1, keepdims=True)      # remove per-frame COM
        ref_f = f0 + dr.mean(axis=0)
        sigma = np.sqrt((cart(dr - dr.mean(axis=0), Hbar) ** 2).sum(-1).mean(0))
        return wrap(cart(ref_f, Hbar), Hbar), sigma
    p0 = P[0]
    dr = mic(P - p0[None, :, :], H)
    dr -= dr.mean(axis=1, keepdims=True)          # remove per-frame COM
    ref = p0 + dr.mean(axis=0)
    sigma = np.sqrt(((dr - dr.mean(axis=0)) ** 2).sum(-1).mean(0))
    return wrap(ref, H), sigma


def axis_density_contrast(P, Lv, mult, bins=120):
    """(3,) min/max of the density profile along each lattice vector, folded mult[ax] times:
    near 0 deep valleys, near 1 flat (no density modulation along that axis). Lv one cell."""
    H = _static_cell(Lv, "axis_density_contrast")
    diagonal = is_diagonal(H)
    out = np.empty(3)
    X = P.reshape(-1, 3)
    Hinv = None if diagonal else np.linalg.inv(H)
    for ax in range(3):
        # diagonal: X / (Lv / mult) keeps orthorhombic numbers; triclinic: one fractional column at a time
        fr = ((X[:, ax] / (H[ax, ax] / mult[ax])) % 1.0 if diagonal
              else ((X @ Hinv[:, ax]) * mult[ax]) % 1.0)
        h = np.histogram(fr, bins=bins, range=(0.0, 1.0))[0].astype(float)
        # light smoothing so single empty bins do not fake contrast
        k = np.ones(5) / 5.0
        hs = np.convolve(np.concatenate([h[-2:], h, h[:2]]), k, "valid")
        out[ax] = hs.min() / max(hs.max(), 1e-12)
    return out










def fixed_nn_pairs(ref, Lv, n_neighbors=12):
    """Sorted unique (i, j) pairs of each atom's n_neighbors nearest in ``ref``; Lv one cell."""
    dx = mic(ref[:, None, :] - ref[None, :, :],
             _static_cell(Lv, "fixed_nn_pairs"))
    d2 = np.einsum("ijk,ijk->ij", dx, dx)
    np.fill_diagonal(d2, np.inf)
    nb = np.argsort(d2, axis=1)[:, :n_neighbors]
    ps = {(min(i, int(j)), max(i, int(j)))
          for i in range(len(ref)) for j in nb[i]}
    return np.array(sorted(ps))


def label_decay_certificate(field, pairs, K):
    """Fixed-pair I2 (nats) per quarter of the run, and decay_ratio (late / early halves);
    decay_ratio << 1 means the labels lose their correlation (exchange)."""
    nfr = len(field)
    vals = []
    for q in gates.window_quarters(nfr):
        a = field[q][:, pairs[:, 0]].ravel()
        b = field[q][:, pairs[:, 1]].ravel()
        ok = (a >= 0) & (b >= 0)
        a, b = a[ok].astype(np.int64), b[ok].astype(np.int64)
        aa = np.concatenate([a, b]); bb = np.concatenate([b, a])
        jc = np.bincount(aa * K + bb, minlength=K * K).astype(float)
        mc = np.bincount(aa, minlength=K).astype(float)
        vals.append(2 * gates.H_of(mc) - gates.H_of(jc))
    early = 0.5 * (vals[0] + vals[1])
    late = 0.5 * (vals[2] + vals[3])
    ratio = late / early if early > 1e-6 else 1.0
    return dict(i2_quarters=vals, decay_ratio=float(ratio))


def build_labels(mode, P, Ssub, Lv, K, mult=None):
    """The atoms-mode LabelField of Ssub with its certificates. Lv (3,), (3, 3), (T, 3) or (T, 3, 3);
    the static reference geometry is folded against the mean cell."""
    H, per_frame = as_cells(Lv)
    ref_atoms, sigma = reference_geometry(P, H)
    Hstat = H.mean(axis=0) if per_frame else H    # cell for the static geometry
    certs = {}
    if mult is not None:
        certs['axis_contrast'] = axis_density_contrast(P, Hstat, mult)
    if mode != "atoms":
        raise ValueError(
            f"mode must be 'atoms'; got {mode!r}. Site-mode labels were dropped "
            f"with the I2 spectrum that consumed them.")
    field, ref = Ssub, ref_atoms
    dx = mic(ref[:, None, :] - ref[None, :, :], Hstat)
    dd = np.sqrt(np.einsum("ijk,ijk->ij", dx, dx))
    np.fill_diagonal(dd, np.inf)
    certs['sigma_over_dnn'] = float(np.median(sigma) / np.median(dd.min(1)))
    certs.update(label_decay_certificate(field, fixed_nn_pairs(ref, Hstat), K))
    return LabelField(mode=mode, field=field, ref=ref, K=K,
                      certificates=certs)


