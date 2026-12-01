"""S_loc = (1/N) sum_i H(s_i | identity_i, cv_i): each atom's state conditioned on its identity and the
count vector cv_i of its m nearest same-type neighbours' states (site-free, no site catalog, no hysteresis).
Entry point :func:`s_loc_sitefree`; entropies in nats. Per-atom conditioning gives S_loc <= S_atom."""
import logging

import numpy as np

from . import stats as gates
from ..geometry import as_cells, mic, mic_frac, min_width

log = logging.getLogger(__name__)

# Run-collapsed missing mass above which S_loc at that m is flagged ``gated_out`` (the value is still quoted).
MM_GATE = 0.01


# Fixed m grid of the S_loc information table (``m_scan`` in entropy.pipeline).
SLOC_SCAN_GRID = (2, 4, 6, 8, 10, 12, 16, 24, 32, 48)


def sloc_scan_grid(N):
    """The fixed SLOC_SCAN_GRID clipped to [1, N-1] (N = #same-type atoms)."""
    return [m for m in SLOC_SCAN_GRID if 1 <= m <= N - 1]


def m_from_r(pos, Lv, r, n_frames=40):
    """Mean number of same-type neighbours within r over up to n_frames frames, floored to an int.
    pos (T, N, 3) of one element; Lv (3,), (3, 3), (T, 3) or (T, 3, 3), triclinic included."""
    H, per_frame = as_cells(Lv)
    pos = np.asarray(pos, float)
    T = pos.shape[0]
    idx = np.unique(np.linspace(0, T - 1, min(T, n_frames)).astype(int))
    tot = 0.0
    for t in idx:
        d = pos[t][:, None, :] - pos[t][None, :, :]
        d = mic(d, H[t] if per_frame else H)
        dd = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        np.fill_diagonal(dd, np.inf)
        tot += float(((dd > 0) & (dd <= r)).sum(1).mean())
    return int(np.floor(tot / len(idx)))


def first_shell_rmin(pos, Lv, n_frames=30, bin_width=0.15):
    """First minimum (A) of the smoothed same-type g(r) past its global-max peak, or None.
    Diagnostic only; the histogram runs to min_width(H)/2, where the minimum image is exact."""
    H, per_frame = as_cells(Lv)
    P = np.asarray(pos, float)
    T = P.shape[0]
    N = P.shape[1] if P.ndim == 3 else 0
    if T == 0 or N < 2:
        return None
    rmax = float(np.min(min_width(H))) / 2.0
    if not np.isfinite(rmax) or rmax <= 0:
        return None
    idx = np.unique(np.linspace(0, T - 1, min(T, int(n_frames))).astype(int))
    nb = max(4, int(round(rmax / bin_width)))
    edges = np.linspace(0.0, rmax, nb + 1)
    hist = np.zeros(nb, dtype=np.float64)
    iu = np.triu_indices(N, k=1)
    for t in idx:
        d = P[t][:, None, :] - P[t][None, :, :]
        d = mic(d, H[t] if per_frame else H)
        dd = np.sqrt(np.einsum("ijk,ijk->ij", d, d))[iu]
        dd = dd[(dd > 1e-9) & (dd < rmax)]
        if dd.size:
            hist += np.histogram(dd, bins=edges)[0]
    if hist.sum() <= 0:
        return None
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell = centers ** 2                       # ideal-gas shell weight
    gr = np.divide(hist, shell, out=np.zeros_like(hist), where=shell > 0)
    sm = np.convolve(gr, np.ones(3) / 3.0, mode="same")
    peak = int(np.argmax(sm))
    for i in range(peak + 1, nb - 1):
        if sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1]:
            return float(centers[i])
    return None


def _joint_H_mm(joint, KK, K):
    """(H(joint) - H(env), run-collapsed missing mass) for joint = (i*K + s)*KK + cv-code, env = i*KK + cv-code.
    The identity i in the code makes the pooled value the per-atom mean (1/N) sum_i H(s_i | cv_i)."""
    env = (joint // KK // K) * KK + (joint % KK)
    _, cj = np.unique(joint.ravel(), return_counts=True)
    _, ce = np.unique(env.ravel(), return_counts=True)
    H = gates.H_of(cj) - gates.H_of(ce)
    mm = gates.good_turing_mm_runs(joint)
    return float(H), float(mm)


def s_loc_sitefree(pos, states, Lv, K, m, m_grid=None, stride=1,
                   device=None):
    """Per-atom S_loc (nats) at m and on the grid m_grid (default {2, 4, m, 1.5m, 2m}).

    pos (T, N, 3) same-type coordinates; states (T, N) argmax states; Lv (3,), (3, 3), (T, 3) or
    (T, 3, 3), triclinic included, per frame under NPT. device "cuda" scans on the GPU
    (entropy.sloc_gpu), "auto" falls back to the CPU, None or "cpu" is the numpy loop.
    Returns S_loc_nats, m_used, mm (missing mass), scan [(m, H, mm)], dropped m values and
    r_scan_max, the largest neighbour distance used (warned when beyond min_width/2).
    """
    H, per_frame = as_cells(Lv)
    P = np.asarray(pos, float)[::stride]
    S = np.asarray(states)[::stride].astype(np.int64)
    T, N = S.shape
    # per-frame cells are subsampled with the frames
    if per_frame:
        H = H[::stride]
        if len(H) != T:
            raise ValueError(f'per-frame Lv has {len(H)} frames, positions have {T}')
        # a cell constant to the last bit is one cell (NVT runs store (T, 3, 3) boxes)
        if len(H) and np.all(H == H[0]):
            H, per_frame = H[0], False
    Hinv = np.linalg.inv(H)
    if m_grid is None:
        m_grid = sorted({2, 4, int(m), int(round(1.5 * m)), int(2 * m)})
    grid = [mm for mm in m_grid if 1 <= mm <= N - 1]
    mp = int(m)
    if 1 <= mp <= N - 1 and mp not in grid:
        grid = sorted(set(grid) | {mp})
    packs, joints, dropped = {}, {}, []
    survivors = []
    for mm in grid:
        base = mm + 1                             # each n_k in [0, mm]
        if N * K * (mm + 1) ** K >= 2 ** 63:      # int64 packing guard
            # an m whose joint code would overflow is dropped and reported, not fatal
            dropped.append(int(mm))
            continue
        KK = base ** K
        powers = base ** np.arange(K, dtype=np.int64)
        packs[mm] = (KK, powers)
        joints[mm] = np.empty((T, N), dtype=np.int64)
        survivors.append(mm)
    grid = survivors
    ar = np.arange(N)
    col = ar.astype(np.int64)                      # atom identity, prepended below
    m_max = max(grid) if grid else 0
    r2_scan_max = 0.0
    use_gpu = False
    if device in ("cuda", "auto"):
        from . import sloc_gpu
        use_gpu = sloc_gpu.available()
        if not use_gpu and device == "cuda":
            raise RuntimeError(
                "device='cuda' but torch reports no CUDA device; pass device='auto' "
                "to fall back to the CPU scan instead of failing")
    if use_gpu:
        from . import sloc_gpu
        joints, r2_scan_max = sloc_gpu.s_loc_joints_gpu(P, S, H, K, grid)
        T_cpu = 0
    else:
        T_cpu = T

    for t in range(T_cpu):                        # one distance matrix per frame, for every m
        Ht, Hti = (H[t], Hinv[t]) if per_frame else (H, Hinv)
        d = P[t][:, None, :] - P[t][None, :, :]
        d = mic_frac(d, Ht, Hti)
        dd = np.einsum("ijk,ijk->ij", d, d)
        dd[ar, ar] = np.inf
        if m_max:
            kth = np.partition(dd, m_max - 1, axis=1)[:, m_max - 1]   # the m_max-th neighbour
            r2_scan_max = max(r2_scan_max, float(kth.max()))
        st = S[t]
        # one partition to the largest m, then sorted: every m of the grid is a prefix
        nn_all = np.argpartition(dd, m_max, axis=1)[:, :m_max]
        order = np.argsort(np.take_along_axis(dd, nn_all, axis=1), axis=1)
        nn_sorted = np.take_along_axis(nn_all, order, axis=1)    # (N, m_max)
        nb_all = st[nn_sorted]                                   # (N, m_max)
        for mm in grid:
            KK, powers = packs[mm]
            nb = nb_all[:, :mm]                                # (N, mm) states
            cv = np.zeros((N, K), dtype=np.int64)
            for k in range(K):
                cv[:, k] = (nb == k).sum(1)
            joints[mm][t] = (col * K + st) * KK + cv @ powers   # (i*K + s)*KK + cv-code
    scan, results = [], {}
    for mm in grid:
        KK, _ = packs[mm]
        h, mmiss = _joint_H_mm(joints[mm], KK, K)
        scan.append((int(mm), h, mmiss))
        results[int(mm)] = (h, mmiss)
    Hm, mm_m = results.get(mp, (float("nan"), float("nan")))   # m outside [1, N-1]: NaN
    # past min_width(H)/2 the fractional round-trip may not return the nearest image
    certified = bool(m_max) and T > 0
    r_scan_max = float(np.sqrt(r2_scan_max)) if certified else float("nan")
    r_safe = float(np.min(min_width(H))) / 2.0
    if certified and r_scan_max > r_safe:
        log.warning(
            "s_loc_sitefree: the m-scan reaches r_scan_max = %.4f A (m_max = %d), "
            "beyond the exact minimum-image radius min_width/2 = %.4f A "
            "(per-frame minimum); neighbour ranking past that radius is not "
            "guaranteed to be the nearest image.", r_scan_max, m_max, r_safe)
    return dict(S_loc_nats=Hm, m_used=int(m), mm=mm_m, scan=scan,
                dropped=dropped, r_scan_max=r_scan_max)
