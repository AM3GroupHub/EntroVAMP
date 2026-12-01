"""Statistical primitives: plug-in entropy, Good-Turing missing mass, Miller-Madow, window splits,
pooled conditional entropy, state decorrelation time. All entropies in nats."""
import numpy as np


def H_of(counts):
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log(p)))


def good_turing_mm(counts):
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    return float(np.sum(counts == 1) / tot)


def good_turing_mm_runs(joint_2d, ok_2d=None):
    """Good-Turing missing mass of (T, N) joint codes, each run of an unchanged code in one atom's
    column counted once (so a dwell is one observation; two atoms sharing a code stay two).
    ``ok_2d`` (T, N) bool drops the False entries."""
    j = np.asarray(joint_2d)
    first = np.ones(j.shape, dtype=bool)
    first[1:] = j[1:] != j[:-1]          # keep only the first frame of each run
    if ok_2d is not None:
        first &= np.asarray(ok_2d, dtype=bool)
    sel = j[first]
    if sel.size == 0:
        return 0.0
    _, counts = np.unique(sel, return_counts=True)
    return good_turing_mm(counts)


def miller_madow_H(counts):
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    support = float(np.sum(counts > 0))
    return H_of(counts) + (support - 1.0) / (2.0 * tot)


def window_halves(nfr):
    idx = np.arange(nfr)
    return idx[: nfr // 2], idx[nfr // 2:]


def window_quarters(nfr):
    return [q for q in np.array_split(np.arange(nfr), 4)]


def cond_H(env, s0, mask):
    """(H(s0 | env) in nats, Good-Turing missing mass of the joint), pooled over the ``mask`` samples;
    env any 1-D int codes, s0 1-D int in {0..15}."""
    e = np.asarray(env)[mask]
    s = np.asarray(s0)[mask]
    _, e = np.unique(e, return_inverse=True)
    joint = e.astype(np.int64) * 16 + s
    cj = np.bincount(joint).astype(np.float64)
    ce = np.bincount(e).astype(np.float64)
    return H_of(cj) - H_of(ce), good_turing_mm(cj)


def tau_state_frames(field, max_lag=2000, n_sample=64, seed=0):
    """State decorrelation time in frames: the first lag at which P(s_t = s_{t+lag}) - sum_k p_k^2
    falls below 1/e of its lag-1 value; vacancies (-1) excluded."""
    field = np.asarray(field)
    nfr, M = field.shape
    rng = np.random.default_rng(seed)
    cols = rng.choice(M, size=min(n_sample, M), replace=False)
    sub = field[:, cols]

    def excess(lag):
        a, b = sub[:-lag], sub[lag:]
        ok = (a >= 0) & (b >= 0)
        if ok.sum() == 0:
            return 0.0
        same = float((a[ok] == b[ok]).mean())
        vals = sub[sub >= 0]
        p = np.bincount(vals.ravel()).astype(float)
        p /= max(p.sum(), 1.0)
        return same - float(np.sum(p * p))

    base = excess(1)
    if base <= 0:
        return 1.0
    lag, target = 1, base / np.e
    while lag < min(max_lag, nfr - 1):
        lag = min(int(lag * 1.5) + 1, nfr - 1)
        if excess(lag) < target:
            return float(lag)
    return float(lag)
