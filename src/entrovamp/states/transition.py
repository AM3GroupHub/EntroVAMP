"""Transition matrices of the learned states (all atoms of an element pooled), their lag scan, and the rule
for K (:func:`select_K`): the largest K whose lambda_K stays above ``NEG_THRESH`` at lags up to ``NEG_TMAX_PS``
(sign rule) and whose consecutive implied timescales at the training lag differ by a factor of at most
``GAP_MAX`` (gap rule), optionally with a confidence floor and an own-motion result. Eigenvalue arrays hold one row
per lag, sorted descending (column 0 is lambda_1 = 1, the last is lambda_K)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["soft_transition_matrix", "hard_transition_matrix", "lag_scan", "log_lags",
           "lag_grid", "min_eig_upto", "is_oversplit", "spectral_gaps", "select_K", "CONF_THRESH",
           "check_conf_thresh", "confidence_passes", "implied_timescales",
           "timescale_ratios", "spectral_gap_test", "GAP_MAX", "check_gap_max",
           "RARE_OCCUPANCY", "check_rare_occupancy", "chapman_kolmogorov", "CK_N_MAX"]

#: Over-split threshold on ``lambda_K`` and the largest lag (ps) at which it is applied.
NEG_THRESH: float = -0.02
NEG_TMAX_PS: float = 10.0

#: Default floor on the normalised confidence ``c_norm`` (``conf_norm`` of
#: :func:`entrovamp.entropy.core.estimators`, 1/K -> 0, 1 -> 1); a hyperparameter, 0 switches it off.
CONF_THRESH: float = 0.07

#: Default threshold on a ratio of consecutive implied timescales (``diagnose``'s ``gap_max``): resolved
#: models sit within a few, a rare short-lived state near 100, a population split in two near 1000.
#: A hyperparameter; ``None`` (or 0 in a config) switches the test off.
GAP_MAX: float = 200.0

#: Argmax occupancy below which ``diagnose``'s state table marks a state rare (``rare_occupancy``); no check.
RARE_OCCUPANCY: float = 0.01


def check_conf_thresh(value) -> float:
    """``value`` as a float in ``[0, 1)`` (bools, strings and NaN refused); ``None`` is the default."""
    if value is None:
        return float(CONF_THRESH)
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_))
    if ok:
        value = float(value)
        ok = 0.0 <= value < 1.0           # False for NaN
    if not ok:
        raise ValueError(f"conf_thresh must be a number in [0, 1) (0 switches the "
                         f"confidence check off; default {CONF_THRESH}), got {value!r}")
    return value


def confidence_passes(c_norm: float, K: int, conf_thresh: float) -> bool:
    """True unless ``c_norm < conf_thresh``; K = 1 and ``conf_thresh = 0`` (off) always pass."""
    return K <= 1 or conf_thresh == 0 or float(c_norm) >= conf_thresh


def _check_lag(lag: int, n_frames: int) -> None:
    if not 0 < lag < n_frames:
        raise ValueError(f"lag {lag} must be within 1..{n_frames - 1}: the trajectory "
                         f"holds {n_frames} frames, so no pair is {lag} frames apart")


def soft_transition_matrix(probs: np.ndarray, lag: int) -> np.ndarray:
    """Row-stochastic ``(K, K)`` matrix ``G^-1 M`` from ``(T, N, K)`` or ``(T, K)`` soft assignments, with
    ``G = P_t^T P_t + 1e-8 I`` and ``M = P_t^T P_{t+lag}``, negatives clipped and rows renormalised, in float64.
    An unoccupied state gives an all-zero row."""
    probs = np.asarray(probs, dtype=np.float64)
    _check_lag(int(lag), probs.shape[0])
    if probs.ndim == 3:
        n_frames, N_e, K_e = probs.shape
        P_t = probs[:n_frames - lag].reshape(-1, K_e)
        P_tlag = probs[lag:].reshape(-1, K_e)
    else:
        n_frames, K_e = probs.shape
        P_t = probs[:n_frames - lag]
        P_tlag = probs[lag:]
    G = P_t.T @ P_t + 1e-8 * np.eye(K_e)
    M = P_t.T @ P_tlag
    T = np.linalg.solve(G, M)
    T = np.clip(T, 0.0, None)
    row = T.sum(axis=1, keepdims=True)
    row[row < 1e-12] = 1.0
    return T / row


def hard_transition_matrix(labels: np.ndarray, lag: int,
                           K: int | None = None) -> np.ndarray:
    """Row-stochastic ``(K, K)`` matrix counted from ``(T, N)`` or ``(T,)`` argmax labels; ``K`` defaults to the
    largest label + 1, and a state never left has an all-zero row."""
    lab = np.asarray(labels)
    _check_lag(int(lag), lab.shape[0])
    a = lab[:-lag].reshape(-1)
    b = lab[lag:].reshape(-1)
    if K is None:
        K = int(max(a.max(), b.max())) + 1
    C = np.zeros((K, K), dtype=np.float64)
    np.add.at(C, (a, b), 1.0)
    row = C.sum(axis=1, keepdims=True)
    row[row < 1e-12] = 1.0
    return C / row


#: The largest multiple of the lag the Chapman-Kolmogorov test reads.
CK_N_MAX: int = 5


def chapman_kolmogorov(probs: np.ndarray, lag: int, n_max: int = CK_N_MAX) -> dict:
    """Chapman-Kolmogorov test: ``{"ns", "estimated", "predicted"}``, the soft matrix estimated at ``n * lag``
    and ``T(lag)^n`` for each ``n <= n_max`` that fits the trajectory, as ``(len(ns), K, K)`` arrays."""
    probs = np.asarray(probs, dtype=np.float64)
    K = probs.shape[-1]
    ns = np.arange(1, int(n_max) + 1)
    ns = ns[ns * int(lag) < probs.shape[0]]
    if ns.size == 0:
        empty = np.zeros((0, K, K))
        return {"ns": ns, "estimated": empty, "predicted": empty.copy()}
    base = soft_transition_matrix(probs, int(lag))
    est = [base] + [soft_transition_matrix(probs, int(n * lag)) for n in ns[1:]]
    pred = [np.linalg.matrix_power(base, int(n)) for n in ns]
    return {"ns": ns, "estimated": np.array(est), "predicted": np.array(pred)}


def lag_scan(probs: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """``(len(lags), K)`` real parts of the eigenvalues of :func:`soft_transition_matrix`, each row descending."""
    probs = np.asarray(probs, dtype=np.float64)
    lags = [int(lg) for lg in lags]
    for lg in lags:
        _check_lag(lg, probs.shape[0])
    return np.array([np.sort(np.real(np.linalg.eigvals(soft_transition_matrix(probs, lg))))[::-1]
                     for lg in lags])


def log_lags(lag_min: int, lag_max: int, n: int = 32) -> np.ndarray:
    """Up to ``n`` log-spaced integer lags from ``lag_min`` to ``lag_max``, rounded and unique."""
    if not 1 <= lag_min <= lag_max:
        raise ValueError(f"need 1 <= lag_min <= lag_max, got {lag_min}, {lag_max}")
    return np.unique(np.round(np.logspace(np.log10(lag_min), np.log10(lag_max), n)).astype(int))


def lag_grid(lag_min: int, lag_max: int, n: int = 32,
             dense_upto: int | None = None) -> np.ndarray:
    """:func:`log_lags`, plus every integer lag from ``lag_min`` to ``dense_upto`` (capped at ``lag_max``), for a
    lambda_K that oscillates with the lag; ``dense_upto=None`` is the log grid alone."""
    grid = log_lags(lag_min, lag_max, n)
    if dense_upto is None:
        return grid
    if (not isinstance(dense_upto, (int, np.integer)) or isinstance(dense_upto, bool)
            or dense_upto < lag_min):
        raise ValueError(f"dense_upto must be an integer lag in frames >= lag_min = "
                         f"{lag_min}, got {dense_upto!r}")
    dense = np.arange(lag_min, min(int(dense_upto), lag_max) + 1)
    return np.unique(np.concatenate([grid, dense]))


def min_eig_upto(lags_ps: np.ndarray, eig: np.ndarray,
                 tmax_ps: float = NEG_TMAX_PS) -> tuple[float, float]:
    """``(value, lag_ps)`` of the smallest lambda_K of a :func:`lag_scan` result at lags ``<= tmax_ps``
    (the first on a tie)."""
    lags_ps = np.asarray(lags_ps, dtype=float)
    eig = np.asarray(eig, dtype=float)
    if eig.ndim != 2 or eig.shape[0] != lags_ps.shape[0]:
        raise ValueError(f"eig must be (n_lags, K) with n_lags = {lags_ps.shape[0]}, "
                         f"got shape {eig.shape}")
    if np.any(np.diff(eig, axis=1) > 0):
        raise ValueError("each row of eig must be sorted descending (lambda_1 first, "
                         "lambda_K last), as lag_scan returns it")
    within = lags_ps <= tmax_ps
    if not within.any():
        raise ValueError(f"no lag at or below tmax_ps = {tmax_ps} ps (shortest is "
                         f"{lags_ps.min()} ps), so the rule has nothing to read")
    i = int(np.argmin(np.where(within, eig[:, -1], np.inf)))
    return float(eig[i, -1]), float(lags_ps[i])


def is_oversplit(lags_ps: np.ndarray, eig: np.ndarray, thresh: float = NEG_THRESH,
                 tmax_ps: float = NEG_TMAX_PS) -> bool:
    """True when lambda_K falls below ``thresh`` at some lag ``<= tmax_ps`` (beyond it a decayed eigenvalue
    fluctuates around zero by sampling noise)."""
    return min_eig_upto(lags_ps, eig, tmax_ps)[0] < thresh


def spectral_gaps(eig_row: np.ndarray) -> np.ndarray:
    """Ratios ``lambda_k / lambda_{k+1}`` of one descending row, for reading only; the gap rule uses
    :func:`timescale_ratios`."""
    row = np.asarray(eig_row, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return row[:-1] / row[1:]


def implied_timescales(eig_row: np.ndarray, lag: float) -> np.ndarray:
    """``t_i = -lag / ln(lambda_i)`` for lambda_2 .. lambda_K of one descending row, in the unit of ``lag``;
    ``inf`` where lambda_i >= 1, NaN where lambda_i <= 0 or is not finite."""
    lam = np.asarray(eig_row, dtype=float)[1:]
    out = np.full(lam.shape, np.nan)
    ok = (lam > 0) & (lam < 1)
    out[ok] = -float(lag) / np.log(lam[ok])
    out[lam >= 1] = np.inf                  # False for NaN
    return out


def timescale_ratios(eig_row: np.ndarray) -> np.ndarray:
    """Ratios ``t_k / t_{k+1}`` of consecutive implied timescales (the lag cancels); NaN where either is
    undefined or both are infinite."""
    t = implied_timescales(eig_row, 1.0)
    with np.errstate(invalid="ignore"):
        return t[:-1] / t[1:]


def _is_number(value) -> bool:
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)))


def check_gap_max(value) -> float | None:
    """``value`` as a finite gap threshold >= 1, or ``None`` (off) for ``0`` or ``None``; anything else is refused."""
    if value is None:
        return None
    ok = _is_number(value)
    if ok:
        value = float(value)
        if value == 0:
            return None
        ok = 1.0 <= value < np.inf            # False for NaN
    if not ok:
        raise ValueError(f"gap_max must be a number >= 1, or 0 / null to switch the "
                         f"check off (default {GAP_MAX:g}), got {value!r}")
    return value


def check_rare_occupancy(value) -> float:
    """``value`` as a number in ``[0, 1)``; ``None`` is :data:`RARE_OCCUPANCY`."""
    if value is None:
        return float(RARE_OCCUPANCY)
    ok = _is_number(value) and 0.0 <= float(value) < 1.0
    if not ok:
        raise ValueError(f"rare_occupancy must be a number in [0, 1) (default "
                         f"{RARE_OCCUPANCY:g}), got {value!r}")
    return float(value)


def spectral_gap_test(eig_row: np.ndarray, gap_max: float | None = GAP_MAX) -> dict:
    """The gap rule on one descending eigenvalue row at the training lag: fails when a ratio of consecutive
    implied timescales exceeds ``gap_max`` (``gap_index``: the eigenvalues above the largest gap, lambda_1
    included). Returns timescales (in lags), ratios, largest_ratio, gap_index, n_left_out, n_infinite,
    passes and why (set when K <= 2 or no ratio is defined; ``passes`` is then True)."""
    row = np.asarray(eig_row, dtype=float).reshape(-1)
    finite = row[np.isfinite(row)]
    if np.any(np.diff(finite) > 0):
        raise ValueError("eig_row must be sorted descending (lambda_1 first, lambda_K "
                         "last), as lag_scan returns it")
    K = row.size
    t = implied_timescales(row, 1.0)
    # inf / finite = inf; NaN (no timescale) or inf / inf: no ratio
    ratios = [None if np.isnan(a) or np.isnan(b) or (np.isinf(a) and np.isinf(b))
              else float(a / b) for a, b in zip(t[:-1], t[1:])]
    defined = [(i, rat) for i, rat in enumerate(ratios, start=2) if rat is not None]
    n_inf = int(np.count_nonzero(np.isinf(t)))
    out = {"timescales": [None if np.isnan(x) else float(x) for x in t],
           "ratios": ratios, "largest_ratio": None, "gap_index": None,
           "n_left_out": int(np.count_nonzero(np.isnan(t))), "n_infinite": n_inf,
           "passes": True, "why": None}
    if K <= 2:
        out["why"] = (f"K = {K}: {'one process' if K == 2 else 'no process'}, so no "
                      f"ratio of timescales")
        return out
    if not defined and not n_inf:
        out["why"] = (f"no two consecutive timescales are defined ({out['n_left_out']} "
                      f"of the {K - 1} non-trivial eigenvalues lie outside (0, 1))")
        return out
    if not defined:
        left = ("" if not out["n_left_out"] else
                f"; the other {out['n_left_out']} lie at or below 0 or are not finite")
        out["why"] = (f"no ratio of consecutive timescales is defined: {n_inf} of the "
                      f"{K - 1} non-trivial eigenvalues lie at or above 1 (infinite "
                      f"timescales: processes that do not decay, which have no ratio "
                      f"to each other) and no decaying process follows them{left}")
        return out
    i, largest = max(defined, key=lambda x: x[1])
    out["largest_ratio"], out["gap_index"] = largest, i
    out["passes"] = gap_max is None or largest <= gap_max
    return out


def _own_motion_failed(result) -> bool:
    """A gate check with ``status`` ``"failed"``, or an own-motion result with fewer states than K."""
    if result is None:
        return False
    if "status" in result:
        return result["status"] == "failed"
    return bool(result["overspilt"])


def select_K(candidates: Mapping[int, tuple],
             thresh: float = NEG_THRESH, tmax_ps: float = NEG_TMAX_PS,
             c_norm: Mapping[int, float] | None = None,
             conf_thresh: float | None = None,
             gap_max: float | None = GAP_MAX) -> int:
    """The largest trained K that passes every check, else the smallest trained K.

    ``candidates`` maps K to ``(lags_ps, eig)`` or ``(lags_ps, eig, own_motion)``; the first row of ``eig`` must be
    the training lag. Checks: :func:`is_oversplit`, :func:`spectral_gap_test` (``gap_max`` None or 0: off),
    :func:`confidence_passes` when ``c_norm`` is given, and the own-motion result when present.
    """
    if not candidates:
        raise ValueError("select_K needs at least one trained K")
    own = {K: (c[2] if len(c) > 2 else None) for K, c in candidates.items()}
    candidates = {K: (c[0], c[1]) for K, c in candidates.items()}
    for K, (_, eig) in candidates.items():
        if np.shape(eig)[-1] != K:
            raise ValueError(f"candidate K = {K} carries {np.shape(eig)[-1]} "
                             f"eigenvalues per lag; a scan of a K-state model has K")
    if c_norm is not None:
        conf_thresh = check_conf_thresh(conf_thresh)
        missing = sorted(set(candidates) - set(c_norm))
        if missing:
            raise ValueError(f"c_norm has no value for candidate K = "
                             f"{', '.join(map(str, missing))}; give one per trained K")
    gap_max = check_gap_max(gap_max)
    ok = [K for K, (lags_ps, eig) in candidates.items()
          if not is_oversplit(lags_ps, eig, thresh, tmax_ps)
          and spectral_gap_test(np.asarray(eig, dtype=float)[0], gap_max)["passes"]
          and (c_norm is None or confidence_passes(c_norm[K], K, conf_thresh))
          and not _own_motion_failed(own[K])]
    return max(ok) if ok else min(candidates)
