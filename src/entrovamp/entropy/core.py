"""One-body configurational entropy: S_pool, S_atom and the sieve between them.
All entropies in nats; multiply by ``entrovamp.constants.R_GAS`` for J/(K mol)."""
from __future__ import annotations

import numpy as np

from ..constants import R_GAS

# Sieve defaults (paper Eq. 8), shared by every driver.
SIEVE_THRESH: float = 0.003      # relative (S_pool - S_atom) / S_pool gate
SIEVE_FLOOR_J: float = 0.01      # absolute floor on the gap, in J/(K mol)
# An atom is locked when its label entropy H_a < LOCKED_FRAC * ln K; the others are mobile.
LOCKED_FRAC: float = 0.01


def stationary_distribution(probs: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """(K,) stationary distribution from (T, N, K) or (N, K) soft probabilities; ``eps`` is added
    to each component before normalising."""
    if probs.ndim == 3:
        pi = probs.reshape(-1, probs.shape[-1]).mean(axis=0, dtype=np.float64)
    elif probs.ndim == 2:
        pi = probs.mean(axis=0, dtype=np.float64)
    else:
        raise ValueError(f"probs must be 2D or 3D, got shape {probs.shape}")
    pi = pi + eps
    return pi / pi.sum()


def shannon_entropy(pi: np.ndarray, base: str = "e") -> float:
    """Shannon entropy of a probability vector, in nats (or bits for base='2')."""
    pi = np.clip(np.asarray(pi, dtype=np.float64), 1e-300, 1.0)
    H = -np.sum(pi * np.log(pi))
    return float(H / np.log(2)) if base == "2" else float(H)


def per_atom_entropy(labels: np.ndarray, K: int) -> np.ndarray:
    """(N,) per-atom Shannon entropies H_a (nats) of (T, N) hard labels in {0..K-1}."""
    labels = np.asarray(labels)
    freq = np.stack([(labels == k).mean(axis=0) for k in range(K)], axis=1)  # (N, K)
    fc = np.clip(freq, 1e-300, 1.0)
    return -np.sum(fc * np.log(fc), axis=1)


def sieve_regime(Sa: float, Spool: float,
                 thresh: float = SIEVE_THRESH,
                 floor_J: float = SIEVE_FLOOR_J) -> tuple[bool, float]:
    """(exchangeable, ratio) from S_atom and S_pool in nats: non-exchangeable when
    Delta / S_pool > thresh and Delta * R_GAS > floor_J, with Delta = S_pool - S_atom."""
    delta = max(Spool - Sa, 0.0)
    ratio = delta / Spool if Spool > 1e-12 else 0.0
    non_exch = (ratio > thresh) and (delta * R_GAS > floor_J)
    return (not non_exch), float(ratio)


def estimators(labels: np.ndarray, K: int, probs: np.ndarray | None = None,
               locked_frac: float = LOCKED_FRAC) -> dict:
    """S_pool (pooled marginal) and S_atom (mean per-atom entropy) of (T, N) hard labels, in nats,
    with diagnostics: locked/mobile counts, ceiling log(T)/N, and conf_med (median max_k probs over
    the mobile atoms) with conf_norm = (conf_med - 1/K) / (1 - 1/K), both 1.0 without mobile atoms."""
    T, N = labels.shape
    lnK = np.log(K) if K > 1 else 1.0
    Ha_atom = per_atom_entropy(labels, K)
    Sa = float(Ha_atom.mean())
    locked = Ha_atom < locked_frac * lnK
    mobile = ~locked

    pooled = np.bincount(labels.reshape(-1), minlength=K).astype(np.float64)
    pooled /= max(pooled.sum(), 1.0)
    pc = np.clip(pooled, 1e-300, 1.0)
    Spool = float(-np.sum(pc * np.log(pc)))

    conf_floor = 1.0 / K if K > 1 else 1.0
    # no mobile atom is full commitment: the diagnostic is 1
    conf_med = (float(np.median(probs[:, mobile, :].max(axis=-1)))
                if (probs is not None and K > 1 and mobile.any()) else 1.0)
    conf_norm = ((conf_med - conf_floor) / (1.0 - conf_floor) if K > 1 else 1.0)

    return dict(N=N, K=K, T=T,
                n_locked=int(locked.sum()), n_mobile=int(mobile.sum()),
                Sa=Sa, Spool=Spool,
                ceiling=float(np.log(T) / N),
                conf_med=float(conf_med), conf_norm=float(conf_norm))
