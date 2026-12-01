"""VAMP-2 and VAMP-E scores (numpy) for a per-element VAMPnet.

Each element's (N_frames, N_e, K_e) probabilities are flattened to (N_e * N_frames, K_e): its atoms are
independent samples of one local Markov chain. Every score takes one (N, K) array or a dict
``{symbol: array}``. VAMP-E: Wu & Noé, J. Nonlinear Sci. (2020), Eq. 24.
"""

import warnings
from typing import Dict, Mapping, Tuple, Union

import numpy as np


def build_timelagged_pairs(traj_lengths, lag):
    """``(idx_t, idx_tlag)`` frame indices into the concatenated trajectories; no pair crosses one."""
    pairs_t, pairs_tlag = [], []
    offset = 0
    for length in traj_lengths:
        n_valid = length - lag
        if n_valid > 0:
            idx = np.arange(n_valid) + offset
            pairs_t.append(idx)
            pairs_tlag.append(idx + lag)
        offset += length
    return np.concatenate(pairs_t), np.concatenate(pairs_tlag)


def _flatten_per_element(probs_e: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Frames ``idx`` of a (N_frames, N_e, K_e) array, atoms stacked as samples: (len(idx) * N_e, K_e)."""
    if probs_e.ndim == 2:
        return probs_e[idx]
    selected = probs_e[idx]                                 # (n_pairs, N_e, K_e)
    n_pairs, n_e, k_e = selected.shape
    return selected.reshape(n_pairs * n_e, k_e)


def _covariances_single(p_t: np.ndarray, p_tlag: np.ndarray, eps: float = 1e-6
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean-subtracted covariances for a single (N, K) probability stream."""
    p_t = p_t.astype(np.float64)
    p_tlag = p_tlag.astype(np.float64)
    N = p_t.shape[0]
    K = p_t.shape[1]

    p_t_c = p_t - p_t.mean(axis=0)
    p_tlag_c = p_tlag - p_tlag.mean(axis=0)
    eye = eps * np.eye(K)
    C_00 = (p_t_c.T @ p_t_c) / N + eye
    C_01 = (p_t_c.T @ p_tlag_c) / N
    C_11 = (p_tlag_c.T @ p_tlag_c) / N + eye
    return C_00, C_01, C_11


def _vamp2_from_cov(C_00, C_01, C_11):
    """VAMP-2 score (with trivial mode) from precomputed covariance triple."""
    K = C_00.shape[0]
    A = np.linalg.solve(C_00, C_01)
    B = np.linalg.solve(C_11, C_01.T)
    eigvals = np.real(np.linalg.eigvals(A @ B))
    eigvals = np.clip(eigvals, 0, None)
    sv = np.sort(np.sqrt(eigvals))[::-1]
    score = float(np.sum(sv ** 2)) + 1.0
    if score > K + 1e-2:
        warnings.warn(
            f"VAMP-2 = {score:.4f} > K = {K}. Covariance ill-conditioned "
            f"(too few samples or low-population states).",
            stacklevel=3,
        )
        return float('nan'), np.full(K, np.nan)
    return score, sv


def _sym_mat_sqrt_inv(C, eps=1e-6):
    d, Q = np.linalg.eigh(C)
    d = np.clip(d, eps, None)
    return Q @ np.diag(1.0 / np.sqrt(d)) @ Q.T


def _is_per_element(obj) -> bool:
    return isinstance(obj, Mapping)


def compute_covariances(probs, traj_lengths, lag, eps=1e-6):
    """Mean-subtracted ``(C_00, C_01, C_11)`` at ``lag`` frames (a dict of them for dict input)."""
    idx_t, idx_tlag = build_timelagged_pairs(traj_lengths, lag)

    if _is_per_element(probs):
        out = {}
        for symbol, p in probs.items():
            p_t = _flatten_per_element(p, idx_t)
            p_tlag = _flatten_per_element(p, idx_tlag)
            out[symbol] = _covariances_single(p_t, p_tlag, eps)
        return out

    p_t = _flatten_per_element(probs, idx_t)
    p_tlag = _flatten_per_element(probs, idx_tlag)
    return _covariances_single(p_t, p_tlag, eps)


def compute_vamp2_score(probs, traj_lengths, lag, eps=1e-6):
    """``(score, singular_values)``, or ``{symbol: (score, singular_values)}`` for dict input."""
    cov = compute_covariances(probs, traj_lengths, lag, eps)
    if _is_per_element(probs):
        return {sym: _vamp2_from_cov(*c) for sym, c in cov.items()}
    return _vamp2_from_cov(*cov)


def compute_vampe_score(probs_train, traj_lengths_train,
                        probs_val, traj_lengths_val,
                        lag, eps=1e-6):
    """VAMP-E cross-validation score (SVD from train, evaluated on val); a dict for dict input."""
    if _is_per_element(probs_train) != _is_per_element(probs_val):
        raise ValueError("probs_train and probs_val must both be dicts or both arrays")

    if _is_per_element(probs_train):
        scores: Dict[str, float] = {}
        for symbol, p_tr in probs_train.items():
            p_va = probs_val[symbol]
            scores[symbol] = _vampe_single(
                p_tr, traj_lengths_train, p_va, traj_lengths_val, lag, eps,
            )
        return scores

    return _vampe_single(
        probs_train, traj_lengths_train, probs_val, traj_lengths_val, lag, eps,
    )


def _vampe_single(probs_train, traj_lengths_train,
                  probs_val, traj_lengths_val,
                  lag, eps):
    cov_tr = compute_covariances(probs_train, traj_lengths_train, lag, eps)
    cov_va = compute_covariances(probs_val, traj_lengths_val, lag, eps)
    C_00_tr, C_01_tr, C_11_tr = cov_tr
    C_00_te, C_01_te, C_11_te = cov_va

    C_00_inv_sqrt = _sym_mat_sqrt_inv(C_00_tr, eps)
    C_11_inv_sqrt = _sym_mat_sqrt_inv(C_11_tr, eps)

    M = C_00_inv_sqrt @ C_01_tr @ C_11_inv_sqrt
    U_M, S_train, Vt_M = np.linalg.svd(M, full_matrices=False)
    U_train = C_00_inv_sqrt @ U_M
    V_train = C_11_inv_sqrt @ Vt_M.T

    S = np.diag(S_train)
    UtC01V = U_train.T @ C_01_te @ V_train
    UtC00U = U_train.T @ C_00_te @ U_train
    VtC11V = V_train.T @ C_11_te @ V_train
    R_E = np.trace(2 * S @ UtC01V - S @ UtC00U @ S @ VtC11V) + 1
    return float(R_E)
