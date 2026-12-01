"""Own-motion over-split test of one element's states: theta_ij = P(Delta at an i<->j change > Delta at a stay)
(CLES; 0.5 when the atom does not move as its label flips), with Delta the atom's minimum-image net displacement
over a window W. Reliable pairs with theta < theta_cut merge, unless both states are Wyckoff sites; fewer
macrostates than K means K is too large. ``entrovamp diagnose`` runs it as its ``own_motion`` check."""
from __future__ import annotations

import numpy as np

__all__ = ["cles", "own_motion_test", "own_motion_from_displacement",
           "window_displacement", "format_own_motion_report"]


def cles(a: np.ndarray, b: np.ndarray) -> float:
    """Common-language effect size = P(a > b) + 0.5·P(a == b), via sorted search."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    bs = np.sort(b)
    lt = np.searchsorted(bs, a, side="left")
    le = np.searchsorted(bs, a, side="right")
    return float((lt + 0.5 * (le - lt)).mean() / len(b))


def _components(K: int, edge: np.ndarray) -> list[list[int]]:
    """Connected components (union-find) over a symmetric boolean adjacency."""
    parent = list(range(K))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(K):
        for j in range(i + 1, K):
            if edge[i, j]:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for x in range(K):
        groups.setdefault(find(x), []).append(x)
    return sorted(groups.values(), key=lambda g: -len(g))


def own_motion_test(
    labels: np.ndarray,
    pos_center: np.ndarray,
    cells: np.ndarray,
    lag: int,
    *,
    theta_cut: float = 0.55,
    n_min: int = 300,
    window: int | None = None,
    occ_thr: float = 0.2,
    overlap_thr: float = 0.5,
    single_site: bool = False,
    min_owners: int = 1,
    pi_floor: float = 0.02,
    commit_thr: float = 0.95,
    wyckoff_frac: float = 0.20,
) -> dict:
    """Own-motion test of (T, N) hard labels with (T, N, 3) positions and (T, 3, 3) row cells (cells[0] is used).
    W defaults to 10 * lag frames; a pair needs n_min events to merge; a state with at least wyckoff_frac * N
    atoms committed (occupancy >= commit_thr) is a Wyckoff site. Returns theta, n_events, merge_pairs,
    guard_pairs, blocks, M and overspilt (M < K)."""
    labels = np.asarray(labels)
    T = labels.shape[0]
    W = int(window) if window is not None else 10 * int(lag)
    W = max(2, min(W, T - 2))
    D = window_displacement(pos_center, cells, W)
    return own_motion_from_displacement(
        labels, D, W, theta_cut=theta_cut, n_min=n_min, occ_thr=occ_thr,
        overlap_thr=overlap_thr, single_site=single_site, min_owners=min_owners,
        pi_floor=pi_floor, commit_thr=commit_thr, wyckoff_frac=wyckoff_frac)


def window_displacement(pos_center: np.ndarray, cells: np.ndarray, window: int,
                        atom_block: int | None = None) -> np.ndarray:
    """(T - W, N) net displacement |u(t + W) - u(t)| of each atom, u the path of minimum-image steps in the
    first frame's cell, in float64; ``atom_block`` atoms at a time (the result does not depend on it)."""
    W = int(window)
    C = np.asarray(cells[0], dtype=float)
    Cinv = np.linalg.inv(C)

    def mim(q: np.ndarray) -> np.ndarray:
        r = q @ Cinv
        r -= np.round(r)
        return r @ C

    T, N = pos_center.shape[0], pos_center.shape[1]
    if not 0 < W < T:
        raise ValueError(f"window = {W} frames must lie in 1..{T - 1} for {T} frames")
    D = np.empty((T - W, N))
    block = N if atom_block is None else max(1, int(atom_block))
    for a in range(0, N, block):
        p = np.asarray(pos_center[:, a:a + block], dtype=float)
        step = mim(p[1:] - p[:-1])
        u = np.empty_like(p)
        u[0] = p[0]
        u[1:] = p[0] + np.cumsum(step, axis=0)
        D[:, a:a + block] = np.sqrt(((u[W:] - u[:-W]) ** 2).sum(-1))
    return D


def own_motion_from_displacement(
    labels: np.ndarray,
    D: np.ndarray,
    window: int,
    *,
    theta_cut: float = 0.55,
    n_min: int = 300,
    occ_thr: float = 0.2,
    overlap_thr: float = 0.5,
    single_site: bool = False,
    min_owners: int = 1,
    pi_floor: float = 0.02,
    commit_thr: float = 0.95,
    wyckoff_frac: float = 0.20,
) -> dict:
    """:func:`own_motion_test` from ``D`` = :func:`window_displacement` at ``window`` = W. ``guard_pairs`` are
    the ``(i, j, theta)`` that would merge but are kept because both are Wyckoff sites."""
    labels = np.asarray(labels)
    T, N = labels.shape
    K = int(labels.max()) + 1
    W = int(window)
    if D.shape != (T - W, N):
        raise ValueError(f"D has shape {D.shape}; window {W} over labels {labels.shape} "
                         f"needs {(T - W, N)}")
    D = np.asarray(D).ravel()                                      # (T-W, N) -> flat
    I = labels[:-W].ravel()
    J = labels[W:].ravel()
    aI = labels[:-1].ravel()                                       # adjacent for event count
    aJ = labels[1:].ravel()

    occ = np.stack([(labels == k).mean(0) for k in range(K)], axis=1)   # (N, K)
    theta = np.full((K, K), np.nan)
    n_events = np.zeros((K, K), dtype=int)
    for i in range(K):
        for j in range(i + 1, K):
            nev = int((((aI == i) & (aJ == j)) | ((aI == j) & (aJ == i))).sum())
            n_events[i, j] = n_events[j, i] = nev
            tr = D[((I == i) & (J == j)) | ((I == j) & (J == i))]
            sy = D[((I == i) & (J == i)) | ((I == j) & (J == j))]
            if len(tr) < 30 or len(sy) < 30:
                continue
            t = cles(tr, sy)
            theta[i, j] = theta[j, i] = t

    # Wyckoff site: enough atoms committed to the state (per-atom occupancy, not pooled pi)
    owners = np.array([int((occ[:, k] >= commit_thr).sum()) for k in range(K)])
    is_wyckoff = owners >= max(1, int(round(wyckoff_frac * N)))

    # a well-sampled pair with theta < cut merges, unless both are Wyckoff sites; components are macrostates
    mergeable = (n_events >= n_min) & (theta < theta_cut)   # NaN<cut → False
    mergeable &= ~(is_wyckoff[:, None] & is_wyckoff[None, :])
    np.fill_diagonal(mergeable, False)
    blocks = _components(K, mergeable)
    M = len(blocks)
    merge_pairs = [(i, j, float(theta[i, j])) for i in range(K)
                   for j in range(i + 1, K) if mergeable[i, j]]
    guard_pairs = [(i, j, float(theta[i, j])) for i in range(K) for j in range(i + 1, K)
                   if n_events[i, j] >= n_min and theta[i, j] < theta_cut
                   and is_wyckoff[i] and is_wyckoff[j]]
    return dict(K=K, window=W, theta=theta, n_events=n_events,
                theta_cut=theta_cut, n_min=n_min, commit_thr=commit_thr,
                owners=owners.tolist(), is_wyckoff=is_wyckoff.tolist(),
                wyckoff_ids=[k for k in range(K) if is_wyckoff[k]],
                merge_pairs=merge_pairs, guard_pairs=guard_pairs, blocks=blocks, M=M,
                overspilt=(M < K), single_site=single_site)


def format_own_motion_report(res: dict, element: str, dt_ps: float | None = None) -> list[str]:
    """Human-readable lines for the run log (θ upper-tri, n_events, verdict)."""
    K, W, th, nev = res["K"], res["window"], res["theta"], res["n_events"]
    wtxt = f"{W} frames" + (f" = {W*dt_ps:.1f} ps" if dt_ps else "")
    out = [f"own-motion test  [{element}]  K={K}, window W={wtxt}",
           "  (θ = P(displacement at state-change > displacement at stay); θ≈0.5 ⇒ NOT own-motion)"]
    header = "        " + " ".join(f"{j:>6}" for j in range(K))
    out.append("  θ (upper-tri; θ<cut ⇒ no own-motion ⇒ mergeable):")
    out.append(header)
    for i in range(K):
        row = " ".join("     ." if (j <= i or np.isnan(th[i, j])) else f"{th[i,j]:>6.3f}"
                       for j in range(K))
        out.append(f"  {i:>3} : {row}")
    out.append("  n_events (independent adjacent crossings):")
    out.append(header)
    for i in range(K):
        row = " ".join("     ." if j <= i else f"{nev[i,j]:>6}" for j in range(K))
        out.append(f"  {i:>3} : {row}")
    tc = res["theta_cut"]
    wy, owners = res["wyckoff_ids"], res["owners"]
    ow = ", ".join(f"{k}:{owners[k]}" for k in wy) or "none"
    out.append(f"  Wyckoff states (≥{res['commit_thr']:.0%}-committed owners): "
               f"{{{','.join(map(str, wy))}}}  (owners {ow})")
    mp = ", ".join(f"{i}-{j}(θ={t:.2f})" for i, j, t in res["merge_pairs"])
    M = res["M"]
    if M == 1:
        out.append(f"  ⚠ single state: all K={K} merge (θ<{tc:g}, no Wyckoff "
                   f"owners) → no distinct site → no configurational entropy, S=0.")
    elif res["overspilt"]:
        blk = ", ".join("{" + ",".join(map(str, g)) + "}" for g in res["blocks"])
        out.append(f"  ⚠ over-split: K={K} → {M} states {blk} (merged θ<{tc:g}: "
                   f"{mp}) → try smaller K={M}.")
    else:
        out.append(f"  ✓ K={K}: {M} distinct states, no over-split "
                   + (f"(θ≥{tc:g} on all pairs)." if not mp
                      else f"(θ<{tc:g} pairs kept — both Wyckoff: {mp})."))
    return out
