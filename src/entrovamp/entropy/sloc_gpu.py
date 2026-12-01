"""GPU m-scan for S_loc (optional; imported lazily, so the CPU path needs no torch).
float64 by default: the distance matrix is then bit-identical to numpy's, and the neighbour set of
each m equals the CPU path's whenever the m-th and (m+1)-th distances differ. Exact ties (a perfect
lattice) are broken differently (topk by index), so S_loc can differ there; float32 is not exact."""
from __future__ import annotations

import numpy as np

from ..geometry import as_cells, is_diagonal


def available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def s_loc_joints_gpu(pos, states, Lv, K: int, grid: list[int], *,
                     device: str = "cuda", dtype: str = "float64",
                     batch: int | None = None):
    """``({m: (T, N) int64 joint codes}, r2_scan_max)`` for every m in ``grid``, as the CPU loop builds them."""
    import torch

    td = torch.float64 if dtype == "float64" else torch.float32
    H, per_frame = as_cells(Lv)
    P = np.asarray(pos, float)
    S = np.asarray(states).astype(np.int64)
    T, N = S.shape
    grid = [int(m) for m in grid if 1 <= int(m) <= N - 1]
    if not grid:
        return {}, 0.0
    m_max = max(grid)

    dev = torch.device(device)
    Hnp = np.asarray(H, float)
    Ht = torch.as_tensor(Hnp, dtype=td, device=dev)
    # per-frame orthorhombic boxes also take the elementwise path (the round-trip differs in the last bits)
    diag_cell = is_diagonal(Hnp)
    if diag_cell:
        # (3,) for one cell, (T,1,1,3) per frame -- both broadcast against (b,N,N,3)
        L = (torch.diagonal(Ht, dim1=-2, dim2=-1)[:, None, None, :] if per_frame
             else torch.diagonal(Ht).clone())
    else:
        # one inverse per frame, computed once and sliced per batch
        Hi = torch.linalg.inv(Ht)

    if batch is None:
        # target ~2 GB for the (B, N, N, 3) displacement block
        per_frame_bytes = N * N * 3 * (8 if td == torch.float64 else 4)
        batch = max(1, min(T, int(2e9 // max(1, per_frame_bytes))))

    joints = {m: np.empty((T, N), dtype=np.int64) for m in grid}
    powers = {m: torch.as_tensor((m + 1) ** np.arange(K), dtype=torch.int64, device=dev)
              for m in grid}
    col = torch.arange(N, dtype=torch.int64, device=dev)
    eye = torch.eye(N, dtype=torch.bool, device=dev)
    r2_scan_max = 0.0

    for t0 in range(0, T, batch):
        t1 = min(T, t0 + batch)
        Pb = torch.as_tensor(P[t0:t1], dtype=td, device=dev)
        st = torch.as_tensor(S[t0:t1], device=dev)
        d = Pb[:, :, None, :] - Pb[:, None, :, :]
        if diag_cell:
            Lb = L[t0:t1] if per_frame else L
            d = d - Lb * torch.round(d / Lb)
        elif per_frame:
            # einsum, not d @ Hib: matmul would align N against b, silently wrong when b == N
            Hb, Hib = Ht[t0:t1], Hi[t0:t1]
            f = torch.einsum("bijk,bkl->bijl", d, Hib)
            f = f - torch.round(f)
            d = torch.einsum("bijk,bkl->bijl", f, Hb)
        else:
            f = d @ Hi
            f = f - torch.round(f)
            d = f @ Ht
        dd = (d * d).sum(-1)
        dd = dd.masked_fill(eye, float("inf"))

        vals, nn = torch.topk(dd, m_max, dim=-1, largest=False, sorted=True)
        r2_scan_max = max(r2_scan_max, float(vals[:, :, -1].max().item()))
        nb_all = torch.gather(st[:, None, :].expand(-1, N, -1), 2, nn)  # (b,N,m_max)

        for m in grid:
            nb = nb_all[:, :, :m]
            # counts per state, as the CPU path builds cv
            cv = torch.zeros((t1 - t0, N, K), dtype=torch.int64, device=dev)
            cv.scatter_add_(2, nb, torch.ones_like(nb))
            code = (col * K + st) * ((m + 1) ** K) + (cv * powers[m]).sum(-1)
            joints[m][t0:t1] = code.cpu().numpy()

    return joints, r2_scan_max
