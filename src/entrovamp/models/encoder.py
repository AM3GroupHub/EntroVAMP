"""Per-site equivariant encoder (GET) for periodic supercells: :class:`GETEncoder`.

Outputs per-atom invariant features (B, N_atom, dim) for :class:`~entrovamp.models.head.PerElementHead`.
:func:`radius_graph_pbc` applies the minimum image when ``forward`` receives a ``box`` (rows are the
lattice vectors a, b, c; triclinic allowed); ``box=None`` disables PBC. The module is TorchScript-able,
so a trained encoder exports as a collective variable.

Attribution
-----------
The GET (Graph Equivariant Transformer) components below -- GaussianSmearing,
GETAttnFirst, GETAttn, GETEncoder and the associated equivariant update
equations -- are adapted from ByteDance BAMBOO ("Bytedance AI Molecular
Booster"), file ``models/bamboo_get.py`` (classes LinearAttnFirst / LinearAttn
/ LinearAttnLast).
    Source:  https://github.com/bytedance/bamboo  (release_202404)
    License: GNU General Public License v2.0 or later (GPL-2.0-or-later).
BAMBOO's copyright and licence notice, verbatim from the header of
``models/bamboo_get.py`` at ``release_202404`` (comment markers and trailing
spaces removed):

    -----  BAMBOO: Bytedance AI Molecular Booster -----
    Copyright 2022-2024 Bytedance Ltd. and/or its affiliates

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program; if not, write to the Free Software
    Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA

BAMBOO's GET in turn derives from the TorchMD-NET Equivariant Transformer
(Thoelke & De Fabritiis, ICLR 2022, arXiv:2202.02541).

Local modifications: classes renamed LinearAttn* -> GETAttn*; the final
no-vector-output layer (LinearAttnLast) is dropped; minimum-image PBC graph
construction (``radius_graph_pbc``, ``box`` argument) was added for periodic
solid supercells; the radial basis is a plain ``GaussianSmearing`` instead of
BAMBOO's ``ExpNormalSmearing``, which carries a cosine cutoff inside the basis.
Scalar messages still vanish at the cutoff through ``attn * radial``, but without
that factor the vector message ``m_vec = v_col * edge_vec`` does not vanish at
``max_radius`` and the output jumps when an atom crosses the graph cutoff.
``GETEncoder(smooth_cutoff=True)`` restores BAMBOO's behaviour; the default
``False`` keeps all models trained before 2026-10-29 unchanged.

This repository is distributed under the GNU General Public License, version 3 or
(at your option) any later version (GPL-3.0-or-later; ``LICENSE``), under the
"or (at your option) any later version" of BAMBOO's notice above.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


_ACTIVATIONS = {
    'relu': nn.ReLU,
    'elu': nn.ELU,
    'gelu': nn.GELU,
}


def _scatter_sum(src: torch.Tensor, index: torch.Tensor,
                 dim_size: int) -> torch.Tensor:
    """Sum-scatter along dim 0, as torch-scatter's ``scatter(src, index, dim=0, dim_size=n)``."""
    shape: List[int] = [dim_size]
    shape.extend(src.shape[1:])
    out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def radius_graph_pbc(
    pos: torch.Tensor,
    cutoff: float,
    box: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Brute-force radius graph of ``pos`` (B, N, 3), minimum image when ``box`` (B, 3, 3) is given.

    Returns ``edge_index`` (2, E) [row, col] into the flattened B*N nodes, ``edge_dvec`` (E, 3)
    ``= r_col - r_row`` and ``edge_dist`` (E,).
    """
    N = pos.shape[1]

    # diff[b, i, j] = pos[b, j] - pos[b, i]  (vector from i to j)
    diff = pos.unsqueeze(1) - pos.unsqueeze(2)                # (B, N, N, 3)
    if box is not None:
        cell = box.to(diff.dtype)                             # (B, 3, 3)
        inv_cell = torch.linalg.inv(cell)                     # (B, 3, 3)
        # Cartesian -> fractional (rows = lattice vectors, so frac = cart @ inv_cell)
        frac = torch.einsum('bnmk,bkj->bnmj', diff, inv_cell)
        frac = frac - torch.round(frac)
        diff = torch.einsum('bnmj,bjk->bnmk', frac, cell)

    dist = diff.norm(p=2, dim=-1)                             # (B, N, N)
    mask = (dist < cutoff) & (dist > 1e-8)                    # exclude self-loops

    nz = mask.nonzero()                                       # (E, 3), row-major
    b_idx = nz[:, 0]                                          # batch
    i_idx = nz[:, 1]                                          # row (target)
    j_idx = nz[:, 2]                                          # col (source)
    edge_dvec = diff[b_idx, i_idx, j_idx]                     # = pos[j] - pos[i] = r_col - r_row
    edge_dist = edge_dvec.norm(p=2, dim=-1)

    row = b_idx * N + i_idx
    col = b_idx * N + j_idx
    edge_index = torch.stack([row, col], dim=0)
    return edge_index, edge_dvec, edge_dist


# GET (Graph Equivariant Transformer) components
# Adapted from ByteDance BAMBOO models/bamboo_get.py (GPL-2.0-or-later).
# See module docstring above for full attribution and license.


class GaussianSmearing(nn.Module):
    """Radial basis function distance expansion."""

    def __init__(self, start=0.0, stop=5.0, num_gaussians=32,
                 basis_width_scalar=2.0):
        super().__init__()
        self.num_output = num_gaussians
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = (
            -0.5 / (basis_width_scalar * (offset[1] - offset[0])).item() ** 2
        )
        self.register_buffer("offset", offset)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))


def switch_cutoff(dist: torch.Tensor, inner: float, cutoff: float) -> torch.Tensor:
    """Inner/outer switching cutoff: 1 for d < inner, cosine taper 0.5*(cos(pi*(d-inner)/(cutoff-inner))+1)
    for inner <= d < cutoff, 0 beyond. Continuous with its first derivative zero at both ends."""
    x = ((dist - inner) / (cutoff - inner)).clamp(min=0.0)
    values = 0.5 * (torch.cos(x * math.pi) + 1.0)
    return values * (dist < cutoff).float()


def cosine_cutoff(dist: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Smooth cosine cutoff: 1 at d=0, 0 at d=cutoff."""
    values = 0.5 * (torch.cos(dist * math.pi / cutoff) + 1.0)
    return values * (dist < cutoff).float()


class GETAttnFirst(nn.Module):
    """GET first layer: initialises node_vec from edge messages."""

    def __init__(self, dim=64, num_heads=16, act_fn=None):
        super().__init__()
        if act_fn is None:
            act_fn = nn.GELU()
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.output_proj = nn.Linear(dim, dim)
        self.layer_norm = nn.LayerNorm(dim)

        self.dim = dim
        self.dim_per_head = dim // num_heads
        self.num_heads = num_heads
        self.attn_act = act_fn

    def forward(self, node_feat: torch.Tensor, edge_feat: torch.Tensor,
                edge_vec: torch.Tensor, row: torch.Tensor, col: torch.Tensor,
                radial: torch.Tensor,
                natoms: int) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.layer_norm(node_feat)

        qkv = self.qkv_proj(h)
        qkv = qkv.reshape(-1, self.num_heads, self.dim_per_head * 3)
        q = qkv[..., :self.dim_per_head]
        k = qkv[..., self.dim_per_head:2 * self.dim_per_head]
        v = qkv[..., 2 * self.dim_per_head:]
        q_row, k_col, v_col = q[row], k[col], v[col]

        attn = self.attn_act(torch.sum(q_row * k_col, dim=-1)) * radial.unsqueeze(-1)

        m_feat = v_col * edge_feat * attn.unsqueeze(-1)
        m_feat = _scatter_sum(m_feat, row, natoms)
        m_feat = m_feat.reshape(-1, self.dim)

        m_vec = v_col.unsqueeze(-3) * edge_vec
        m_vec = _scatter_sum(m_vec, row, natoms)
        delta_node_vec = m_vec.reshape(-1, 3, self.dim)

        delta_node_feat = self.output_proj(m_feat)
        return delta_node_feat, delta_node_vec


class GETAttn(nn.Module):
    """GET middle layer: updates both node_feat and node_vec."""

    def __init__(self, dim=64, num_heads=16, act_fn=None):
        super().__init__()
        if act_fn is None:
            act_fn = nn.GELU()
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.output_proj = nn.Linear(dim, dim * 3)
        self.vec_proj = nn.Linear(dim, dim * 3, bias=False)
        self.layer_norm = nn.LayerNorm(dim)

        self.dim = dim
        self.dim_per_head = dim // num_heads
        self.num_heads = num_heads
        self.attn_act = act_fn

    def forward(self, node_feat: torch.Tensor, edge_feat: torch.Tensor,
                node_vec: torch.Tensor, edge_vec: torch.Tensor,
                row: torch.Tensor, col: torch.Tensor, radial: torch.Tensor,
                natoms: int) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.layer_norm(node_feat)

        qkv = self.qkv_proj(h)
        qkv = qkv.reshape(-1, self.num_heads, self.dim_per_head * 3)
        q = qkv[..., :self.dim_per_head]
        k = qkv[..., self.dim_per_head:2 * self.dim_per_head]
        v = qkv[..., 2 * self.dim_per_head:]
        q_row, k_col, v_col = q[row], k[col], v[col]

        attn = self.attn_act(torch.sum(q_row * k_col, dim=-1)) * radial.unsqueeze(-1)

        input_vec = self.vec_proj(node_vec)
        input_1 = input_vec[..., :self.dim]
        input_2 = input_vec[..., self.dim:2 * self.dim]
        input_3 = input_vec[..., 2 * self.dim:]
        input_dot = (input_1 * input_2).sum(dim=-2)

        m_feat = v_col * edge_feat * attn.unsqueeze(-1)
        m_feat = _scatter_sum(m_feat, row, natoms)
        m_feat = m_feat.reshape(-1, self.dim)

        m_vec = v_col.unsqueeze(-3) * edge_vec
        m_vec = _scatter_sum(m_vec, row, natoms)
        m_vec = m_vec.reshape(-1, 3, self.dim)

        output_feat = self.output_proj(m_feat)
        output_1 = output_feat[..., :self.dim]
        output_2 = output_feat[..., self.dim:2 * self.dim]
        output_3 = output_feat[..., 2 * self.dim:]

        delta_node_feat = input_dot * output_2 + output_3
        delta_node_vec = input_3 * output_1.unsqueeze(-2) + m_vec

        return delta_node_feat, delta_node_vec


class GETEncoder(nn.Module):
    """SE(3)-invariant Graph Equivariant Transformer with optional PBC: per-atom features (B, N_atom, dim)."""

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        dim: int = 64,
        num_heads: int = 16,
        n_layers: int = 4,
        num_rbf: int = 32,
        max_radius: float = 5.0,
        smooth_cutoff: bool = False,
        cutoff_inner: Optional[float] = None,
    ):
        """``smooth_cutoff`` multiplies the radial basis by the cosine cutoff (the output is continuous
        at ``max_radius``; False for models trained without it); ``cutoff_inner`` (needs it) keeps full
        weight up to that radius and tapers to ``max_radius`` (:func:`switch_cutoff`)."""
        super().__init__()
        self.n_atoms = len(atomic_numbers)
        self.dim = dim
        self.num_heads = num_heads
        self.dim_per_head = dim // num_heads
        self.max_radius = max_radius
        self.smooth_cutoff: bool = bool(smooth_cutoff)     # typed for torch.jit.script (CV export)
        if cutoff_inner is not None:
            if not self.smooth_cutoff:
                raise ValueError('cutoff_inner requires smooth_cutoff=True')
            if not 0.0 < float(cutoff_inner) < float(max_radius):
                raise ValueError(f'cutoff_inner must lie in (0, max_radius={max_radius}), got {cutoff_inner}')
        # a flag and a float (0.0 when unused) rather than Optional[float], for torch.jit.script
        self.has_cutoff_inner: bool = cutoff_inner is not None
        self.cutoff_inner: float = 0.0 if cutoff_inner is None else float(cutoff_inner)

        self.register_buffer('atomic_numbers', atomic_numbers)

        act_fn = nn.GELU()

        max_num_elements = int(atomic_numbers.max()) + 1
        self.atom_type_embedding = nn.Embedding(max_num_elements, dim)

        self.distance_expansion = GaussianSmearing(0.0, max_radius, num_rbf, 2.0)
        self.rbf_proj = nn.Sequential(nn.Linear(num_rbf, dim, bias=False), act_fn)

        self.first_attn = GETAttnFirst(dim, num_heads, act_fn)
        self.attns = nn.ModuleList(
            [GETAttn(dim, num_heads, act_fn) for _ in range(n_layers - 1)]
        )

        self.out_norm = nn.LayerNorm(dim)
        self.apply(self._init_weights)

    @property
    def out_dim(self) -> int:
        return self.dim

    @torch.jit.ignore
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor,
                box: Optional[torch.Tensor] = None,
                z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, N, dim) features of ``x`` (B, N*3); ``box`` (B, 3, 3) or None (no PBC).

        ``z`` (N,) overrides the registered atomic numbers, for ragged-N training; exports pass None.
        """
        B = x.shape[0]
        if z is None:
            atomic_numbers = self.atomic_numbers
        else:
            atomic_numbers = z.long().to(x.device)
        n_atoms = int(atomic_numbers.numel())

        pos = x.reshape(B, n_atoms, 3)

        edge_index, edge_dvec, edge_dist = radius_graph_pbc(
            pos, self.max_radius, box,
        )
        row, col = edge_index[0], edge_index[1]

        atom_types_flat = atomic_numbers.repeat(B)
        node_feat = self.atom_type_embedding(atom_types_flat)  # [B*N, dim]

        rbf = self.distance_expansion(edge_dist)
        if self.has_cutoff_inner:
            radial = switch_cutoff(edge_dist, self.cutoff_inner, self.max_radius)
        else:
            radial = cosine_cutoff(edge_dist, self.max_radius)
        if self.smooth_cutoff:
            rbf = rbf * radial.unsqueeze(-1)       # BAMBOO ExpNormalSmearing: cutoff inside the basis
        edge_feat = self.rbf_proj(rbf)
        edge_feat = edge_feat.reshape(-1, self.num_heads, self.dim_per_head)

        coord_diff_norm = edge_dvec / (edge_dist.unsqueeze(-1) + 1e-8)
        edge_vec = edge_feat.unsqueeze(-3) * coord_diff_norm.unsqueeze(-1).unsqueeze(-1)

        n_total = B * n_atoms

        delta_node_feat, delta_node_vec = self.first_attn(
            node_feat, edge_feat, edge_vec, row, col, radial, n_total,
        )
        node_feat = node_feat + delta_node_feat
        node_vec = delta_node_vec

        for attn in self.attns:
            delta_feat, delta_vec = attn(
                node_feat, edge_feat, node_vec, edge_vec,
                row, col, radial, n_total,
            )
            node_feat = node_feat + delta_feat
            node_vec = node_vec + delta_vec

        node_feat = self.out_norm(node_feat)
        return node_feat.reshape(B, n_atoms, self.dim)
