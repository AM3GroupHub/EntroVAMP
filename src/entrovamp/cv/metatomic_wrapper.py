"""The metatomic envelope class :class:`ScalarModel`; importing it needs metatomic and metatensor.

A module of its own, imported only by :func:`entrovamp.cv.export.export_metatomic`: TorchScript resolves
annotation names against the defining module's globals, so the class cannot be built inside a function.
No ``from __future__ import annotations``: metatomic checks ``forward``'s annotations as real types.
"""
from typing import Dict, List, Optional

import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, NeighborListOptions, System


class ScalarModel(torch.nn.Module):
    """metatomic wrapper: features = ``cv(positions, cell)``, one scalar per system."""

    def __init__(self, cv: torch.nn.Module):
        super().__init__()
        self.cv = cv

    def requested_neighbor_lists(self) -> List[NeighborListOptions]:
        # the encoder builds its own minimum-image graph
        return torch.jit.annotate(List[NeighborListOptions], [])

    def forward(self, systems: List[System], outputs: Dict[str, ModelOutput],
                selected_atoms: Optional[Labels] = None) -> Dict[str, TensorMap]:
        results: Dict[str, TensorMap] = {}
        for name in outputs.keys():
            if name != "features" and name != "feature":
                continue
            dtype = systems[0].positions.dtype
            device = systems[0].positions.device
            values = torch.zeros(len(systems), 1, dtype=dtype, device=device)
            for i, system in enumerate(systems):
                pos = system.positions.to(torch.float64)
                cell = system.cell.to(torch.float64)
                # PLUMED's setup probe passes a zero cell, which inv(cell) cannot take: a placeholder
                if torch.abs(torch.det(cell)) < 1e-6:
                    cv = torch.zeros((), dtype=torch.float64, device=pos.device)
                else:
                    cv = self.cv(pos, cell)
                values[i, 0] = cv.to(dtype)

            # labels on the values' device: metatensor refuses CPU labels beside CUDA values
            samples_idx = torch.arange(len(systems), dtype=torch.int32,
                                       device=device).reshape(-1, 1)
            one_idx = torch.zeros((1, 1), dtype=torch.int32, device=device)
            block = TensorBlock(
                values=values,
                samples=Labels(["system"], samples_idx),
                components=torch.jit.annotate(List[Labels], []),
                properties=Labels(["cv"], one_idx),
            )
            results[name] = TensorMap(keys=Labels(["_"], one_idx), blocks=[block])
        return results
