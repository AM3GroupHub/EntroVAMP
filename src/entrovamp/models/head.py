"""Per-element softmax classification head: :class:`PerElementHead`.

Each atom's invariant feature goes through its element's head: ``forward`` returns
``{symbol: (B, N_e, K_e)}`` probabilities, ``logits`` the same before the softmax (the CV export's
input). An element present but not configured is graph context only: no head, no loss term.
"""

from typing import Dict, List, Mapping, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# Symbol <-> atomic number; an element not listed is named "Z<num>".
_SYMBOL_TO_Z = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5,
    'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
    'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17,
    'K': 19, 'Ca': 20, 'Ti': 22, 'Fe': 26, 'Cu': 29, 'Zn': 30,
    'Ga': 31, 'Ge': 32, 'Br': 35, 'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40,
    'Ag': 47, 'I': 53, 'Cs': 55, 'Ba': 56, 'Hf': 72, 'Pt': 78, 'Au': 79,
    'Hg': 80, 'Pb': 82,
}
_Z_TO_SYMBOL = {v: k for k, v in _SYMBOL_TO_Z.items()}


def _resolve_element_key(key: Union[str, int]) -> int:
    """Resolve config key (symbol like 'Ag' or atomic number 47) to atomic number."""
    if isinstance(key, int):
        return key
    if isinstance(key, str):
        if key in _SYMBOL_TO_Z:
            return _SYMBOL_TO_Z[key]
        if key.startswith('Z') and key[1:].isdigit():
            return int(key[1:])
        try:
            return int(key)
        except ValueError:
            pass
    raise ValueError(f"Cannot resolve element key {key!r} to atomic number")


def _symbol_for(z: int) -> str:
    """Atomic number -> human symbol; 'Z<num>' fallback for unknown elements."""
    return _Z_TO_SYMBOL.get(int(z), f'Z{int(z)}')


class PerElementHead(nn.Module):
    """Element-routed softmax classifier over (B, N, in_dim) features; ``num_states_per_element`` maps a
    symbol or atomic number to K_e, ``hidden_dim`` None gives a Linear head, else a 2-layer MLP."""

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        in_dim: int,
        num_states_per_element: Mapping[Union[str, int], int],
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        atomic_numbers = atomic_numbers.long()
        self.register_buffer('atomic_numbers', atomic_numbers)

        z_to_k = {}
        for raw_key, k in num_states_per_element.items():
            z = _resolve_element_key(raw_key)
            z_to_k[z] = int(k)

        # heads only for elements both present and configured; the rest are graph context
        present_z = sorted(set(atomic_numbers.tolist()))
        configured_z = set(z_to_k.keys())
        extra = sorted(z for z in configured_z if z not in present_z)
        if extra:
            symbols = [_symbol_for(z) for z in extra]
            raise ValueError(
                f"num_states_per_element has entries for elements NOT present "
                f"in the supercell: {symbols} (Z={extra}); present elements "
                f"are {[_symbol_for(z) for z in present_z]}"
            )
        head_zs = [z for z in present_z if z in configured_z]
        self.element_symbols: List[str] = [_symbol_for(z) for z in head_zs]
        self.element_zs: List[int] = head_zs
        self.num_states_per_element: Dict[str, int] = {
            _symbol_for(z): z_to_k[z] for z in head_zs
        }

        for symbol, z in zip(self.element_symbols, self.element_zs):
            mask = (atomic_numbers == z)
            self.register_buffer(f'_mask_{symbol}', mask, persistent=False)

        # scriptable form of the masks: one flat index buffer, (start, count) slices keyed by symbol
        starts: Dict[str, int] = {}
        counts: Dict[str, int] = {}
        flat: List[torch.Tensor] = []
        cursor = 0
        for symbol, z in zip(self.element_symbols, self.element_zs):
            idx = (atomic_numbers == z).nonzero().flatten().long()
            starts[symbol] = cursor
            counts[symbol] = int(idx.numel())
            cursor += int(idx.numel())
            flat.append(idx)
        self._idx_start: Dict[str, int] = starts
        self._idx_count: Dict[str, int] = counts
        self.register_buffer(
            '_flat_index',
            torch.cat(flat) if len(flat) > 0 else torch.zeros(0, dtype=torch.long),
            persistent=False,
        )

        heads = {}
        for symbol, z in zip(self.element_symbols, self.element_zs):
            k_e = z_to_k[z]
            if hidden_dim is None:
                heads[symbol] = nn.Linear(in_dim, k_e)
            else:
                heads[symbol] = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, k_e),
                )
        self.heads = nn.ModuleDict(heads)

    @torch.jit.ignore
    def n_atoms_per_element(self) -> Dict[str, int]:
        """Number of atoms of each element in the supercell."""
        out = {}
        for symbol in self.element_symbols:
            mask = getattr(self, f'_mask_{symbol}')
            out[symbol] = int(mask.sum().item())
        return out

    def _element_index(self, symbol: str) -> torch.Tensor:
        """Atom indices (ascending) of the element with this symbol."""
        return self._flat_index.narrow(
            0, self._idx_start[symbol], self._idx_count[symbol]
        )

    def _routed(self, features: torch.Tensor,
                softmax: bool) -> Dict[str, torch.Tensor]:
        """Routing shared by forward() (softmax=True) and logits(); atoms and head looked up by symbol."""
        out: Dict[str, torch.Tensor] = {}
        for symbol, head in self.heads.items():
            h_e = features.index_select(1, self._element_index(symbol))  # (B, N_e, in_dim)
            z = head(h_e)                                                # (B, N_e, K_e)
            if softmax:
                out[symbol] = F.softmax(z, dim=-1)
            else:
                out[symbol] = z
        return out

    @torch.jit.ignore
    def routed_z(self, features: torch.Tensor, z: torch.Tensor,
                 softmax: bool) -> Dict[str, torch.Tensor]:
        """Eager-only routing for a per-call supercell ``z`` (ragged-N training); equal to the buffer path
        when ``z`` is the buffer."""
        z = z.long()
        if features.shape[1] != z.numel():
            raise ValueError(
                f"features has {features.shape[1]} atoms but z has {z.numel()}; "
                f"routing would select the wrong atoms")
        out: Dict[str, torch.Tensor] = {}
        for symbol, head in self.heads.items():
            z_e = _resolve_element_key(symbol)
            idx = (z == z_e).nonzero().flatten().to(features.device)
            h_e = features.index_select(1, idx)
            logits = head(h_e)
            out[symbol] = F.softmax(logits, dim=-1) if softmax else logits
        return out

    @torch.jit.ignore
    def forward_z(self, features: torch.Tensor, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Softmax probabilities for a per-call ``z`` (eager-only)."""
        return self.routed_z(features, z, True)

    @torch.jit.ignore
    def logits_z(self, features: torch.Tensor, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Pre-softmax activations for a per-call ``z`` (eager-only)."""
        return self.routed_z(features, z, False)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``{symbol: (B, N_e, K_e)}`` softmax probabilities of (B, N_atom, in_dim) features."""
        return self._routed(features, True)

    @torch.jit.export
    def logits(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Pre-softmax activations ``{symbol: (B, N_e, K_e)}``, same routing as forward().

        Exported explicitly: forward does not call it, and the CV export needs it in the scripted head.
        """
        return self._routed(features, False)
