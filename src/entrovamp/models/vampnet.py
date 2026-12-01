"""Per-site VAMPnet for periodic supercells: :class:`PerSiteVAMPNet`.

coords (B, N*3) -> :class:`GETEncoder` -> features (B, N, dim) -> :class:`PerElementHead` ->
``{symbol: (B, N_e, K_e)}`` softmax probabilities. Each element has its own head and K_e; the loss and
the configurational entropy are per element. There is no decoder: ``forward`` is ``encode``.
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .encoder import GETEncoder
from .head import PerElementHead


class PerSiteVAMPNet(nn.Module):
    """Encoder + per-element head, as one scriptable module.

    Config keys: ``atomic_numbers`` and ``num_states_per_element`` (required), ``use_pbc`` (default True),
    ``get`` (:class:`GETEncoder` arguments), ``head_hidden_dim``, ``encoder_type`` (only ``'get'``).
    """

    def __init__(self, config: dict):
        super().__init__()

        if 'atomic_numbers' not in config:
            raise ValueError("config must include 'atomic_numbers'")
        if 'num_states_per_element' not in config:
            raise ValueError("config must include 'num_states_per_element' (dict)")

        encoder_type = config.get('encoder_type', 'get')
        if encoder_type != 'get':
            raise ValueError(
                f"encoder_type={encoder_type!r} is not available: the per-atom-token "
                "transformer arm was removed (no config ever selected it). The "
                "encoder is always the GET graph encoder; use 'get' or omit the key."
            )

        atomic_numbers = config['atomic_numbers']
        if not isinstance(atomic_numbers, torch.Tensor):
            atomic_numbers = torch.tensor(atomic_numbers, dtype=torch.long)
        self.register_buffer('atomic_numbers', atomic_numbers.long())

        self.use_pbc: bool = bool(config.get('use_pbc', True))

        get_cfg = config.get('get', {})
        self.encoder = GETEncoder(
            atomic_numbers=self.atomic_numbers,
            dim=get_cfg.get('dim', 64),
            num_heads=get_cfg.get('num_heads', 16),
            n_layers=get_cfg.get('n_layers', 4),
            num_rbf=get_cfg.get('num_rbf', 32),
            max_radius=get_cfg.get('max_radius', 5.0),
            # absent: False, the non-smooth cutoff of the models trained without it
            smooth_cutoff=get_cfg.get('smooth_cutoff', False),
            # absent: None, the cosine cutoff from 0
            cutoff_inner=get_cfg.get('cutoff_inner', None),
        )

        self.head = PerElementHead(
            atomic_numbers=self.atomic_numbers,
            in_dim=self.encoder.out_dim,
            num_states_per_element=config['num_states_per_element'],
            hidden_dim=config.get('head_hidden_dim', None),
        )

    @property
    def num_states_per_element(self) -> Dict[str, int]:
        return self.head.num_states_per_element

    @property
    def element_symbols(self) -> List[str]:
        return self.head.element_symbols

    @torch.jit.ignore
    def n_atoms_per_element(self) -> Dict[str, int]:
        return self.head.n_atoms_per_element()

    @torch.jit.ignore
    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, x: torch.Tensor,
               box: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """``{symbol: (B, N_e, K_e)}`` probabilities of ``x`` (B, N*3); ``box`` (B, 3, 3) or None (no PBC)."""
        if not self.use_pbc:
            box = None
        features = self.encoder(x, box)                 # (B, N, dim)
        return self.head(features)

    @torch.jit.ignore
    def encode_z(self, x: torch.Tensor, box: Optional[torch.Tensor],
                 z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``encode`` for a per-call supercell ``z`` (ragged-N training; eager-only).

        Separate from ``encode`` so the scripted path never reaches a jit-ignored method.
        """
        if not self.use_pbc:
            box = None
        features = self.encoder(x, box, z=z)
        return self.head.forward_z(features, z)

    def forward(self, x: torch.Tensor,
                box: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Identical to ``encode``."""
        return self.encode(x, box)
