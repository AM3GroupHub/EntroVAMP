"""Frozen encoder + head as a collective variable: :class:`EncoderLogits`, :func:`load_encoder_logits`.

The loader does not import lightning (the export environment has none): the architecture is rebuilt from
the checkpoint's own ``hyper_parameters``.
"""
# No `from __future__ import annotations`: TorchScript cannot resolve stringified class attribute annotations.
from pathlib import Path

import torch
import torch.nn as nn

from ..models import PerSiteVAMPNet


class EncoderLogits(nn.Module):
    """Frozen encoder + head -> pre-softmax logits of one element.

    ``forward(positions (N, 3) float64, cell (3, 3) float64) -> (N_e, K) float64``
    """

    symbol: str
    cutoff: float

    def __init__(self, encoder: nn.Module, head: nn.Module, symbol: str):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.symbol = symbol
        # interaction range of the graph, Angstrom (engines build their neighbour lists from it)
        self.cutoff = float(getattr(encoder, "max_radius", 5.0))

    def forward(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        x = positions.reshape(1, -1)                 # (1, N*3)
        box = cell.reshape(1, 3, 3)                  # (1, 3, 3)
        features = self.encoder(x, box)              # (1, N, dim)
        return self.head.logits(features)[self.symbol].squeeze(0)


def load_encoder_logits(ckpt_path: str | Path, symbol: str,
                        device: str = "cpu") -> EncoderLogits:
    """Load a Lightning checkpoint as a frozen :class:`EncoderLogits` (parameters without gradients)."""
    ckpt_path = Path(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "hyper_parameters" not in ckpt or "state_dict" not in ckpt:
        raise KeyError(
            f"{ckpt_path} has keys {sorted(ckpt)[:8]}...; expected a Lightning "
            f"checkpoint with 'hyper_parameters' and 'state_dict'")

    model = PerSiteVAMPNet(dict(ckpt["hyper_parameters"]))
    prefix = "model."
    weights = {k[len(prefix):]: v for k, v in ckpt["state_dict"].items()
               if k.startswith(prefix)}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    # non-persistent buffers are rebuilt by __init__; anything else missing is a mismatch
    hard_missing = [k for k in missing
                    if not (k.startswith("head._mask_") or k == "head._flat_index")]
    if hard_missing or unexpected:
        raise RuntimeError(
            f"{ckpt_path} does not match the architecture in its own config: "
            f"missing={hard_missing}, unexpected={unexpected}")

    if symbol not in model.element_symbols:
        raise KeyError(
            f"checkpoint has heads for {list(model.element_symbols)}, not {symbol!r}")

    cv = EncoderLogits(model.encoder, model.head, symbol=symbol)
    cv.to(device).eval()
    for p in cv.parameters():
        p.requires_grad_(False)
    return cv
