"""The softmax-entropy collective variable: :class:`SoftmaxEntropyCV`, :func:`build_entropy_cv`.

    CV = mean_i H_i,   H_i = -sum_k p_ik log p_ik,   p_i = softmax(logits_i)

Bounded in [0, log K] (nats); low is ordered, high disordered.
"""
# No `from __future__ import annotations`: TorchScript cannot resolve stringified class attribute annotations.
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wrappers import EncoderLogits, load_encoder_logits


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-row Shannon entropy of ``softmax(logits)``, in nats: (..., K) -> (...).

    Through ``log_softmax``, which stays finite where ``log(softmax)`` underflows to ``-inf``.
    """
    p = torch.softmax(logits, dim=-1)
    logp = F.log_softmax(logits, dim=-1)
    return -(p * logp).sum(dim=-1)


class SoftmaxEntropyCV(nn.Module):
    """Mean per-atom softmax entropy, nats: ``forward(positions (N, 3) f64, cell (3, 3) f64) -> 0-d f64``.

    The attribute name ``encoder_logits`` is where the metatomic exporter reads the graph cutoff.
    """

    n_states: int
    log_k: float

    def __init__(self, encoder_logits: EncoderLogits, n_states: int):
        super().__init__()
        self.encoder_logits = encoder_logits
        self.n_states = int(n_states)
        self.log_k = math.log(float(n_states))          # the hard upper bound

    def logits(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """Per-atom pre-softmax logits (N, K) -- the raw read-out."""
        return self.encoder_logits(positions, cell)

    def probabilities(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """Per-atom soft state assignment (N, K), rows summing to 1."""
        return torch.softmax(self.encoder_logits(positions, cell), dim=-1)

    def per_atom(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """Per-atom softmax entropy (N,), each in [0, log K]."""
        return softmax_entropy(self.encoder_logits(positions, cell))

    def forward(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        return self.per_atom(positions, cell).mean()


def build_entropy_cv(ckpt_path: str | Path, symbol: str, n_states: int,
                     device: str = "cpu") -> SoftmaxEntropyCV:
    """Trained checkpoint -> frozen float64 CV, ready to export."""
    cv = SoftmaxEntropyCV(load_encoder_logits(ckpt_path, symbol=symbol, device=device),
                          n_states=n_states)
    cv = cv.double().to(device).eval()
    for p in cv.parameters():
        p.requires_grad_(False)
    return cv
