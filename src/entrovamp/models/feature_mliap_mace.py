"""The biased ML-IAP model on MACE: :class:`FeatureBiasedMACE`, and :func:`build`.

Needs ``mace-torch`` and ``e3nn``, which the package does not depend on: only the MD engine's Python
(``docs/env_es.md``) and ``scripts/build_feature_mliap.py`` under it import this module. The model file
pickles references to the modules in :data:`RUNTIME_MODULES`, not their code, so the engine runs the
checkout's code at launch; the build manifest records those modules' SHA-256. Against the research
``MLESModel`` / ``build`` it was ported from, the headed element is an argument and ``build`` takes the
head and the floored references as objects.
"""
from __future__ import annotations

import os

import torch

try:
    from e3nn import o3
    from mace.calculators.lammps_mliap_mace import LAMMPS_MLIAP_MACE
except ImportError as exc:
    raise ImportError(
        f"entrovamp.models.feature_mliap_mace needs mace-torch and e3nn ({exc.name} is "
        "missing): run it under the MD engine's ML-IAP Python (env/setup_mliap_env.sh, "
        "docs/env_es.md), as experiments/es_agi/run/08_mliap_latent.sh does") from exc

from .feature_mliap import BiasStack, FeatureBiasMixin, FeatureFlooredKLCV

#: the package modules the model file's pickle resolves at load time (for the manifest)
RUNTIME_MODULES = ("models/feature_mliap_mace.py", "models/feature_mliap.py",
                   "models/feature_head.py", "cv/floored_kl.py", "cv/deck.py",
                   "cv/metad.py")


def scalar_columns(model) -> torch.Tensor:
    """Indices of the invariant (0e) channels in a MACE model's ``node_feats`` (what the head reads)."""
    cols, offset = [], 0
    for prod in model.products:
        irreps = o3.Irreps(str(prod.linear.irreps_out))
        for mul, ir in irreps:
            width = mul * ir.dim
            if ir == o3.Irrep("0e"):
                cols.append(torch.arange(offset, offset + width))
            offset += width
    return torch.cat(cols).long()


class FeatureBiasedMACE(FeatureBiasMixin, LAMMPS_MLIAP_MACE):
    """A MACE ML-IAP export whose force call adds the bias of a :class:`BiasStack` on its own invariant
    features of the ``symbol`` atoms; ``bias=None`` is the stock potential."""

    def __init__(self, base: LAMMPS_MLIAP_MACE, bias: BiasStack | None = None,
                 symbol: str = "Ag"):
        if not isinstance(base, LAMMPS_MLIAP_MACE):
            raise TypeError(f"base must be a LAMMPS_MLIAP_MACE, got {type(base).__name__}")
        self._adopt(base, bias, scalar_columns(base.model.model), symbol)


def build(base_path, head, log_q_eps, labels, symbol: str,
          out_path=None) -> FeatureBiasedMACE:
    """The biased model on the ML-IAP export at ``base_path``: ``head`` with the floored references
    ``log_q_eps`` ((n, K) or {label: (K,)}) for the CV ``labels``, on the ``symbol`` atoms; saved to
    ``out_path`` (what ``pair_style mliap unified`` loads) when given."""
    base = torch.load(str(base_path), map_location="cpu", weights_only=False)
    bias = BiasStack(FeatureFlooredKLCV(head, log_q_eps, labels))
    model = FeatureBiasedMACE(base, bias=bias, symbol=symbol)
    if out_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        torch.save(model, str(out_path))
    return model
