"""Per-site VAMPnet: GET encoder, per-element softmax head, VAMP scores.

A trained model scripts as-is (TorchScript), so it exports as a collective variable.
"""

from .encoder import GETEncoder, radius_graph_pbc
from .feature_head import (FeatureHead, FeatureStateModel, load_feature_head,
                           read_feature_head)
from .head import PerElementHead
from .vamp_scores import (
    build_timelagged_pairs,
    compute_vamp2_score,
    compute_vampe_score,
)
from .vampnet import PerSiteVAMPNet

# The lightning modules are resolved lazily (__getattr__ below): `entrovamp.cv` imports this package
# in the CV-export environment, which has no lightning (docs/env_es.md).

__all__ = [
    "FeatureHead",
    "FeatureHeadModule",
    "FeatureStateModel",
    "load_feature_head",
    "read_feature_head",
    "GETEncoder",
    "radius_graph_pbc",
    "PerElementHead",
    "PerSiteVAMPNet",
    "PerSiteVAMPNetModule",
    "compute_vamp2_score",
    "compute_vampe_score",
    "build_timelagged_pairs",
]


def __getattr__(name: str):
    """Resolve the lightning-dependent export on first use (PEP 562)."""
    if name == "PerSiteVAMPNetModule":
        from .lit_module import PerSiteVAMPNetModule
        return PerSiteVAMPNetModule
    if name == "FeatureHeadModule":
        from .lit_module import FeatureHeadModule
        return FeatureHeadModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Keep the lazily resolved names visible to ``dir()``."""
    return sorted(__all__)
