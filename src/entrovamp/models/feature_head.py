"""A state head on precomputed per-atom features: standardise, a small MLP, logits (:class:`FeatureHead`).

The module names ``body`` and ``linear`` are the research trainer's, so its ``head.pt`` state dict
(``mu``, ``sd``, ``body.0.weight``, ..., ``linear.bias``) loads with ``strict=True``.
:class:`FeatureStateModel` lets the joint Lightning module drive a feature head as it drives the GNN.
"""
from pathlib import Path
from typing import Dict, List, Sequence, Union

import torch
from torch import nn

from .head import _resolve_element_key, _symbol_for

#: floor of the standardisation divisor: a constant channel must not divide by zero
SD_FLOOR = 1e-6


class FeatureHead(nn.Module):
    """``logits = Linear([Linear, SiLU] x len(hidden) ((x - mu) / max(sd, sd_floor)))``.

    ``mu``, ``sd``: per-channel train-split mean and population sd (F,), buffers; ``hidden=()`` is linear.
    """

    def __init__(self, mu: torch.Tensor, sd: torch.Tensor, K: int,
                 hidden: Sequence[int] = (), sd_floor: float = SD_FLOOR):
        super().__init__()
        mu = torch.as_tensor(mu, dtype=torch.float32).reshape(-1)
        sd = torch.as_tensor(sd, dtype=torch.float32).reshape(-1)
        if mu.shape != sd.shape:
            raise ValueError(f"mu {tuple(mu.shape)} and sd {tuple(sd.shape)} differ")
        hidden = tuple(int(w) for w in hidden)
        if any(w <= 0 for w in hidden):
            raise ValueError(f"hidden widths must be positive, got {hidden}")
        if not float(sd_floor) > 0.0:
            raise ValueError(f"sd_floor must be > 0, got {sd_floor!r}")
        self.register_buffer("mu", mu.clone())
        self.register_buffer("sd", sd.clone())
        self.K = int(K)
        self.hidden = hidden
        self.sd_floor = float(sd_floor)
        layers: List[nn.Module] = []
        prev = mu.numel()
        for w in hidden:
            layers += [nn.Linear(prev, w), nn.SiLU()]
            prev = w
        self.body = nn.Sequential(*layers)
        self.linear = nn.Linear(prev, self.K)

    @property
    def dim(self) -> int:
        return int(self.mu.numel())

    @torch.no_grad()
    def set_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        """Write the standardisation buffers (e.g. from ``feature_stats``)."""
        mu = torch.as_tensor(mu, dtype=self.mu.dtype).reshape(-1)
        sd = torch.as_tensor(sd, dtype=self.sd.dtype).reshape(-1)
        if mu.shape != self.mu.shape or sd.shape != self.sd.shape:
            raise ValueError(f"stats of shape {tuple(mu.shape)}/{tuple(sd.shape)} for a "
                             f"head of {self.dim} channels")
        self.mu.copy_(mu)
        self.sd.copy_(sd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., F) -> logits (..., K)."""
        z = (x - self.mu) / self.sd.clamp_min(self.sd_floor)
        return self.linear(self.body(z))


def n_params(module: nn.Module) -> int:
    """Trainable parameters (mu / sd are buffers and do not count)."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def read_feature_head(path: Union[str, Path],
                      map_location: Union[str, torch.device] = "cpu") -> dict:
    """``{'state_dict', 'K', 'hidden', 'sd_floor', 'classes', 'data'}`` of a feature head.

    Reads a research trainer ``head.pt`` or the checkpoint ``entrovamp train`` writes for
    ``model.encoder_type: features``; ``classes`` (state-index lists) is None and ``data`` {} if unrecorded.
    """
    ckpt = torch.load(str(path), map_location=map_location, weights_only=True)
    if "mu" in ckpt and "state_dict" in ckpt and "K" in ckpt:
        cfg = ckpt.get("config") or {}
        counts = ckpt.get("partition") or (cfg.get("train") or {}).get("state_partition")
        classes, start = None, 0
        if counts is not None:
            classes = []
            for n in counts:
                classes.append(list(range(start, start + int(n))))
                start += int(n)
        return {"state_dict": ckpt["state_dict"], "K": int(ckpt["K"]),
                "hidden": tuple(ckpt.get("hidden") or ()), "classes": classes,
                "sd_floor": float((cfg.get("model") or {}).get("sd_floor", SD_FLOOR)),
                "data": dict(cfg.get("data") or {})}
    hp, state = ckpt.get("hyper_parameters") or {}, ckpt.get("state_dict") or {}
    if hp.get("encoder_type") != "features" or "model.head.mu" not in state:
        raise ValueError(f"{path} is neither a feature head's head.pt (mu, sd, K, "
                         f"state_dict) nor a checkpoint `entrovamp train` wrote with "
                         f"model.encoder_type: features")
    feat, nspe = hp.get("features") or {}, hp.get("num_states_per_element") or {}
    partition = (hp.get("loss") or {}).get("phase_partition")
    run_cfg = Path(path).resolve().parent.parent / "training_config.yaml"
    data = {}
    if run_cfg.is_file():
        import yaml
        data = dict((yaml.safe_load(run_cfg.read_text()) or {}).get("data") or {})
    return {"state_dict": {k[len("model.head."):]: v for k, v in state.items()
                           if k.startswith("model.head.")},
            "K": int(next(iter(nspe.values()))), "hidden": tuple(feat.get("hidden") or ()),
            "sd_floor": float(feat.get("sd_floor", SD_FLOOR)), "data": data,
            "classes": (None if partition is None
                        else [[int(s) for s in c] for c in partition])}


def load_feature_head(path: Union[str, Path],
                      map_location: Union[str, torch.device] = "cpu") -> FeatureHead:
    """A :class:`FeatureHead` in eval mode from a file :func:`read_feature_head` reads (``strict=True``)."""
    rec = read_feature_head(path, map_location)
    sd = rec["state_dict"]
    head = FeatureHead(sd["mu"], sd["sd"], K=rec["K"], hidden=rec["hidden"],
                       sd_floor=rec["sd_floor"])
    head.load_state_dict(sd, strict=True)
    return head.eval()


class FeatureStateModel(nn.Module):
    """A :class:`FeatureHead` behind the interface ``PerSiteVAMPNetModule`` drives, for one element.

    ``x`` is (B, N, F) features of that element's atoms; ``box`` and ``z`` are unused. ``mu`` / ``sd`` start
    at 0 / 1 until the runner sets the train-split stats. Config: ``num_states_per_element``, ``features``.
    """

    def __init__(self, config: dict):
        super().__init__()
        nspe = dict(config.get("num_states_per_element") or {})
        if len(nspe) != 1:
            raise ValueError(
                f"a feature head models one element (its rows of the feature file); "
                f"num_states_per_element is {nspe}")
        (key, k), = nspe.items()
        self.element_z = _resolve_element_key(key)
        symbol = _symbol_for(self.element_z)
        feat = dict(config.get("features") or {})
        if "dim" not in feat:
            raise ValueError("model.features.dim (the feature width) is required")
        dim = int(feat["dim"])
        self.head = FeatureHead(torch.zeros(dim), torch.ones(dim), K=int(k),
                                hidden=tuple(feat.get("hidden") or ()),
                                sd_floor=float(feat.get("sd_floor", SD_FLOOR)))
        self.element_symbols: List[str] = [symbol]
        self.num_states_per_element: Dict[str, int] = {symbol: int(k)}
        z = config.get("atomic_numbers")
        self._n_atoms = int(torch.as_tensor(z).numel()) if z is not None else 0

    def n_atoms_per_element(self) -> Dict[str, int]:
        return {self.element_symbols[0]: self._n_atoms}

    def get_num_parameters(self) -> int:
        return n_params(self)

    def encode_z(self, x: torch.Tensor, box, z) -> Dict[str, torch.Tensor]:
        """(B, N, F) features -> {symbol: (B, N, K) softmax}; ``box`` and ``z`` unused."""
        return {self.element_symbols[0]: torch.softmax(self.head(x), dim=-1)}

    def forward(self, x: torch.Tensor, box=None) -> Dict[str, torch.Tensor]:
        return self.encode_z(x, box, None)
