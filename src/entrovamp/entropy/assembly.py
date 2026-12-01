"""S_config assembly (paper Eq. 8): the sieve between S_atom and S_loc per element, then the composition sum.
With Delta = S_pool - S_atom, S_loc is reported when Delta / S_pool > 0.003 and R * Delta > 0.01 J/(K mol),
else S_atom; S_config = sum_e w_e S_config^(e). Inputs and outputs in nats."""
from __future__ import annotations

from ..constants import R_GAS
from .core import SIEVE_FLOOR_J, SIEVE_THRESH


def s_config_element(
    s_atom_nats: float,
    s_pool_nats: float,
    s_loc_nats: float,
    thresh: float = SIEVE_THRESH,
    floor_J: float = SIEVE_FLOOR_J,
    decision: tuple[float, float] | None = None,
) -> dict:
    """Per-element S_config (nats) from the report window's estimates; the verdict uses ``decision``
    = (S_atom, S_pool) of the decision window when given, else the report pair. Returns S_config_nats,
    estimator ("S_loc" or "S_atom"), ratio (Delta / S_pool) and gap_J (R * Delta) of the verdict's window."""
    d_atom, d_pool = decision if decision is not None else (s_atom_nats, s_pool_nats)
    delta = max(d_pool - d_atom, 0.0)
    ratio = delta / d_pool if d_pool > 1e-12 else 0.0
    gap_J = delta * R_GAS
    use_loc = (ratio > thresh) and (gap_J > floor_J)
    return {
        "S_config_nats": float(s_loc_nats if use_loc else s_atom_nats),
        "estimator": "S_loc" if use_loc else "S_atom",
        "ratio": float(ratio),
        "gap_J": float(gap_J),
    }


def s_config_total(per_element: dict[str, dict], weights: dict[str, float]) -> float:
    """Composition-weighted total in nats, per atom of the compound; ``weights`` are atom fractions
    summing to 1 over the elements of ``per_element`` (a K = 1 element contributes zero but needs one)."""
    missing = set(per_element) - set(weights)
    if missing:
        raise KeyError(f"no composition weight for element(s): {sorted(missing)}")
    total_w = sum(weights[e] for e in per_element)
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(
            f"composition weights over the supplied elements must sum to 1, got {total_w}")
    return float(sum(weights[e] * rec["S_config_nats"] for e, rec in per_element.items()))
