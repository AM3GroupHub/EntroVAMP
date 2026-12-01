r"""The path-CV recalibration: a straight path between two basin anchors in the plane of two CVs.

With $N_x, N_y$ the ceilings $-\ln\epsilon$ of the two CVs::

    A = (a_x / N_x, a_y / N_y),  B = (b_x / N_x, b_y / N_y)   the two anchors, normalised
    u = (B - A) / |B - A|,  n = u rotated by +90 deg = (-u_y, u_x)
    s_path = u . (norm(cv) - A)  ->  COMBINE COEFFICIENTS (u_x/N_x, u_y/N_y),
                                     PARAMETERS = the start anchor, raw
    s_perp = n . (norm(cv) - A)  ->  COEFFICIENTS (n_x/N_x, n_y/N_y), the same PARAMETERS
    SIGMA  = sqrt((c_x sd_x)^2 + (c_y sd_y)^2) / 3, sd of the START basin
    kappa_from_rule = k_B T / (overshoot * half_width)^2   (1 k_B T at the overshoot)
    kappa = kappa_round * round(kappa_from_rule / kappa_round)

The tube half-width is an input (it enters the walls and kappa only).
"""
from __future__ import annotations

import math
from typing import TypedDict

import numpy as np

from .._refusal import ConfigKeyError

__all__ = ["PathCalibration", "recalibrate"]


class PathCalibration(TypedDict):
    """One path's numbers as plain floats and lists; ``combine_path`` and ``combine_perp`` are
    ``{"COEFFICIENTS": [c_x, c_y], "PARAMETERS": [p_x, p_y]}``."""
    corner_A_norm: list[float]
    corner_B_norm: list[float]
    u: list[float]
    n: list[float]
    path_length_norm: float
    combine_path: dict[str, list[float]]
    combine_perp: dict[str, list[float]]
    sigma_path: float
    kappa_from_rule: float
    kappa: float


def _positive(value, what: str) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a positive finite number, got {value!r}")
    return v


def recalibrate(anchors: dict[str, dict[str, float]], sds: dict[str, dict[str, float]],
                ceilings: dict[str, float], start: str, end: str, x: str, y: str,
                half_width: float, temperature: float, kB: float, *,
                overshoot: float, kappa_round: float) -> PathCalibration:
    """The path from basin ``start`` to basin ``end`` in the (``x``, ``y``) plane.

    ``anchors[basin][cv]`` is a basin's mean of a CV, ``sds`` its sd (the start basin's is used),
    ``ceilings[cv]`` its $-\\ln\\epsilon$; ``kB`` is in the walls' energy unit per kelvin; ``overshoot``
    and ``kappa_round`` are the export config's ``kappa_rule: {overshoot, round_to}``.
    """
    if start == end:
        raise ValueError(f"a path needs two different ends, got {start!r} twice")
    if x == y:
        raise ValueError(f"a path needs two different CVs, got {x!r} twice")
    for basin in (start, end):
        if basin not in anchors:
            raise ConfigKeyError(f"no anchor for basin {basin!r} (have {sorted(anchors)})")
        for cv in (x, y):
            if cv not in anchors[basin]:
                raise ConfigKeyError(f"anchor {basin!r} has no CV {cv!r}")
    if start not in sds or x not in sds[start] or y not in sds[start]:
        raise ConfigKeyError(f"sds needs the start basin {start!r}'s {x!r} and {y!r}")
    norms = (_positive(ceilings[x], f"ceiling of {x}"), _positive(ceilings[y], f"ceiling of {y}"))
    hw = _positive(half_width, "half_width")
    T = _positive(temperature, "temperature")
    kb = _positive(kB, "kB")
    over = _positive(overshoot, "overshoot")
    step = _positive(kappa_round, "kappa_round")

    a_raw = (float(anchors[start][x]), float(anchors[start][y]))
    b_raw = (float(anchors[end][x]), float(anchors[end][y]))
    A = np.array([a_raw[0] / norms[0], a_raw[1] / norms[1]])
    B = np.array([b_raw[0] / norms[0], b_raw[1] / norms[1]])
    d = B - A
    length = float(np.linalg.norm(d))
    if not length > 0:
        raise ValueError(f"the anchors of {start!r} and {end!r} coincide in ({x}, {y})")
    u = d / length
    n = np.array([-u[1], u[0]])
    c_path = np.array([u[0] / norms[0], u[1] / norms[1]])
    c_perp = np.array([n[0] / norms[0], n[1] / norms[1]])
    sd_a = (float(sds[start][x]), float(sds[start][y]))
    sigma = math.sqrt((c_path[0] * sd_a[0]) ** 2 + (c_path[1] * sd_a[1]) ** 2) / 3.0
    kt = kb * T
    kappa_rule = kt / (over * hw) ** 2
    return PathCalibration(
        corner_A_norm=A.tolist(), corner_B_norm=B.tolist(), u=u.tolist(), n=n.tolist(),
        path_length_norm=length,
        combine_path={"COEFFICIENTS": c_path.tolist(), "PARAMETERS": list(a_raw)},
        combine_perp={"COEFFICIENTS": c_perp.tolist(), "PARAMETERS": list(a_raw)},
        sigma_path=sigma, kappa_from_rule=kappa_rule,
        kappa=step * round(kappa_rule / step))
