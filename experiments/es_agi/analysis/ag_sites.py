"""Ag site geometry and anti-site occupation of one AgI frame.

Ported from the authors' research code (``ag_site_classes``, ``antisite_fraction``, and its
cuts); distances through
:func:`acna.min_image_dists`, the same minimum-image arithmetic as the source's ``min_image_dist``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: A tetrahedral Ag has exactly 4 I within this distance (A).
TETRA_CUT = 3.2
#: An octahedral Ag (not tetrahedral) has exactly 6 I within this distance (A).
OCTA_CUT = 3.5
#: An anti-site Ag has another Ag within this distance (A).
ANTISITE_CUT = 3.4


def _acna():
    """The sibling analysis/acna.py, loaded by path under this module's prefix."""
    import importlib.util
    import sys
    name = (__name__.rpartition(".")[0] or "_es_analysis") + ".acna"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("acna.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def site_classes(cell, ag, iod) -> np.ndarray:
    """Per Ag: "tetrahedral", "octahedral" or "other" (``cell`` (3, 3) row vectors)."""
    d = _acna().min_image_dists(cell, ag, iod)
    n_tet = (d < TETRA_CUT).sum(axis=1)
    n_oct = (d < OCTA_CUT).sum(axis=1)
    cls = np.full(len(ag), "other", dtype=object)
    cls[n_tet == 4] = "tetrahedral"
    cls[(cls == "other") & (n_oct == 6)] = "octahedral"
    return cls


def antisite_fraction(cell, ag) -> float:
    """Fraction of Ag with another Ag closer than :data:`ANTISITE_CUT`."""
    d = _acna().min_image_dists(cell, ag, ag, self_pairs=True)
    return float((d < ANTISITE_CUT).any(axis=1).mean())


def site_fractions(cell, ag, iod) -> dict:
    """Tetrahedral, octahedral and other shares of the Ag, and the anti-site fraction."""
    cls = site_classes(cell, ag, iod)
    return {"tetrahedral": float((cls == "tetrahedral").mean()),
            "octahedral": float((cls == "octahedral").mean()),
            "other": float((cls == "other").mean()),
            "antisite": antisite_fraction(cell, ag)}
