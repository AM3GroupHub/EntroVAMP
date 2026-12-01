r"""The product of a biased AgI run as the paper defines it, from its stacking sequence.

The rule (the manuscript's Supplemental Material, "Products" and tab:es_products): the
stacking of the close-packed iodine layers in five frames 5-50 ps after the first conversion;
"the shortest repeating sequence of h and c found most often among the five frames classifies
the run as beta if all layers are h, as gamma if all are c, and as stacking-disordered
otherwise"; a run that never converts is "no conversion". The unit is the verdict's
``repeat_unit_seen``; a converted run with no unit or a tied mode is an error, not a class.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

#: The four classes, in the column order of the manuscript's tab:es_products
#: (stacking-disordered, beta, gamma, no conversion).
CLASSES = ("sd", "beta", "gamma", "none")


def _sibling(name: str):
    """A sibling analysis module, loaded by path under this module's own prefix
    (see analysis/census.py::_sibling)."""
    import importlib.util
    import sys
    prefix = __name__.rpartition(".")[0] or "_es_analysis"
    full = f"{prefix}.{name}"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            full, Path(__file__).with_name(f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[full]


def product_class(first_conversion_ps: Optional[float], stacking: dict) -> str:
    """``beta`` / ``gamma`` / ``sd`` / ``none`` of one run.

    ``first_conversion_ps`` is census.py's first conversion (None: never converted);
    ``stacking`` the run's verdict (analysis/stacking.py::verdict), read through
    ``repeat_unit_seen`` -- the unit whatever the call.
    """
    if first_conversion_ps is None:
        return "none"
    unit = stacking.get("repeat_unit_seen")
    if not unit:
        raise ValueError(f"a converted run (first conversion {first_conversion_ps} ps) "
                         f"has no stacking unit (call {stacking.get('call')!r}): the "
                         "product is undefined, not a class")
    if stacking.get("mode_tied"):
        raise ValueError(f"a converted run (first conversion {first_conversion_ps} ps) "
                         f"has a TIED stacking mode ({stacking.get('frames_agreeing')} "
                         f"frames, {unit!r} picked by hash order): the product is "
                         "undefined, not a class")
    if set(unit) - {"h", "c"}:
        raise ValueError(f"stacking unit {unit!r} is not an h/c string")
    if set(unit) == {"h"}:
        return "beta"
    if set(unit) == {"c"}:
        return "gamma"
    return "sd"


def stacking_entry(verdict: dict) -> dict:
    """What expected/ pins of a run's stacking verdict: the call, the unit
    (``repeat_unit_seen``, rotation-only canonical, as the research records print it),
    its direction-free class (:func:`stacking.unit_class`, the gallery code's name;
    the manuscript prints no unit string),
    the Ramsdell symbol, the h fraction of the unit and the frames that agree."""
    unit = verdict.get("repeat_unit_seen")
    return {"call": verdict["call"], "unit": unit,
            "unit_class": _sibling("stacking").unit_class(unit),
            "ramsdell": verdict.get("ramsdell"), "h_fraction": verdict.get("h_fraction"),
            "frames_agreeing": verdict.get("frames_agreeing")}


def blocks(arms_by_cv: dict, conv_ps: dict, stacking: dict, acna_class: dict) -> dict:
    """The measured product blocks of expected/agi_es380.json.

    ``arms_by_cv``: system.yaml's ``es.arms`` (biased CV -> arms, in order);
    ``conv_ps``: arm -> first conversion (None: never); ``stacking``: arm -> verdict;
    ``acna_class``: arm -> the a-CNA class at first conversion (census.py's
    ``c_product``, the older definition). Returns ``stacking`` and ``products`` per arm,
    ``products_by_cv`` (the table's cells, every class written, zeros too),
    ``runs_by_cv`` (with ``total``) and ``definitions_differ_on`` (the arms whose a-CNA
    class differs from the product).
    """
    arms = [a for cv in arms_by_cv.values() for a in cv]
    products = {a: product_class(conv_ps[a], stacking[a]) for a in arms}
    by_cv = {cv: {c: sum(1 for a in members if products[a] == c) for c in CLASSES}
             for cv, members in arms_by_cv.items()}
    runs = {cv: len(members) for cv, members in arms_by_cv.items()}
    runs["total"] = len(arms)
    return {"stacking": {a: stacking_entry(stacking[a]) for a in arms},
            "products": products,
            "products_by_cv": by_cv,
            "runs_by_cv": runs,
            "definitions_differ_on": [a for a in arms if acna_class[a] != products[a]]}
