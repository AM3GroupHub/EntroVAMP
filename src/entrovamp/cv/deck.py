"""Parse the strict subset of a PLUMED deck that :class:`entrovamp.cv.metad.MetaD` runs: :func:`parse_deck`.

Actions: ``UNITS`` (ENERGY=eV TIME=ps, required), ``METATOMIC`` (its label declares an input CV),
``COMBINE`` (PERIODIC=NO), ``UPPER_WALLS`` / ``LOWER_WALLS`` (one ARG), ``METAD`` (well-tempered, one
ARG; ``GRID_*`` recorded, not used), ``FLUSH``, ``PRINT``. Anything else, an unsupported keyword and a
multi-line action raise :class:`DeckError`; every number comes from the deck.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


class DeckError(ValueError):
    """The deck is outside the subset :class:`~entrovamp.cv.metad.MetaD` reproduces."""


@dataclass
class Combine:
    args: list[str]
    coeffs: list[float]
    params: list[float]
    powers: list[float]


@dataclass
class Wall:
    kind: str          # "upper" | "lower"
    label: str
    arg: str
    at: float
    kappa: float
    exp: float
    eps: float
    offset: float


@dataclass
class MetadSpec:
    label: str
    arg: str
    pace: int
    height: float
    sigma: float
    biasfactor: float
    temp: float
    file: str
    grid: bool = False                 # GRID_* present: PLUMED interpolates a grid, MetaD does not
    grid_min: float | None = None
    grid_max: float | None = None


@dataclass
class PrintSpec:
    args: list[str]
    file: str
    stride: int
    fmt: str


@dataclass
class DeckSpec:
    inputs: list[str]                                  # METATOMIC labels, in deck order
    combines: dict[str, Combine]
    walls: list[Wall]
    metad: MetadSpec
    print: PrintSpec
    flush_stride: int | None = None
    names: list[str] = field(default_factory=list)     # every value label, deck order


_GRID = ("GRID_MIN", "GRID_MAX", "GRID_BIN", "GRID_SPACING")


def _split(line):
    """'lab: ACTION K=V FLAG' -> (label, action, {K: V}, [FLAGS])."""
    toks = line.split()
    label = None
    if toks[0].endswith(":"):
        label, toks = toks[0][:-1], toks[1:]
    if not toks:
        raise DeckError(f"no action after the label in: {line}")
    action, kw, flags = toks[0], {}, []
    for t in toks[1:]:
        if "=" in t:
            k, v = t.split("=", 1)
            kw[k] = v
        else:
            flags.append(t)
    if "LABEL" in kw:
        if label is not None:
            raise DeckError(f"two labels in: {line}")
        label = kw.pop("LABEL")
    return label, action, kw, flags


def _floats(s):
    return [float(v) for v in s.split(",")]


def _int(s, what):
    try:
        return int(s)
    except ValueError:
        raise DeckError(f"{what}={s!r} is not an integer") from None


def _check(action, label, kw, flags, allowed, allowed_flags=()):
    extra = sorted(set(kw) - set(allowed)) + sorted(set(flags) - set(allowed_flags))
    if extra:
        raise DeckError(f"{action} {label}: unsupported keyword(s) {extra}")


def _required(action, label, kw, keys):
    missing = [k for k in keys if k not in kw]
    if missing:
        raise DeckError(f"{action} {label}: missing {missing}")


def parse_deck(path: str | os.PathLike) -> DeckSpec:
    """The :class:`DeckSpec` of the deck at ``path``; :class:`DeckError` outside the subset."""
    with open(path) as f:
        text = f.read()
    inputs, combines, walls, metad, prnt, flush = [], {}, [], None, None, None
    units = False
    names: list[str] = []

    def need(arg, who):
        if arg not in names:
            raise DeckError(f"{who}: ARG {arg} is not defined above it")

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "..." in line:
            raise DeckError("multi-line (...) actions are not supported")
        label, action, kw, flags = _split(line)
        if action == "UNITS":
            _check(action, label, kw, flags, ("LENGTH", "ENERGY", "TIME"))
            if kw.get("ENERGY", "kj/mol") != "eV" or kw.get("TIME", "ps") != "ps":
                raise DeckError(f"the engine needs ENERGY=eV TIME=ps, got {kw}")
            units = True
        elif action == "METATOMIC":
            if not label:
                raise DeckError("METATOMIC without a label")
            inputs.append(label)
            names.append(label)
        elif action == "FLUSH":
            _check(action, label, kw, flags, ("STRIDE",))
            _required(action, label, kw, ("STRIDE",))
            flush = _int(kw["STRIDE"], "FLUSH STRIDE")
        elif action == "COMBINE":
            _check(action, label, kw, flags,
                   ("ARG", "COEFFICIENTS", "PARAMETERS", "POWERS", "PERIODIC"))
            _required(action, label, kw, ("ARG",))
            if kw.get("PERIODIC") != "NO":
                raise DeckError(f"COMBINE {label}: only PERIODIC=NO is supported")
            args = kw["ARG"].split(",")
            n = len(args)
            c = Combine(args, _floats(kw.get("COEFFICIENTS", ",".join(["1"] * n))),
                        _floats(kw.get("PARAMETERS", ",".join(["0"] * n))),
                        _floats(kw.get("POWERS", ",".join(["1"] * n))))
            if not (len(c.coeffs) == len(c.params) == len(c.powers) == n):
                raise DeckError(f"COMBINE {label}: argument/coefficient count mismatch")
            for a in args:
                need(a, f"COMBINE {label}")
            combines[label] = c
            names.append(label)
        elif action in ("UPPER_WALLS", "LOWER_WALLS"):
            _check(action, label, kw, flags, ("ARG", "AT", "KAPPA", "EXP", "EPS", "OFFSET"))
            _required(action, label, kw, ("ARG", "AT", "KAPPA"))
            if not label:
                raise DeckError(f"{action} without a label")
            if "," in kw["ARG"]:
                raise DeckError(f"{action} {label}: one ARG only")
            need(kw["ARG"], f"{action} {label}")
            walls.append(Wall("upper" if action == "UPPER_WALLS" else "lower", label,
                              kw["ARG"], float(kw["AT"]), float(kw["KAPPA"]),
                              float(kw.get("EXP", 2)), float(kw.get("EPS", 1)),
                              float(kw.get("OFFSET", 0))))
            names.append(f"{label}.bias")
        elif action == "METAD":
            _check(action, label, kw, flags,
                   ("ARG", "PACE", "HEIGHT", "SIGMA", "BIASFACTOR", "TEMP", "FILE") + _GRID)
            _required(action, label, kw, ("ARG", "PACE", "HEIGHT", "SIGMA"))
            if not label:
                raise DeckError("METAD without a label")
            if metad is not None:
                raise DeckError("only one METAD is supported")
            if "," in kw["ARG"] or "," in kw["SIGMA"]:
                raise DeckError(f"METAD {label}: one ARG (and one SIGMA) only")
            need(kw["ARG"], f"METAD {label}")
            if "BIASFACTOR" not in kw or "TEMP" not in kw or float(kw["BIASFACTOR"]) <= 1.0:
                raise DeckError(f"METAD {label}: only well-tempered (BIASFACTOR > 1, TEMP)")
            metad = MetadSpec(label, kw["ARG"], _int(kw["PACE"], "METAD PACE"),
                              float(kw["HEIGHT"]), float(kw["SIGMA"]),
                              float(kw["BIASFACTOR"]), float(kw["TEMP"]),
                              kw.get("FILE", "HILLS"), grid=any(g in kw for g in _GRID),
                              grid_min=float(kw["GRID_MIN"]) if "GRID_MIN" in kw else None,
                              grid_max=float(kw["GRID_MAX"]) if "GRID_MAX" in kw else None)
            names.append(f"{label}.bias")
        elif action == "PRINT":
            _check(action, label, kw, flags, ("ARG", "FILE", "STRIDE", "FMT"))
            _required(action, label, kw, ("ARG",))
            if prnt is not None:
                raise DeckError("only one PRINT is supported")
            prnt = PrintSpec(kw["ARG"].split(","), kw.get("FILE", "COLVAR"),
                             _int(kw.get("STRIDE", "1"), "PRINT STRIDE"), kw.get("FMT", "%f"))
        else:
            raise DeckError(f"unsupported action {action} (label {label})")

    if not units:
        raise DeckError("the deck needs a UNITS line (ENERGY=eV TIME=ps); PLUMED defaults "
                        "to kJ/mol")
    if metad is None or prnt is None:
        raise DeckError("the deck needs one METAD and one PRINT")
    for a in prnt.args:
        if a not in names:
            raise DeckError(f"PRINT ARG {a} is not a defined value")
    return DeckSpec(inputs, combines, walls, metad, prnt, flush, names)
