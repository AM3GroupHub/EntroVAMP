"""Write a PLUMED metadynamics deck on exported CVs: :func:`write_plumed` (one CV), :func:`write_plumed_path`.

Rules: ``HEIGHT`` = k_B T in eV, 4 decimals, unless given; ``GRID_MIN`` = floor of the CV's minimum over
the box corners, to 0.01; ``GRID_MAX`` = ceil of the maximum + 0.01, to 0.005; ``GRID_BIN`` = ceil(range /
(sigma/3)) rounded up to a multiple of 100. SIGMA, the walls and the species ranges come from the caller.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from .._refusal import ConfigKeyError, require_keys
from ..constants import KB_EV  # the unit system these decks declare


def grid_from_corners(coefficients: tuple[float, float],
                      parameters: tuple[float, float],
                      box: tuple[float, float],
                      sigma: float) -> tuple[float, float, int]:
    """``(grid_min, grid_max, grid_bin)`` of ``c0 (x - p0) + c1 (y - p1)`` over the box ``[0, box_i]``."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    vals = [coefficients[0] * (x - parameters[0]) + coefficients[1] * (y - parameters[1])
            for x in (0.0, box[0]) for y in (0.0, box[1])]
    lo, hi = min(vals), max(vals)
    gmin = math.floor(lo * 100) / 100
    gmax = math.ceil((hi + 0.01) * 200) / 200
    gbin = int(math.ceil((gmax - gmin) / (sigma / 3.0) / 100.0)) * 100
    return gmin, gmax, gbin


#: A plain decimal literal as PLUMED reads it (no spaces, "inf", "nan" or underscores, which float() takes).
_NUMERIC_LITERAL = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _positive(value, what: str) -> float:
    """``value`` as a positive, finite float; a string (written verbatim) must be a plain literal."""
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a number or a numeric string, got {value!r}")
    if isinstance(value, str) and not _NUMERIC_LITERAL.fullmatch(value):
        raise ValueError(f"{what} {value!r} is not a plain decimal literal; it would be "
                         f"written into the deck verbatim")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number or a numeric string, got {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{what} must be finite, got {value!r}")
    if not out > 0:
        raise ValueError(f"{what} must be positive, got {value!r}")
    return out


def metatomic_line(label: str, model: str, species: dict[str, str],
                   species_to_types: list[int], device: str = "cpu") -> str:
    """A METATOMIC action loading an exported CV; ``species`` maps ``SPECIES1``... to atom ranges
    (``"1-256"``) and ``species_to_types`` gives their atomic numbers in that order."""
    parts = [f"{label}: METATOMIC MODEL={model}"]
    parts += [f"{k}={v}" for k, v in species.items()]
    parts.append("SPECIES_TO_TYPES=" + ",".join(str(z) for z in species_to_types))
    parts.append(f"DEVICE={device}")
    return " ".join(parts)


def write_plumed(spec: dict, out_path: str | Path) -> Path:
    """Write a single-CV well-tempered metadynamics deck.

    Required keys: ``model``, ``species``, ``species_to_types``, ``temperature`` (K), ``sigma``. Optional:
    ``label`` (``s``), ``device``, ``pace`` (25), ``biasfactor`` (100), ``stride`` (100), ``flush_stride``
    (500; null: none), ``fmt`` (``%22.16f``; null: none), ``height`` (eV), ``grid`` (``(min, max, bin)``),
    ``walls`` (``{"arg", "at", "kappa"}``), ``colvar``, ``header``, ``monitors`` (CVs printed, not biased).
    A string ``sigma`` or ``height`` is written verbatim; a number as HEIGHT 4 / SIGMA 7 decimals.
    """
    required = {"model", "species", "species_to_types", "temperature", "sigma"}
    missing = required - {k for k, v in spec.items() if v is not None}
    if missing:
        raise ConfigKeyError(f"plumed spec is missing required key(s): {sorted(missing)}")

    T = float(spec["temperature"])
    label = spec.get("label", "s")
    kbt = KB_EV * T
    height = kbt if spec.get("height") is None else _positive(spec["height"], "height")
    sigma = _positive(spec["sigma"], "sigma")
    height_txt = spec["height"] if isinstance(spec.get("height"), str) else f"{height:.4f}"
    sigma_txt = spec["sigma"] if isinstance(spec["sigma"], str) else f"{sigma:.7f}"
    lines: list[str] = []
    for note in spec.get("header", []):
        lines.append(f"# {note}")
    if spec.get("height") is None:
        lines.append(f"# HEIGHT = k_B T = {height:.6f} eV at T = {T:g} K")
    else:
        lines.append(f"# HEIGHT = {height:g} eV = {height / kbt:.4f} k_B T at T = {T:g} K "
                     f"(given, not the k_B T rule)")
    lines.append("UNITS LENGTH=A ENERGY=eV TIME=ps")
    lines.append(metatomic_line(label, str(spec["model"]), dict(spec["species"]),
                                list(spec["species_to_types"]),
                                device=spec.get("device", "cpu")))
    monitors = list(spec.get("monitors") or [])
    for mon in monitors:
        require_keys(mon, ("label", "model"), "plumed spec: a monitors entry")
        lines.append(metatomic_line(mon["label"], str(mon["model"]),
                                    dict(spec["species"]), list(spec["species_to_types"]),
                                    device=spec.get("device", "cpu")))

    walls = spec.get("walls")
    if walls:
        require_keys(walls, ("at", "kappa"), "plumed spec: a walls entry")
        at, kappa = float(walls["at"]), float(walls["kappa"])
        warg = walls.get("arg", label)
        lines.append(f"uwall: UPPER_WALLS ARG={warg} AT=+{at:g} KAPPA={kappa:.1f} "
                     f"EXP=2 EPS=1 OFFSET=0")
        lines.append(f"lwall: LOWER_WALLS ARG={warg} AT=-{at:g} KAPPA={kappa:.1f} "
                     f"EXP=2 EPS=1 OFFSET=0")

    metad = (f"metad: METAD ARG={label} PACE={spec.get('pace', 25)} "
             f"HEIGHT={height_txt} SIGMA={sigma_txt} "
             f"BIASFACTOR={spec.get('biasfactor', 100)} TEMP={T:g}")
    grid = spec.get("grid")
    if grid is not None:
        gmin, gmax, gbin = grid
        metad += f" GRID_MIN={gmin:.4f} GRID_MAX={gmax:.4f} GRID_BIN={int(gbin)}"
    metad += " FILE=HILLS"
    lines.append(metad)

    flush = spec.get("flush_stride", 500)
    if flush is not None:
        lines.append(f"FLUSH STRIDE={flush}")
    printed = ([label] + [m["label"] for m in monitors]
               + (["uwall.bias", "lwall.bias"] if walls else []) + ["metad.bias"])
    fmt = spec.get("fmt", "%22.16f")
    lines.append(f"PRINT ARG={','.join(printed)} FILE={spec.get('colvar', 'COLVAR')} "
                 f"STRIDE={spec.get('stride', 100)}" + (f" FMT={fmt}" if fmt else ""))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def _fixed(values, nd: int) -> str:
    return ",".join(f"{float(v):.{nd}f}" for v in values)


def write_plumed_path(spec: dict, out_path: str | Path) -> Path:
    """Write a path-CV deck: METAD on ``s_path = c0 (x - p0) + c1 (y - p1)``, walls on ``s_perp`` (same p).

    Required keys: ``species``, ``species_to_types``, ``temperature`` (K), ``cvs`` (two ``{"label",
    "model"}``, x then y), ``path`` (``{"label", "coefficients", "parameters"}``), ``perp`` (``{"label",
    "coefficients"}``), ``walls`` (``{"half_width", "kappa"}``), ``sigma``, ``box`` (each CV's upper end);
    optional as :func:`write_plumed`. COEFFICIENTS and PARAMETERS to 6 decimals, KAPPA to 1.
    """
    required = {"species", "species_to_types", "temperature", "cvs", "path", "perp",
                "walls", "sigma", "box"}
    missing = required - {k for k, v in spec.items() if v is not None}
    if missing:
        raise ConfigKeyError(f"path spec is missing required key(s): {sorted(missing)}")
    cvs = list(spec["cvs"])
    if len(cvs) != 2:
        raise ValueError(f"a path deck combines exactly two CVs, got {len(cvs)}")
    for cv in cvs:
        require_keys(cv, ("label", "model"), "path spec: a cvs entry")
    require_keys(spec["path"], ("label", "coefficients", "parameters"), "path spec: path")
    require_keys(spec["perp"], ("label", "coefficients"), "path spec: perp")
    require_keys(spec["walls"], ("half_width", "kappa"), "path spec: walls")
    T = float(spec["temperature"])
    kbt = KB_EV * T
    height = kbt if spec.get("height") is None else _positive(spec["height"], "height")
    height_txt = spec["height"] if isinstance(spec.get("height"), str) else f"{height:.4f}"
    sigma = _positive(spec["sigma"], "sigma")
    sigma_txt = spec["sigma"] if isinstance(spec["sigma"], str) else f"{sigma:.7f}"
    path, perp, walls = dict(spec["path"]), dict(spec["perp"]), dict(spec["walls"])
    coef, par = [float(v) for v in path["coefficients"]], [float(v) for v in path["parameters"]]
    qcoef = [float(v) for v in perp["coefficients"]]
    if len(coef) != 2 or len(par) != 2 or len(qcoef) != 2:
        raise ValueError("path/perp coefficients and parameters are pairs (one per CV)")
    hw = _positive(walls["half_width"], "walls.half_width")
    kappa = _positive(walls["kappa"], "walls.kappa")
    box = tuple(_positive(b, "box") for b in spec["box"])
    gmin, gmax, gbin = grid_from_corners(tuple(coef), tuple(par), box, sigma)
    vals = [coef[0] * (x - par[0]) + coef[1] * (y - par[1])
            for x in (0.0, box[0]) for y in (0.0, box[1])]
    pl, ql = path["label"], perp["label"]
    xy = f"{cvs[0]['label']},{cvs[1]['label']}"

    lines = [f"# {note}" for note in spec.get("header", [])]
    if spec.get("height") is None:
        lines.append(f"# HEIGHT = k_B T = {height:.6f} eV at T = {T:g} K")
    else:
        lines.append(f"# HEIGHT = {height:g} eV = {height / kbt:.4f} k_B T at T = {T:g} K "
                     f"(given, not the k_B T rule)")
    lines.append(f"# {pl} confined to [{min(vals):+.6f}, {max(vals):+.6f}] over the CV "
                 f"box; grid [{gmin:.4f}, {gmax:.4f}] x {gbin} bins (spacing "
                 f"{(gmax - gmin) / gbin:.3e} = SIGMA/{sigma / ((gmax - gmin) / gbin):.2f})")
    lines.append("UNITS LENGTH=A ENERGY=eV TIME=ps")
    for cv in cvs:
        lines.append(metatomic_line(cv["label"], str(cv["model"]), dict(spec["species"]),
                                    list(spec["species_to_types"]),
                                    device=spec.get("device", "cpu")))
    lines.append(f"{pl}: COMBINE ARG={xy} COEFFICIENTS={_fixed(coef, 6)} "
                 f"PARAMETERS={_fixed(par, 6)} POWERS=1,1 PERIODIC=NO")
    lines.append(f"{ql}: COMBINE ARG={xy} COEFFICIENTS={_fixed(qcoef, 6)} "
                 f"PARAMETERS={_fixed(par, 6)} POWERS=1,1 PERIODIC=NO")
    lines.append(f"uwall: UPPER_WALLS ARG={ql} AT=+{hw:g} KAPPA={kappa:.1f} "
                 f"EXP=2 EPS=1 OFFSET=0")
    lines.append(f"lwall: LOWER_WALLS ARG={ql} AT=-{hw:g} KAPPA={kappa:.1f} "
                 f"EXP=2 EPS=1 OFFSET=0")
    lines.append(f"metad: METAD ARG={pl} PACE={spec.get('pace', 25)} HEIGHT={height_txt} "
                 f"SIGMA={sigma_txt} BIASFACTOR={spec.get('biasfactor', 100)} TEMP={T:g} "
                 f"GRID_MIN={gmin:.4f} GRID_MAX={gmax:.4f} GRID_BIN={int(gbin)} FILE=HILLS")
    flush = spec.get("flush_stride", 500)
    if flush is not None:
        lines.append(f"FLUSH STRIDE={flush}")
    fmt = spec.get("fmt", "%22.16f")
    lines.append(f"PRINT ARG={xy},{pl},{ql},metad.bias,uwall.bias,lwall.bias "
                 f"FILE={spec.get('colvar', 'COLVAR')} STRIDE={spec.get('stride', 100)}"
                 + (f" FMT={fmt}" if fmt else ""))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
