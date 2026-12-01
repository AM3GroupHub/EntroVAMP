"""Vibrational thermodynamics of a harmonic spectrum: S, F, U and the zero-point energy of a DOS g(E), E in eV,
x = E / (k_B T). ``kind="quantum"`` (Bose-Einstein oscillators) or ``"classical"`` (k_B T per mode, no zero-point
term; the kind that pairs with classical MD). Results are in J/(K mol) or J/mol of the ``dos_modes = int g dE``
modes g describes (3: per mole of atoms; 3N: per mole of N-atom cells). Negative energies are refused or dropped
(``on_negative``) and the weight below ``low_e_cut`` is reported, never clipped onto E = 0."""
from __future__ import annotations

import numpy as np

from ..constants import R_GAS

# k_B in eV/K forms x = E/(k_B T); R_GAS is the only conversion to J/(K mol)
from ..constants import KB_EV  # noqa: E402  (re-exported for callers)

# Above this x exp(x) overflows float64: the mode is frozen out, its occupation 0.
_X_OVERFLOW: float = 700.0

_ON_NEGATIVE = ("error", "drop")

#: The oscillator each mode is treated as.
KINDS = ("quantum", "classical")

#: "trapezoid" (the default, as the published numbers were made) or "exact" (g linear between samples,
#: the ln E term in closed form, so the result does not creep with the cut or the grid).
QUADRATURES = ("trapezoid", "exact")

# Below this x the quantum-minus-classical remainders use their series through x^4.
_X_SERIES: float = 1e-3


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def _check_quadrature(quadrature: str) -> None:
    if quadrature not in QUADRATURES:
        raise ValueError(f"quadrature must be one of {QUADRATURES}, got {quadrature!r}")


def _split_at(
    E: np.ndarray, g: np.ndarray, threshold: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """``(int_{E<threshold} g dE, E_above, g_above)``, the arrays starting exactly at ``threshold`` with an
    interpolated g, so the straddling panel is split and the two areas add up to the total."""
    i = int(np.searchsorted(E, threshold, side="left"))
    if i == 0:
        return 0.0, E, g
    if i >= E.size:
        return float(np.trapezoid(g, E)), E[:0], g[:0]
    g_thr = float(np.interp(threshold, E, g))
    below = float(np.trapezoid(np.append(g[:i], g_thr), np.append(E[:i], threshold)))
    if E[i] == threshold:
        return below, E[i:], g[i:]
    return below, np.insert(E[i:], 0, threshold), np.insert(g[i:], 0, g_thr)


def _prepare(
    E_eV: np.ndarray,
    g: np.ndarray,
    low_e_cut: float,
    on_negative: str,
    zero_cut_ok: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """``(E, g, dos_modes, weight_below_cut, weight_negative)``, E ascending after the negative-mode policy and
    the cut; dos_modes is int g dE of the whole input (= the two weights + what is integrated)."""
    E = np.asarray(E_eV, dtype=np.float64).ravel()
    g = np.asarray(g, dtype=np.float64).ravel()
    if E.shape != g.shape:
        raise ValueError(f"E_eV and g must have the same shape, got {E.shape} and {g.shape}")
    if E.size < 2:
        raise ValueError("need at least two DOS samples to integrate")
    if on_negative not in _ON_NEGATIVE:
        raise ValueError(f"on_negative must be one of {_ON_NEGATIVE}, got {on_negative!r}")
    if not np.isfinite(E).all() or not np.isfinite(g).all():
        raise ValueError("E_eV and g must be finite")
    if zero_cut_ok:
        if not (low_e_cut >= 0.0):
            raise ValueError(
                "low_e_cut must be >= 0 with quadrature='exact', which integrates the "
                f"divergent ln E term in closed form, got low_e_cut={low_e_cut!r}"
            )
    elif not (low_e_cut > 0.0):
        raise ValueError(
            "low_e_cut must be strictly positive: the S and F integrands, quantum and "
            f"classical alike, diverge at E = 0, got low_e_cut={low_e_cut!r} "
            "(quadrature='exact' integrates that divergence and accepts 0)"
        )

    order = np.argsort(E, kind="stable")
    E, g = E[order], g[order]
    dos_modes = float(np.trapezoid(g, E))

    weight_negative = 0.0
    if E[0] < 0.0:
        n_neg = int(np.count_nonzero(E < 0.0))
        if on_negative == "error":
            raise ValueError(
                f"{n_neg} DOS samples have negative energy (E_min = {E[0]:.6g} eV). "
                "Imaginary/negative modes need an explicit decision: pass "
                "on_negative='drop' to remove them and read the removed weight from "
                "the returned 'weight_negative'."
            )
        weight_negative, E, g = _split_at(E, g, 0.0)

    weight_below_cut, E, g = _split_at(E, g, float(low_e_cut))
    if E.size < 2:
        raise ValueError(
            f"fewer than two DOS samples survive low_e_cut = {low_e_cut:.6g} eV"
            + (" after the negative branch was dropped" if weight_negative else "")
            + "; nothing is left to integrate"
        )
    return E, g, dos_modes, weight_below_cut, weight_negative


def _bose(x: np.ndarray) -> np.ndarray:
    """``1/(e^x − 1)`` via expm1, with frozen-out modes set to 0 instead of inf/nan."""
    return np.where(x < _X_OVERFLOW, 1.0 / np.expm1(np.minimum(x, _X_OVERFLOW)), 0.0)


def _ln1m_exp(x: np.ndarray) -> np.ndarray:
    """``ln(1 − e^{−x})`` via ``log(-expm1(-x))``, accurate for both small and large x."""
    return np.log(-np.expm1(-x))


def _exact_log_moment(E: np.ndarray, g: np.ndarray, kT: float) -> float:
    """``int g(E) ln(E/kT) dE`` exactly for g linear between samples: per panel ``g_a L0 + s (L1 - a L0)``,
    L0 = int ln(E/kT) dE and L1 = int E ln(E/kT) dE in closed form, ln(b/a) as log1p(h/a)."""
    a, b = E[:-1], E[1:]
    h = b - a
    keep = h > 0.0
    a, b, h = a[keep], b[keep], h[keep]
    ga, gb = g[:-1][keep], g[1:][keep]
    pos = a > 0.0
    ln_ba = np.where(pos, np.log1p(h / np.where(pos, a, 1.0)), 0.0)
    ln_b = np.log(b / kT)
    L0 = h * ln_b + a * ln_ba - h
    L1 = 0.5 * (h * (a + b) * ln_b + a * a * ln_ba) - 0.25 * h * (a + b)
    s = (gb - ga) / h
    return float(np.sum(ga * L0 + s * (L1 - a * L0)))


def _quantum_remainders(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per mode, quantum minus classical, smooth and 0 at x = 0: ``r_F = (F_q - F_cl)/k_BT = x/2 + ln(1 - e^-x)
    - ln x`` and ``r_U = (U_q - U_cl)/k_BT = x/2 + x/(e^x - 1) - 1``; the entropy's is r_U - r_F."""
    small = x < _X_SERIES
    x2 = x * x
    xd = np.where(small, 1.0, x)  # keeps log(0) out of the branch np.where discards
    r_F = np.where(small, x2 / 24.0 - x2 * x2 / 2880.0,
                   0.5 * xd + _ln1m_exp(xd) - np.log(xd))
    r_U = np.where(small, x2 / 12.0 - x2 * x2 / 720.0,
                   0.5 * xd + xd * _bose(xd) - 1.0)
    return r_F, r_U


def _exact(E: np.ndarray, g: np.ndarray, T: float, kind: str) -> dict[str, float]:
    """``S/R``, ``F/(RT)`` and ``U/(RT)`` by the exact quadrature: classical U/(RT) = int g dE, F/(RT) = int g ln x
    dE in closed form, S/R their difference; quantum adds the trapezoid of the remainders times g."""
    kT = KB_EV * float(T)
    area = float(np.trapezoid(g, E))
    log_moment = _exact_log_moment(E, g, kT)
    if kind == "classical":
        return {"S": area - log_moment, "F": log_moment, "U": area}
    r_F, r_U = _quantum_remainders(E / kT)
    return {
        "S": (area - log_moment) + float(np.trapezoid((r_U - r_F) * g, E)),
        "F": log_moment + float(np.trapezoid(r_F * g, E)),
        "U": area + float(np.trapezoid(r_U * g, E)),
    }


def zpe(
    E_eV: np.ndarray,
    g: np.ndarray,
    low_e_cut: float = 1e-6,
    on_negative: str = "error",
) -> dict[str, float]:
    """Zero-point energy ``N_A int (E/2) g(E) dE`` in J/mol of the dos_modes modes (``ZPE_J_per_mol_of_dos``),
    with the ledger of :func:`s_vib`; ``low_e_cut`` may be 0."""
    E, gg, modes, w_cut, w_neg = _prepare(E_eV, g, low_e_cut, on_negative,
                                          zero_cut_ok=True)
    return {
        # R_GAS / KB_EV is N_A e, J per mol per eV
        "ZPE_J_per_mol_of_dos": float(R_GAS / KB_EV * np.trapezoid(0.5 * E * gg, E)),
        "dos_modes": modes,
        "weight_below_cut": w_cut,
        "weight_negative": w_neg,
    }


def s_vib(
    E_eV: np.ndarray,
    g: np.ndarray,
    T: float,
    low_e_cut: float = 1e-6,
    on_negative: str = "error",
    kind: str = "quantum",
    quadrature: str = "trapezoid",
) -> dict[str, float | str]:
    """Harmonic entropy ``S = R int [x/(e^x - 1) - ln(1 - e^-x)] g dE`` (quantum) or ``R int (1 - ln x) g dE``
    (classical), in J/(K mol) of the dos_modes modes. E_eV in eV, g per eV, T in K, low_e_cut in eV (> 0 for
    the trapezoid, a regulator whose sum creeps with dE; >= 0 for "exact"). Also returns the DOS ledger."""
    _check_kind(kind)
    _check_quadrature(quadrature)
    E, gg, modes, w_cut, w_neg = _prepare(E_eV, g, low_e_cut, on_negative,
                                          zero_cut_ok=quadrature == "exact")
    if T <= 0.0:
        raise ValueError(f"T must be positive, got {T!r}")
    if quadrature == "exact":
        value = float(R_GAS * _exact(E, gg, T, kind)["S"])
    else:
        x = E / (KB_EV * float(T))
        if kind == "quantum":
            integrand = x * _bose(x) - _ln1m_exp(x)
        else:
            integrand = 1.0 - np.log(x)
        value = float(R_GAS * np.trapezoid(integrand * gg, E))
    return {
        "S_J_per_mol_K_of_dos": value,
        "kind": kind,
        "quadrature": quadrature,
        "dos_modes": modes,
        "weight_below_cut": w_cut,
        "weight_negative": w_neg,
    }


def f_vib(
    E_eV: np.ndarray,
    g: np.ndarray,
    T: float,
    low_e_cut: float = 1e-6,
    on_negative: str = "error",
    kind: str = "quantum",
    quadrature: str = "trapezoid",
) -> dict[str, float | str]:
    """Harmonic free energy ``F = R T int [x/2 + ln(1 - e^-x)] g dE`` (quantum, with zero point) or
    ``R T int ln x g dE`` (classical), in J/mol of the dos_modes modes; arguments as :func:`s_vib`."""
    _check_kind(kind)
    _check_quadrature(quadrature)
    E, gg, modes, w_cut, w_neg = _prepare(E_eV, g, low_e_cut, on_negative,
                                          zero_cut_ok=quadrature == "exact")
    if T <= 0.0:
        raise ValueError(f"T must be positive, got {T!r}")
    if quadrature == "exact":
        value = float(R_GAS * float(T) * _exact(E, gg, T, kind)["F"])
    else:
        x = E / (KB_EV * float(T))
        if kind == "quantum":
            integrand = 0.5 * x + _ln1m_exp(x)  # F / (k_B T) per mode
        else:
            integrand = np.log(x)
        value = float(R_GAS * float(T) * np.trapezoid(integrand * gg, E))
    return {
        "F_J_per_mol_of_dos": value,
        "kind": kind,
        "quadrature": quadrature,
        "dos_modes": modes,
        "weight_below_cut": w_cut,
        "weight_negative": w_neg,
    }


def u_vib(
    E_eV: np.ndarray,
    g: np.ndarray,
    T: float,
    low_e_cut: float = 1e-6,
    on_negative: str = "error",
    kind: str = "quantum",
    quadrature: str = "trapezoid",
) -> dict[str, float | str]:
    """Harmonic internal energy ``U = R T int [x/2 + x/(e^x - 1)] g dE`` (quantum, with zero point) or
    ``R T int g dE`` (classical), in J/mol of the dos_modes modes; arguments as :func:`s_vib`."""
    _check_kind(kind)
    _check_quadrature(quadrature)
    E, gg, modes, w_cut, w_neg = _prepare(E_eV, g, low_e_cut, on_negative,
                                          zero_cut_ok=quadrature == "exact")
    if T <= 0.0:
        raise ValueError(f"T must be positive, got {T!r}")
    if quadrature == "exact":
        value = float(R_GAS * float(T) * _exact(E, gg, T, kind)["U"])
    else:
        x = E / (KB_EV * float(T))
        if kind == "quantum":
            integrand = 0.5 * x + x * _bose(x)  # U / (k_B T) per mode
        else:
            integrand = np.ones_like(x)
        value = float(R_GAS * float(T) * np.trapezoid(integrand * gg, E))
    return {
        "U_J_per_mol_of_dos": value,
        "kind": kind,
        "quadrature": quadrature,
        "dos_modes": modes,
        "weight_below_cut": w_cut,
        "weight_negative": w_neg,
    }
