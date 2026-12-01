"""Gates on the classical harmonic forms, the `kind` switch, and the zero-point energy.

A classical MD trajectory samples the classical canonical ensemble, so the harmonic
reference that pairs with its energies is the classical oscillator (``k_B T`` per
mode, no zero-point term), not the Bose-Einstein one. The tests below pin the
classical integrands in closed form, the quantum-minus-classical corrections at high
``T`` (both ``O(x^2)``, with their coefficients), the zero-point energy, that the
quantum default did not move, and that the classical kind goes through the same
low-energy cut and mode-count ledger.

The source comparison: the numbers of ``vib_thermo`` in the authors' research code are
committed below, and the same claim is checked on them.
"""
from pathlib import Path

import numpy as np
import pytest

from entrovamp.constants import R_GAS
from entrovamp.svib import run_svib
from entrovamp.thermo import f_vib, s_vib, u_vib, vacf_vdos, zpe

KB_EV = 8.617333262145e-5
NA = 6.02214076e23
EV_TO_J = 1.602176634e-19

TINY_DUMP = (Path(__file__).resolve().parents[2] / "data" / "tiny"
             / "hcp-AgI-400K-slice.dump")

_FUNCTIONS = (
    (s_vib, "S_J_per_mol_K_of_dos"),
    (f_vib, "F_J_per_mol_of_dos"),
    (u_vib, "U_J_per_mol_of_dos"),
)
KINDS = ("quantum", "classical")


def _debye(E_max=0.04, n_modes=3.0, npts=4001):
    """g ~ E^2 up to E_max, area n_modes: a crystal-like spectrum with no g(0)."""
    E = np.linspace(0.0, E_max, npts)
    return E, 3.0 * n_modes * E ** 2 / E_max ** 3


def _triangle(E0=0.02, half_width=1e-4, npts=2001):
    """A narrow triangle of unit area centred at E0, vertices on grid points.

    The trapezoid rule is exact on a piecewise-linear function whose kinks are
    samples, so the area is 1 and the mean energy is E0 to rounding.
    """
    E = np.linspace(E0 - half_width, E0 + half_width, npts)
    g = (half_width - np.abs(E - E0)) / half_width ** 2
    return E, np.clip(g, 0.0, None)


def _melt(n_modes=3.0, dE=2.068e-6, E_max=0.06):
    """Finite g(0), rising, on a grid spacing of 2.068e-6 eV."""
    E = np.arange(0.0, E_max, dE)
    g = (1.0 + 400.0 * E) * np.exp(-(E / 0.03) ** 2)
    return E, g * (n_modes / np.trapezoid(g, E))


def _gapped(n_modes=3.0):
    """Zero below 1e-3 eV, so the source's E-floor and this package's cut both act
    on samples where g = 0 and cannot make the two treatments differ."""
    E = np.linspace(0.0, 0.05, 20001)
    g = np.where(E > 1e-3, (E - 1e-3) ** 2 * np.exp(-E / 0.01), 0.0)
    return E, g * (n_modes / np.trapezoid(g, E))


# --- the switch, and the quantum default that must not move ----------------------

#: s_vib / f_vib / u_vib on _debye() at 300 K, from the code BEFORE `kind` existed
#: (commit 980f8e7). The default path must still give these.
_PINNED_QUANTUM_300K = {
    "S_J_per_mol_K_of_dos": 23.802329969715366,
    "F_J_per_mol_of_dos": 1213.6005599448943,
    "U_J_per_mol_of_dos": 8354.299550859505,
}


def test_default_kind_is_quantum_and_unchanged():
    E, g = _debye()
    for fn, key in _FUNCTIONS:
        default, quantum = fn(E, g, 300.0), fn(E, g, 300.0, kind="quantum")
        assert default == quantum
        assert default["kind"] == "quantum"
        # rel 1e-13 rather than ==, so a libm that differs in the last ulp of exp/log
        # does not fail a test whose claim is "the default formula did not change"
        assert default[key] == pytest.approx(_PINNED_QUANTUM_300K[key], rel=1e-13), key
        assert set(default) == {key, "kind", "quadrature", "dos_modes",
                                "weight_below_cut", "weight_negative"}
        assert default["quadrature"] == "trapezoid"


def test_unknown_kind_raises():
    E, g = _debye()
    for fn, _ in _FUNCTIONS:
        for bad in ("Classical", "semiclassical", "", None):
            with pytest.raises(ValueError, match="kind"):
                fn(E, g, 300.0, kind=bad)


# --- the classical forms ---------------------------------------------------------


def test_classical_single_mode_closed_forms():
    """One mode at E0: S = R(1 - ln x0), F = RT ln x0, U = RT, with x0 = E0/(k_B T)."""
    T, E0 = 300.0, 0.02
    E, g = _triangle(E0)
    x0 = E0 / (KB_EV * T)
    S = s_vib(E, g, T, kind="classical")
    F = f_vib(E, g, T, kind="classical")
    U = u_vib(E, g, T, kind="classical")
    assert S["dos_modes"] == pytest.approx(1.0, rel=1e-12)
    assert S["kind"] == F["kind"] == U["kind"] == "classical"
    assert S["S_J_per_mol_K_of_dos"] == pytest.approx(R_GAS * (1.0 - np.log(x0)), rel=1e-4)
    assert F["F_J_per_mol_of_dos"] == pytest.approx(R_GAS * T * np.log(x0), rel=1e-4)
    assert U["U_J_per_mol_of_dos"] == pytest.approx(R_GAS * T, rel=1e-4)


def test_thermodynamic_identity_holds_for_both_kinds():
    """S == (U - F)/T, on a crystal-like and on a melt-like spectrum."""
    T = 500.0
    for E, g in (_debye(), _melt()):
        for kind in KINDS:
            S = s_vib(E, g, T, kind=kind)["S_J_per_mol_K_of_dos"]
            F = f_vib(E, g, T, kind=kind)["F_J_per_mol_of_dos"]
            U = u_vib(E, g, T, kind=kind)["U_J_per_mol_of_dos"]
            assert S == pytest.approx((U - F) / T, rel=1e-10), kind


def test_quantum_entropy_exceeds_classical_and_converges_at_high_T():
    """S_q - S_cl = R <x^2>/24 + O(x^4) > 0: the QUANTUM entropy is the larger one.

    The sign is easy to state the other way round ("classical exceeds
    quantum"). Per mode, ``S_q/k_B = x/(e^x - 1) - ln(1 - e^-x) = 1 - ln x + x^2/24
    + O(x^4)`` against ``S_cl/k_B = 1 - ln x``, and at large ``x`` the classical form
    goes to minus infinity while the quantum one goes to zero, so the difference is
    positive at every ``x``. The test asserts that sign, a high-T bound,
    and the coefficient of the leading term, which the bound alone would not pin.
    """
    E, g = _debye(E_max=0.05)
    diff_300 = (s_vib(E, g, 300.0)["S_J_per_mol_K_of_dos"]
                - s_vib(E, g, 300.0, kind="classical")["S_J_per_mol_K_of_dos"])
    assert diff_300 > 0.0

    T = 1e5
    q = s_vib(E, g, T)
    cl = s_vib(E, g, T, kind="classical")
    diff = q["S_J_per_mol_K_of_dos"] - cl["S_J_per_mol_K_of_dos"]
    assert 0.0 < diff / q["dos_modes"] < 1e-3 * R_GAS
    x = E / (KB_EV * T)
    leading = R_GAS * np.trapezoid(x ** 2 / 24.0 * g, E)
    assert diff == pytest.approx(leading, rel=1e-3)


def test_quantum_minus_classical_free_energy_is_second_order_as_the_zpe_cancels():
    """F_q - F_cl = RT <x^2>/24 + O(x^4): the zero-point term cancels at first order.

    Per mode ``F_q/(k_B T) = x/2 + ln(1 - e^-x) = ln x + x^2/24 + O(x^4)``: the
    zero-point ``x/2`` is cancelled exactly by the ``-x/2`` of the logarithm, so the
    quantum correction to the classical free energy starts at ``O(x^2)``. The
    zero-point energy itself is 6.5e-3 RT here, so the 1e-3 RT bound would fail if the
    cancellation did not happen; the coefficient is asserted as well.
    """
    T = 1e5
    E, g = _debye(E_max=0.05)
    RT = R_GAS * T
    diff = (f_vib(E, g, T)["F_J_per_mol_of_dos"]
            - f_vib(E, g, T, kind="classical")["F_J_per_mol_of_dos"])
    assert abs(diff) < 1e-3 * RT
    assert zpe(E, g)["ZPE_J_per_mol_of_dos"] > 5e-3 * RT
    x = E / (KB_EV * T)
    assert diff == pytest.approx(RT * np.trapezoid(x ** 2 / 24.0 * g, E), rel=1e-3)


# --- the zero-point energy -------------------------------------------------------


def test_zpe_of_a_single_mode():
    """ZPE = N_A E0/2 for one mode; the T -> 0 limit of the quantum U and F."""
    E0 = 0.02
    E, g = _triangle(E0)
    out = zpe(E, g)
    assert set(out) == {"ZPE_J_per_mol_of_dos", "dos_modes", "weight_below_cut",
                        "weight_negative"}
    assert out["dos_modes"] == pytest.approx(1.0, rel=1e-12)
    assert out["ZPE_J_per_mol_of_dos"] == pytest.approx(NA * E0 * EV_TO_J / 2.0, rel=1e-4)

    # a spectrum starting above 5 meV: at 1 K every mode has x > 58, e^-x < 1e-25
    E, g = _debye()
    keep = E > 0.005
    E, g = E[keep], g[keep]
    z = zpe(E, g)["ZPE_J_per_mol_of_dos"]
    assert z == pytest.approx(u_vib(E, g, 1.0)["U_J_per_mol_of_dos"], rel=1e-12)
    assert z == pytest.approx(f_vib(E, g, 1.0)["F_J_per_mol_of_dos"], rel=1e-12)
    # and it is linear in the mode count, like every other quantity here
    assert zpe(E, 3.0 * g)["ZPE_J_per_mol_of_dos"] == pytest.approx(3.0 * z, rel=1e-12)


def test_zpe_takes_the_same_negative_policy():
    E = np.array([-0.001, 0.0, 0.01, 0.02])
    g = np.array([0.1, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="negative"):
        zpe(E, g)
    assert zpe(E, g, on_negative="drop")["weight_negative"] > 0.0


def test_zpe_accepts_a_zero_cut_because_its_integrand_is_bounded():
    """``E/2 g`` has no ``ln E`` to regulate, so a cut of 0 is an ordinary lower limit
    (the svib driver passes the configured cut, which is 0 with ``quadrature: exact``);
    it differs from a 1e-12 eV cut only by that sliver of the first panel."""
    E, g = _melt()
    at_zero = zpe(E, g, low_e_cut=0.0)
    assert at_zero["weight_below_cut"] == 0.0
    assert at_zero["ZPE_J_per_mol_of_dos"] == pytest.approx(
        zpe(E, g, low_e_cut=1e-12)["ZPE_J_per_mol_of_dos"], rel=1e-9)
    with pytest.raises(ValueError, match="low_e_cut"):
        zpe(E, g, low_e_cut=-1e-12)


# --- the low-energy cut is the same for both kinds -------------------------------


def test_the_low_energy_cut_applies_to_the_classical_kind():
    """A finite g(0): the classical ``-ln x`` diverges exactly as the quantum one does,
    so the classical kind must go through the same cut and close the same ledger."""
    E, g = _melt()
    cut = 1e-3
    E_kept = np.concatenate([[cut], E[E > cut]])
    g_kept = np.concatenate([[float(np.interp(cut, E, g))], g[E > cut]])
    integrated = float(np.trapezoid(g_kept, E_kept))
    for fn, key in _FUNCTIONS + ((zpe, "ZPE_J_per_mol_of_dos"),):
        outs = ([fn(E, g, low_e_cut=cut)] if fn is zpe else
                [fn(E, g, 933.0, low_e_cut=cut, kind=k) for k in KINDS])
        for out in outs:
            assert np.isfinite(out[key])
            assert out["weight_below_cut"] > 0.0
            assert out["dos_modes"] == pytest.approx(
                out["weight_negative"] + out["weight_below_cut"] + integrated, rel=1e-12)
            assert out["weight_below_cut"] == outs[0]["weight_below_cut"]


# --- agreement with the source function ------------------------------------------

#: vib_thermo(E, g, 933.0, kind=...) of the source, in its own units (eV, eV/K), on
#: _gapped() and _melt(). Committed so the comparison runs on a bare clone; the
#: source-backed test regenerates them.
_SOURCE_933K = {
    ("gapped", "quantum"): (0.0005821876584593419, -0.29949930753772236, 0.24368177780484362),
    ("gapped", "classical"): (0.0005808594118942596, -0.30074267328990567, 0.24119915800743852),
    ("melt", "quantum"): (0.000617465481562231, -0.3324783497300423, 0.24361694456751928),
    ("melt", "classical"): (0.0006161722450568168, -0.3336895466305715, 0.24119915800743855),
}
_SPECTRA = {"gapped": _gapped, "melt": _melt}
_SOURCE_EMIN_EPS = 1e-12   # vib_thermo's default floor on E, in eV


def _assert_agrees_with_source(source):
    """`source[(spectrum, kind)] = (S eV/K, F eV, U eV)`; compare after conversion.

    On the gapped spectrum the two low-energy treatments act only where g = 0, so the
    remaining difference is the 10-digit truncation of R_GAS (1.8e-11) and the
    assertion is 1e-9.

    On the melt they differ, and only in the first trapezoid panel ``[0, dE]``: the
    source floors E at ``eps = 1e-12`` eV and keeps the panel whole, this package cuts
    at ``c = 1e-6`` eV inside it and drops ``[0, c]``. The bound asserted on ``S`` is
    built from the two first-panel results entrovamp.thermo.harmonic's docstring
    derives: the trapezoid creep of ``1/2 R g(0) dE ln 10`` per decade, over the
    ``log10(c/eps) = 6`` decades between the two lower limits, plus the integral below
    the cut, ``R g(0) c (2 - ln(c/k_BT))``. For constant ``g`` across the panel the
    actual difference falls short of that sum by ``R g(0) c (1 + 1/2 ln(dE/c))`` > 0,
    so it is an upper bound whenever the cut sits inside the first panel; measured,
    ``|dS| = 0.9506`` of it (5.4e-5 relative). The creep term alone (0.00175
    J/(K mol)) would NOT bound it (0.00322): at ``c = dE/2`` the dropped piece
    ``[0, c]`` is as large as the creep. ``U``'s integrand is bounded (1 per mode,
    classically; ``1 + x^2/12`` quantum), so its difference is the excluded weight
    carrying ``k_B T`` per mode, asserted to 1e-5 (the measured 3.8e-6 is the R_GAS
    truncation acting on the whole of ``U``); ``F = U - TS`` takes the sum of the two
    bounds.
    """
    to_mol = EV_TO_J * NA
    T, c = 933.0, 1e-6
    for (name, kind), (S_src, F_src, U_src) in source.items():
        E, g = _SPECTRA[name]()
        S = s_vib(E, g, T, low_e_cut=c, kind=kind)
        F = f_vib(E, g, T, low_e_cut=c, kind=kind)["F_J_per_mol_of_dos"]
        U = u_vib(E, g, T, low_e_cut=c, kind=kind)["U_J_per_mol_of_dos"]
        S_src, F_src, U_src = S_src * to_mol, F_src * to_mol, U_src * to_mol
        if name == "gapped":
            assert S["weight_below_cut"] == 0.0
            for got, want in ((S["S_J_per_mol_K_of_dos"], S_src), (F, F_src), (U, U_src)):
                assert got == pytest.approx(want, rel=1e-9), (name, kind)
            continue
        dE, g0, w_cut = float(E[1] - E[0]), float(g[0]), S["weight_below_cut"]
        tol_S = R_GAS * g0 * (0.5 * dE * np.log(c / _SOURCE_EMIN_EPS)
                              + c * (2.0 - np.log(c / (KB_EV * T))))
        dS = S["S_J_per_mol_K_of_dos"] - S_src
        assert abs(dS) <= tol_S, (kind, dS, tol_S)
        assert abs(dS) > 0.5 * tol_S, "the two treatments should differ here, by the panel"
        assert U - U_src == pytest.approx(-R_GAS * T * w_cut, rel=1e-5), kind
        assert abs(F - F_src) <= T * tol_S + R_GAS * T * w_cut, kind


def test_classical_and_quantum_agree_with_the_committed_source_values():
    """The source's classical and quantum values, committed."""
    _assert_agrees_with_source(_SOURCE_933K)


# --- the svib driver -------------------------------------------------------------


def test_svib_driver_writes_kind():
    """`kind` reaches all three integrals and is written into the report.

    On the bundled AgI slice (dumped every 10 fs). The classical report must equal the
    thermo functions called directly on the same DOS, and the driver's default must be
    the classical one (since 2026-11-14; the library functions' default stays quantum).
    """
    cfg = {
        "traj_file": str(TINY_DUMP),
        "dt_fs": 10.0,
        "T_K": 400.0,
        "mass_amu": {"Ag": 107.8682, "I": 126.90447},
        "type_map": {1: 47, 2: 53},
        "low_e_cut_eV": 1e-6,
    }
    default = run_svib(dict(cfg))
    reports = {k: run_svib(dict(cfg, kind=k)) for k in KINDS}
    assert default["kind"] == "classical"
    assert default.pop("selected_by")["kind"] == "default"
    assert reports["classical"].pop("selected_by")["kind"] == "config"
    assert default == reports["classical"]
    assert reports["quantum"]["kind"] == "quantum"

    from entrovamp.data import parse_lammps_dump
    from entrovamp.svib import _mass_vector

    parsed = parse_lammps_dump(TINY_DUMP, cfg["type_map"], need_velocities=True)
    E, g = vacf_vdos(parsed["velocities"], dt_fs=10.0,
                     masses=_mass_vector(cfg["mass_amu"], parsed["atomic_numbers"], None))
    for kind, report in reports.items():
        for fn, key in _FUNCTIONS:
            want = fn(E, g, 400.0, low_e_cut=1e-6, kind=kind)[key]
            assert report[key] == want, (kind, key)
    S_key = "S_J_per_mol_K_of_dos"
    assert reports["classical"][S_key] != reports["quantum"][S_key]

    with pytest.raises(SystemExit, match="kind"):
        run_svib(dict(cfg, kind="semiclassical"))
