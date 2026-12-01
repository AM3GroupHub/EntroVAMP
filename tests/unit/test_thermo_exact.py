"""Gates on ``quadrature="exact"``: the harmonic integrals over a piecewise-linear DOS.

A DOS sampled on a grid is, between its samples, whatever the quadrature assumes it
is. The trapezoid assumes the PRODUCT ``g(E) f(E)`` is linear on each panel, which
fails at ``E -> 0`` where ``f`` goes as ``-ln E`` and is the source of the creep
entrovamp.thermo.harmonic's docstring describes. The exact option assumes ``g`` alone
is linear on each panel and integrates ``g f`` in closed form there (classical kind),
or the classical part in closed form plus a smooth, finite remainder by trapezoid
(quantum kind). The tests below pin:

* the closed form, against a very fine log-spaced trapezoid AND against the panel
  formula written out independently here, with the antiderivatives
  ``F0(E) = E (2 - ln(E/kT))`` and ``F1(E) = E^2 (3/4 - ln(E/kT)/2)``;
* ``S == (U - F)/T`` for both kinds;
* invariance under refinement of the same linear DOS (the trapezoid moves);
* the quantum remainder, its sign, and agreement with the trapezoid where there is
  nothing at ``E -> 0`` for the two to disagree about;
* the policies: ``low_e_cut = 0`` only with ``exact``, the ledger, and that the default
  path is the trapezoid, bit for bit.
"""
import numpy as np
import pytest

from entrovamp.constants import R_GAS
from entrovamp.thermo import f_vib, s_vib, u_vib

KB_EV = 8.617333262145e-5

_FUNCTIONS = (
    (s_vib, "S_J_per_mol_K_of_dos"),
    (f_vib, "F_J_per_mol_of_dos"),
    (u_vib, "U_J_per_mol_of_dos"),
)
KINDS = ("quantum", "classical")


# --- spectra --------------------------------------------------------------------

#: A piecewise-linear DOS with finite g(0): the melt / superionic case.
_NODES_MELT = (np.array([0.0, 0.004, 0.012, 0.025, 0.04]),
               np.array([30.0, 45.0, 120.0, 60.0, 0.0]))
#: A triangle with g(0) = 0: the crystal-like case.
_NODES_TRIANGLE = (np.array([0.0, 0.015, 0.03]), np.array([0.0, 200.0, 0.0]))


def _refine(E, g, factor):
    """The SAME piecewise-linear function, sampled ``factor`` times more finely."""
    fine = np.concatenate([np.linspace(a, b, factor, endpoint=False)
                           for a, b in zip(E[:-1], E[1:])] + [E[-1:]])
    return fine, np.interp(fine, E, g)


def _independent_classical_S(E, g, T):
    """The brief's panel formula, written out here and nowhere else.

    For ``g`` linear on ``[a, b]`` with slope ``s``:
    ``S/R = sum (g_a - s a)(F0(b) - F0(a)) + s (F1(b) - F1(a))``.
    """
    kT = KB_EV * T

    def F0(e):
        return 0.0 if e == 0.0 else e * (2.0 - np.log(e / kT))

    def F1(e):
        return 0.0 if e == 0.0 else e * e * (0.75 - 0.5 * np.log(e / kT))

    total = 0.0
    for a, b, ga, gb in zip(E[:-1], E[1:], g[:-1], g[1:]):
        s = (gb - ga) / (b - a)
        total += (ga - s * a) * (F0(b) - F0(a)) + s * (F1(b) - F1(a))
    return R_GAS * total


def _fine_trapezoid_classical_S(E, g, T):
    """``R int g (1 - ln(E/kT)) dE`` by a trapezoid on a grid log-spaced towards 0.

    Uniform spacing cannot resolve ``-ln E`` at the bottom; geometric spacing makes
    the panel error there shrink with the panel. What lies below 1e-15 eV is at most
    ``g(0) * 1e-15 * 40``, far below the tolerance asserted.
    """
    kT = KB_EV * T
    grid = np.unique(np.concatenate([np.geomspace(1e-15, E[1], 200001),
                                     np.linspace(E[1], E[-1], 400001), E[1:]]))
    gg = np.interp(grid, E, g)
    return R_GAS * float(np.trapezoid(gg * (1.0 - np.log(grid / kT)), grid))


def _quantum_minus_classical_S(x):
    """Per mode, ``S_q/k_B - S_cl/k_B``, smooth and 0 at x = 0.

    Written independently of the package: the direct expression above 1e-2, the
    Bernoulli series to x^6 below it.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = x < 1e-2
    xs = x[small]
    out[small] = xs ** 2 / 24.0 - xs ** 4 / 960.0 + xs ** 6 / 36288.0
    xl = x[~small]
    out[~small] = (xl / np.expm1(xl) - np.log(-np.expm1(-xl))) - (1.0 - np.log(xl))
    return out


def _gapped(n_modes=3.0):
    """Zero below 1e-3 eV, smooth above: nothing near E = 0 to disagree about."""
    E = np.linspace(0.0, 0.05, 20001)
    g = np.where(E > 1e-3, (E - 1e-3) ** 2 * np.exp(-E / 0.01), 0.0)
    return E, g * (n_modes / np.trapezoid(g, E))


# --- the classical closed form -----------------------------------------------------


@pytest.mark.parametrize("nodes", [_NODES_TRIANGLE, _NODES_MELT],
                         ids=["triangle", "melt"])
def test_exact_classical_entropy_is_the_closed_form(nodes):
    E, g = nodes
    T = 400.0
    got = s_vib(E, g, T, low_e_cut=0.0, kind="classical",
                quadrature="exact")["S_J_per_mol_K_of_dos"]
    assert got == pytest.approx(_independent_classical_S(E, g, T), rel=1e-12)
    assert got == pytest.approx(_fine_trapezoid_classical_S(E, g, T), rel=1e-7)


def test_exact_classical_free_and_internal_energy_are_the_closed_forms():
    """``F/(RT) = int g ln x dE`` and ``U/(RT) = int g dE``, each exact on the panels."""
    E, g = _NODES_MELT
    T = 400.0
    kT = KB_EV * T
    grid = np.unique(np.concatenate([np.geomspace(1e-15, E[1], 200001),
                                     np.linspace(E[1], E[-1], 400001), E[1:]]))
    gg = np.interp(grid, E, g)
    F = f_vib(E, g, T, low_e_cut=0.0, kind="classical", quadrature="exact")
    U = u_vib(E, g, T, low_e_cut=0.0, kind="classical", quadrature="exact")
    assert F["F_J_per_mol_of_dos"] == pytest.approx(
        R_GAS * T * float(np.trapezoid(gg * np.log(grid / kT), grid)), rel=1e-7)
    assert U["U_J_per_mol_of_dos"] == pytest.approx(
        R_GAS * T * float(np.trapezoid(g, E)), rel=1e-13)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("nodes", [_NODES_TRIANGLE, _NODES_MELT],
                         ids=["triangle", "melt"])
def test_exact_thermodynamic_identity(nodes, kind):
    E, g = _refine(*nodes, 50)
    T = 400.0
    kw = dict(low_e_cut=0.0, kind=kind, quadrature="exact")
    S = s_vib(E, g, T, **kw)["S_J_per_mol_K_of_dos"]
    F = f_vib(E, g, T, **kw)["F_J_per_mol_of_dos"]
    U = u_vib(E, g, T, **kw)["U_J_per_mol_of_dos"]
    assert S == pytest.approx((U - F) / T, rel=1e-12)


def test_refining_the_same_linear_dos_does_not_move_the_exact_classical_result():
    """The cure for the creep: the exact result is a property of the DOS, not the grid."""
    E, g = _NODES_MELT
    T = 400.0
    exact, trap = [], []
    for factor in (1, 7, 64, 500):
        Ef, gf = _refine(E, g, factor)
        exact.append(s_vib(Ef, gf, T, low_e_cut=0.0, kind="classical",
                           quadrature="exact")["S_J_per_mol_K_of_dos"])
        trap.append(s_vib(Ef, gf, T, low_e_cut=1e-12, kind="classical")
                    ["S_J_per_mol_K_of_dos"])
    for v in exact[1:]:
        assert v == pytest.approx(exact[0], rel=1e-12)
    # the trapezoid on the same function moves with the grid, by far more
    assert max(trap) - min(trap) > 1e-3 * abs(exact[0])


# --- the quantum kind: classical panels plus a smooth remainder ---------------------


def test_exact_quantum_agrees_with_the_trapezoid_where_there_is_no_weight_near_zero():
    E, g = _gapped()
    T = 400.0
    for fn, key in _FUNCTIONS:
        exact = fn(E, g, T, low_e_cut=0.0, kind="quantum", quadrature="exact")[key]
        trap = fn(E, g, T, kind="quantum")[key]
        assert exact == pytest.approx(trap, rel=1e-8), key


def test_refining_the_same_linear_dos_barely_moves_the_exact_quantum_result():
    """The remainder is smooth, so its trapezoid converges as dE^2 -- no creep.

    Halving the panels must quarter the change (the trapezoid's order on a smooth
    integrand), and by 1024 sub-panels per node interval the change is below 1e-8
    relative; the trapezoid of the whole quantum integrand, on the same grids, moves
    by more than 1e-4 relative, because its first panel creeps.
    """
    E, g = _NODES_MELT
    T = 400.0
    exact, trap = [], []
    for factor in (256, 512, 1024):
        Ef, gf = _refine(E, g, factor)
        exact.append(s_vib(Ef, gf, T, low_e_cut=0.0, kind="quantum",
                           quadrature="exact")["S_J_per_mol_K_of_dos"])
        trap.append(s_vib(Ef, gf, T, low_e_cut=1e-12)["S_J_per_mol_K_of_dos"])
    d1, d2 = exact[1] - exact[0], exact[2] - exact[1]
    assert 3.5 < d1 / d2 < 4.5, (d1, d2)
    assert exact[2] == pytest.approx(exact[1], rel=1e-8)
    assert max(trap) - min(trap) > 1e-4 * abs(exact[0])


@pytest.mark.parametrize("nodes", [_NODES_TRIANGLE, _NODES_MELT],
                         ids=["triangle", "melt"])
def test_exact_quantum_minus_exact_classical_is_the_trapezoid_of_the_remainder(nodes):
    E, g = _refine(*nodes, 200)
    T = 400.0
    kw = dict(low_e_cut=0.0, quadrature="exact")
    q = s_vib(E, g, T, kind="quantum", **kw)["S_J_per_mol_K_of_dos"]
    cl = s_vib(E, g, T, kind="classical", **kw)["S_J_per_mol_K_of_dos"]
    x = E / (KB_EV * T)
    want = R_GAS * float(np.trapezoid(_quantum_minus_classical_S(x) * g, E))
    assert q - cl == pytest.approx(want, rel=1e-9)
    assert q > cl, "the quantum entropy is the larger one at every x"


def test_exact_quantum_s_f_and_u_each_match_a_fine_grid_reference_with_finite_g0():
    """Each of S, F and U on its own, so equal offsets in r_F and r_U cannot cancel.

    The DOS is _NODES_MELT (g(0) = 30) refined 1024-fold, where the remainder's
    trapezoid has converged (see the dE^2 test above); its first sub-panels lie at
    x ~ 1e-4, inside the remainders' series branch. The reference integrates the full
    quantum integrands, written out here, by a trapezoid on a grid log-spaced towards
    E = 0, as _fine_trapezoid_classical_S does for the classical one.
    """
    E, g = _refine(*_NODES_MELT, 1024)
    T = 400.0
    kT = KB_EV * T
    assert E[1] / kT < 1e-3, "the grid must reach into the series branch"
    nodes_E, nodes_g = _NODES_MELT
    grid = np.unique(np.concatenate([np.geomspace(1e-15, nodes_E[1], 200001),
                                     np.linspace(nodes_E[1], nodes_E[-1], 400001),
                                     nodes_E[1:]]))
    gg = np.interp(grid, nodes_E, nodes_g)
    x = grid / kT
    bose = 1.0 / np.expm1(x)
    ln1m = np.log(-np.expm1(-x))
    want = {
        "S_J_per_mol_K_of_dos": R_GAS * np.trapezoid((x * bose - ln1m) * gg, grid),
        "F_J_per_mol_of_dos": R_GAS * T * np.trapezoid((0.5 * x + ln1m) * gg, grid),
        "U_J_per_mol_of_dos": R_GAS * T * np.trapezoid((0.5 * x + x * bose) * gg, grid),
    }
    for fn, key in _FUNCTIONS:
        got = fn(E, g, T, low_e_cut=0.0, kind="quantum", quadrature="exact")[key]
        assert got == pytest.approx(float(want[key]), rel=2e-8), key


def test_the_remainders_series_branch_joins_the_direct_form():
    """r_F and r_U against their Bernoulli series to x^6, across x = 1e-3.

    Below `_X_SERIES` the package uses the series to x^4, above it the direct
    expression; both must agree with the longer series (whose first omitted term is
    below 1e-22 at x = 1e-2) to the direct form's rounding, ~1e-15 absolute, and the
    two branches must meet at the threshold.
    """
    from entrovamp.thermo.harmonic import _X_SERIES, _quantum_remainders

    x = np.concatenate([np.geomspace(1e-7, 1e-2, 2001),
                        _X_SERIES * np.array([1 - 1e-12, 1.0, 1 + 1e-12]), [0.0]])
    r_F, r_U = _quantum_remainders(x)
    x2 = x * x
    assert np.abs(r_F - (x2 / 24 - x2 ** 2 / 2880 + x2 ** 3 / 181440)).max() < 5e-15
    assert np.abs(r_U - (x2 / 12 - x2 ** 2 / 720 + x2 ** 3 / 30240)).max() < 5e-15
    assert r_F[-1] == 0.0 and r_U[-1] == 0.0
    below, at, above = slice(-4, -3), slice(-3, -2), slice(-2, -1)
    for r in (r_F, r_U):
        assert abs(r[above][0] - r[below][0]) < 5e-15
        assert abs(r[at][0] - r[below][0]) < 5e-15


def test_exact_quantum_low_temperature_matches_the_trapezoid_on_a_gapped_dos():
    """At large x the remainder is most of the answer; it must still be the right one."""
    E, g = _gapped()
    for fn, key in _FUNCTIONS:
        exact = fn(E, g, 20.0, low_e_cut=0.0, kind="quantum", quadrature="exact")[key]
        trap = fn(E, g, 20.0, kind="quantum")[key]
        assert np.isfinite(exact)
        assert exact == pytest.approx(trap, rel=1e-6, abs=1e-9), key


# --- policies ----------------------------------------------------------------------


def test_default_is_the_trapezoid_bit_for_bit():
    E, g = _refine(*_NODES_MELT, 20)
    for kind in KINDS:
        for fn, key in _FUNCTIONS:
            default = fn(E, g, 400.0, kind=kind)
            explicit = fn(E, g, 400.0, kind=kind, quadrature="trapezoid")
            assert default == explicit
            assert default["quadrature"] == "trapezoid"


def test_all_four_combinations_run_and_name_themselves():
    E, g = _refine(*_NODES_MELT, 20)
    for kind in KINDS:
        for quad, cut in (("trapezoid", 1e-12), ("exact", 0.0)):
            for fn, key in _FUNCTIONS:
                out = fn(E, g, 400.0, low_e_cut=cut, kind=kind, quadrature=quad)
                assert np.isfinite(out[key])
                assert out["kind"] == kind and out["quadrature"] == quad
                assert set(out) == {key, "kind", "quadrature", "dos_modes",
                                    "weight_below_cut", "weight_negative"}


def test_a_zero_cut_is_refused_with_the_trapezoid_and_accepted_with_exact():
    E, g = _NODES_MELT
    for fn, _ in _FUNCTIONS:
        with pytest.raises(ValueError, match="low_e_cut"):
            fn(E, g, 400.0, low_e_cut=0.0, quadrature="trapezoid")
        out = fn(E, g, 400.0, low_e_cut=0.0, quadrature="exact", kind="classical")
        assert out["weight_below_cut"] == 0.0
        assert out["dos_modes"] == pytest.approx(float(np.trapezoid(g, E)), rel=1e-15)
        for bad in (-1e-12, float("nan")):
            with pytest.raises(ValueError, match="low_e_cut"):
                fn(E, g, 400.0, low_e_cut=bad, quadrature="exact")


def test_an_unknown_quadrature_is_refused():
    E, g = _NODES_MELT
    for fn, _ in _FUNCTIONS:
        for bad in ("Exact", "simpson", "", None):
            with pytest.raises(ValueError, match="quadrature"):
                fn(E, g, 400.0, low_e_cut=1e-6, quadrature=bad)


def test_a_positive_cut_with_exact_still_excludes_and_reports_its_weight():
    """The integral then runs, exactly, from the cut; the ledger closes as before."""
    E, g = _NODES_MELT
    T, cut = 400.0, 1.7e-3
    out = s_vib(E, g, T, low_e_cut=cut, kind="classical", quadrature="exact")
    g_cut = float(np.interp(cut, E, g))
    E_kept = np.concatenate([[cut], E[E > cut]])
    g_kept = np.concatenate([[g_cut], g[E > cut]])
    assert out["weight_below_cut"] == pytest.approx(0.5 * (g[0] + g_cut) * cut, rel=1e-12)
    assert out["dos_modes"] == pytest.approx(
        out["weight_below_cut"] + float(np.trapezoid(g_kept, E_kept)), rel=1e-12)
    assert out["S_J_per_mol_K_of_dos"] == pytest.approx(
        _independent_classical_S(E_kept, g_kept, T), rel=1e-12)


def test_exact_takes_the_same_negative_energy_policy():
    E = np.array([-0.002, -0.001, 0.0, 0.01, 0.02])
    g = np.array([0.0, 2.0, 0.0, 1.0, 1.0])
    for kind in KINDS:
        with pytest.raises(ValueError, match="negative"):
            s_vib(E, g, 300.0, low_e_cut=0.0, kind=kind, quadrature="exact")
        out = s_vib(E, g, 300.0, low_e_cut=0.0, kind=kind, quadrature="exact",
                    on_negative="drop")
        assert out["weight_negative"] == pytest.approx(0.002, rel=1e-12)
        assert np.isfinite(out["S_J_per_mol_K_of_dos"])


def test_exact_ignores_a_zero_width_panel():
    """A repeated energy is a panel of width 0: it carries no weight, not a nan."""
    E, g = _NODES_MELT
    E2 = np.insert(E, 2, E[2])
    g2 = np.insert(g, 2, g[2])
    for kind in KINDS:
        a = s_vib(E, g, 400.0, low_e_cut=0.0, kind=kind, quadrature="exact")
        b = s_vib(E2, g2, 400.0, low_e_cut=0.0, kind=kind, quadrature="exact")
        assert b["S_J_per_mol_K_of_dos"] == pytest.approx(a["S_J_per_mol_K_of_dos"],
                                                          rel=1e-14)
