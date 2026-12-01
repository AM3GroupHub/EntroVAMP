"""Gates on the quantum-harmonic integrals themselves: closed forms, limits, policies.

No external data — everything here is analytic, so these tests pin `k_B`, the `3N`
normalization and the two explicit policies (`low_e_cut`, `on_negative`) even on a
machine with none of the reference trees.
"""
import numpy as np
import pytest

from entrovamp.constants import R_GAS
from entrovamp.thermo import f_vib, s_vib, u_vib

KB_EV = 8.617333262145e-5
NA = 6.02214076e23
EV_TO_J = 1.602176634e-19

# The package reports through R_GAS (entrovamp.constants), which is the CODATA molar
# gas constant truncated to 10 digits; KB_EV * EV_TO_J * NA is the same number to
# 1.8e-11 relative. Gates tighter than that use R_GAS so they test the physics rather
# than the last digit of a constant this task does not own.


def _einstein_dos(E0=0.025, n_modes=3.0, width=1e-5, npts=200001):
    """A narrow Gaussian at E0, normalized to n_modes."""
    E = np.linspace(max(E0 - 40 * width, 1e-9), E0 + 40 * width, npts)
    g = np.exp(-0.5 * ((E - E0) / width) ** 2)
    g *= n_modes / np.trapezoid(g, E)
    return E, g


def test_matches_analytic_einstein_solid():
    T, E0, n = 300.0, 0.025, 3.0
    E, g = _einstein_dos(E0, n)
    x = E0 / (KB_EV * T)
    expected = n * (x / np.expm1(x) - np.log(-np.expm1(-x))) * KB_EV * EV_TO_J * NA
    got = s_vib(E, g, T)["S_J_per_mol_K_of_dos"]
    assert got == pytest.approx(expected, rel=1e-6)


def test_thermodynamic_identity_s_equals_u_minus_f_over_t():
    T = 500.0
    E, g = _einstein_dos()
    S = s_vib(E, g, T)["S_J_per_mol_K_of_dos"]
    F = f_vib(E, g, T)["F_J_per_mol_of_dos"]
    U = u_vib(E, g, T)["U_J_per_mol_of_dos"]
    assert S == pytest.approx((U - F) / T, rel=1e-10)


def test_classical_high_temperature_limit():
    """S -> 3N k_B [1 + ln(k_B T / E0)] when k_B T >> E0."""
    T, E0, n = 5000.0, 0.005, 3.0
    E, g = _einstein_dos(E0, n)
    expected = n * (1.0 + np.log(KB_EV * T / E0)) * KB_EV * EV_TO_J * NA
    assert s_vib(E, g, T)["S_J_per_mol_K_of_dos"] == pytest.approx(expected, rel=2e-3)


def test_negative_modes_raise_by_default():
    E = np.array([-0.001, 0.0, 0.01, 0.02])
    g = np.array([0.1, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="negative"):
        s_vib(E, g, 300.0)


def test_negative_modes_can_be_dropped_and_are_reported():
    E = np.array([-0.001, 0.0, 0.01, 0.02])
    g = np.array([0.1, 0.0, 1.0, 1.0])
    out = s_vib(E, g, 300.0, on_negative="drop")
    assert out["weight_negative"] > 0.0


# --- added gates -----------------------------------------------------------------


def test_einstein_internal_energy_and_free_energy_closed_form():
    """U and F must match the same oscillator in closed form, ZPE included.

    The Einstein test above pins S alone; if `f_vib` and `u_vib` shared a sign error
    in the zero-point term, S = (U - F)/T would still hold and nothing else would
    catch it. The Gaussian is narrowed to 1e-7 eV here because F is a near-cancellation
    between the zero-point term and the thermal one - 1% of the ZPE at 300 K - so the
    O(width^2) broadening of the delta function, invisible in S, is a 1e-5 relative
    error in F at the default width.
    """
    T, E0, n = 300.0, 0.025, 3.0
    E, g = _einstein_dos(E0, n, width=1e-7)
    x = E0 / (KB_EV * T)
    scale = n * R_GAS / KB_EV  # == n * EV_TO_J * NA, via the package's reporting constant
    u_expected = (0.5 * E0 + E0 / np.expm1(x)) * scale
    f_expected = (0.5 * E0 + KB_EV * T * np.log(-np.expm1(-x))) * scale
    assert u_vib(E, g, T)["U_J_per_mol_of_dos"] == pytest.approx(u_expected, rel=1e-8)
    assert f_vib(E, g, T)["F_J_per_mol_of_dos"] == pytest.approx(f_expected, rel=1e-8)


def test_zero_point_energy_is_the_zero_temperature_limit_of_f_and_u():
    """As T -> 0 both F and U collapse onto the zero-point energy sum(E/2)."""
    E0, n = 0.025, 3.0
    E, g = _einstein_dos(E0, n, width=1e-7)
    zpe = 0.5 * E0 * n * R_GAS / KB_EV
    assert f_vib(E, g, 1.0)["F_J_per_mol_of_dos"] == pytest.approx(zpe, rel=1e-12)
    assert u_vib(E, g, 1.0)["U_J_per_mol_of_dos"] == pytest.approx(zpe, rel=1e-12)
    assert s_vib(E, g, 1.0)["S_J_per_mol_K_of_dos"] == pytest.approx(0.0, abs=1e-30)


def test_result_is_linear_in_the_dos_normalization():
    """Every quantity is extensive in the mode count: 2x the DOS area is 2x the answer.

    This is the contract that makes a per-mode DOS (area 1) and a phonopy DOS
    (area 3N) both usable without a hidden rescaling inside the module.
    """
    T = 400.0
    E, g = _einstein_dos()
    one = s_vib(E, g, T)["S_J_per_mol_K_of_dos"]
    two = s_vib(E, 2.0 * g, T)["S_J_per_mol_K_of_dos"]
    assert two == pytest.approx(2.0 * one, rel=1e-12)


def test_low_energy_cut_weight_is_reported_and_accounts_for_the_whole_deficit():
    """A liquid-like DOS with finite g(0): the cut must be visible, not silent.

    g(E) = const on [0, E_max] is the pathological case the explicit cut exists for -
    the entropy integrand diverges as -ln(E) at the bottom, so the answer genuinely
    depends on the cut. The reported weight must equal the exact area below the cut,
    or the caller cannot tell how much of the spectrum was thrown away.
    """
    E = np.linspace(0.0, 0.05, 5001)
    g = np.full_like(E, 1.0 / 0.05)  # area 1, finite at E = 0
    for cut in (1e-6, 1e-4, 1e-3):
        out = s_vib(E, g, 933.0, low_e_cut=cut)
        assert out["weight_below_cut"] == pytest.approx(cut / 0.05, rel=1e-9)
        assert out["weight_negative"] == 0.0
    # The divergence is real: moving the cut by three decades removes 2% of the modes
    # but 5% of the entropy, because -ln(E) weights exactly those modes most. That is
    # why the cut cannot be a hidden epsilon chosen by the library.
    loose = s_vib(E, g, 933.0, low_e_cut=1e-3)["S_J_per_mol_K_of_dos"]
    tight = s_vib(E, g, 933.0, low_e_cut=1e-6)["S_J_per_mol_K_of_dos"]
    assert (tight - loose) / tight > 0.03


def test_low_energy_cut_partition_is_exact_at_an_off_grid_threshold():
    """The cut splits the trapezoid panel it lands inside; no panel is lost.

    A cut that falls between two samples must not be rounded to a grid point: the
    reported weight and the integrated remainder have to add up to the total area.
    """
    E = np.linspace(0.0, 0.05, 101)  # spacing 5e-4, so 1.7e-4 is mid-panel
    g = np.full_like(E, 20.0)  # area 1
    cut = 1.7e-4
    out = s_vib(E, g, 300.0, low_e_cut=cut)
    assert out["weight_below_cut"] == pytest.approx(cut * 20.0, rel=1e-12)


def test_zero_low_energy_cut_is_rejected():
    """low_e_cut=0 would evaluate the divergent integrand at E=0 and return nan."""
    E = np.linspace(0.0, 0.05, 101)
    g = np.full_like(E, 20.0)
    with pytest.raises(ValueError, match="low_e_cut"):
        s_vib(E, g, 300.0, low_e_cut=0.0)


def test_dropped_negative_weight_equals_the_exact_negative_area():
    """The reported negative weight is the integral over E < 0, interpolated at 0."""
    E = np.array([-0.002, -0.001, 0.0, 0.01, 0.02])
    g = np.array([0.0, 2.0, 0.0, 1.0, 1.0])
    out = s_vib(E, g, 300.0, on_negative="drop")
    assert out["weight_negative"] == pytest.approx(0.002, rel=1e-12)  # two triangles


def test_dropping_negatives_does_not_leak_weight_into_the_divergence():
    """The answer must not depend on HOW MUCH negative weight was dropped.

    The failure mode this guards against is sort-and-clip, which folds every negative
    sample onto E ~ 0 where -ln(E) is huge; the entropy would then swing with the size
    of the imaginary branch. Both spectra below share the positive branch and the
    value of g at the zero crossing, and differ only in the size of the negative lobe,
    so a correct drop gives bitwise-comparable entropies.
    """
    E_pos = np.linspace(1e-4, 0.05, 2001)
    g_pos = np.full_like(E_pos, 20.0)
    E_neg = np.array([-0.02, -0.01, -1e-3])
    small = s_vib(
        np.concatenate([E_neg, E_pos]),
        np.concatenate([np.array([5.0, 40.0, 0.0]), g_pos]),
        300.0,
        on_negative="drop",
    )
    large = s_vib(
        np.concatenate([E_neg, E_pos]),
        np.concatenate([np.array([50.0, 400.0, 0.0]), g_pos]),
        300.0,
        on_negative="drop",
    )
    assert large["S_J_per_mol_K_of_dos"] == pytest.approx(small["S_J_per_mol_K_of_dos"], rel=1e-12)
    assert large["weight_negative"] > 9.0 * small["weight_negative"]
    assert small["weight_negative"] > 0.2


def test_all_three_functions_report_both_weights_and_the_mode_count():
    E = np.array([-0.001, 0.005, 0.01, 0.02])
    g = np.array([1.0, 1.0, 1.0, 1.0])
    for fn, key in _FUNCTIONS:
        out = fn(E, g, 300.0, low_e_cut=1e-3, on_negative="drop")
        assert set(out) == {key, "kind", "quadrature", "dos_modes", "weight_below_cut",
                            "weight_negative"}
        assert out["weight_negative"] > 0.0
        assert np.isfinite(out[key])


# --- the normalization convention, which is half of the returned unit -------------

#: (function, the key it puts its value under). The key names the convention on
#: purpose: `S_J_per_mol_K` alone let a per-mode DOS be read as a per-atom entropy.
_FUNCTIONS = (
    (s_vib, "S_J_per_mol_K_of_dos"),
    (f_vib, "F_J_per_mol_of_dos"),
    (u_vib, "U_J_per_mol_of_dos"),
)


def test_per_atom_is_exactly_three_times_per_mode():
    """The factor that was silently lost: 3 modes to an atom, in all three functions.

    `vacf_vdos` used to return a DOS of area 1 (per MODE) while the pipeline the design
    advertised read the result as J/(K mol) of ATOMS -- one third of the truth, with
    nothing in the key or the return value to say which. Every existing test used one
    normalization on both sides of its assertion, so none of them could see it. This
    one puts both conventions in the same assertion: the same spectrum, areas 1 and 3,
    must differ by exactly 3, and `dos_modes` must say which is which.
    """
    T = 933.0
    E, g3 = _einstein_dos(E0=0.020, n_modes=3.0)   # per atom
    g1 = g3 / 3.0                                   # per mode, same spectrum
    for fn, key in _FUNCTIONS:
        per_atom, per_mode = fn(E, g3, T), fn(E, g1, T)
        assert per_atom["dos_modes"] == pytest.approx(3.0, rel=1e-12)
        assert per_mode["dos_modes"] == pytest.approx(1.0, rel=1e-12)
        assert per_atom[key] == pytest.approx(3.0 * per_mode[key], rel=1e-12), key


def test_the_mode_count_is_the_caller_s_normalization_not_the_integrated_one():
    """`dos_modes` reports the DOS as HANDED IN, and the ledger closes exactly.

    The value is only interpretable next to the mode count it belongs to, so that
    count must be the one the caller chose -- before `low_e_cut` and `on_negative`
    removed anything -- and the removed weights must account for the whole difference.
    Reporting the post-cut area instead would make `dos_modes` drift with a modelling
    choice and quietly stop meaning "per mole of atoms".
    """
    E = np.concatenate([np.array([-0.002, -0.001, 0.0]), np.linspace(1e-5, 0.05, 2001)])
    g = np.concatenate([np.array([0.0, 4.0, 0.0]), np.full(2001, 60.0)])
    out = s_vib(E, g, 933.0, low_e_cut=1e-3, on_negative="drop")
    total = float(np.trapezoid(g, E))
    assert out["dos_modes"] == pytest.approx(total, rel=1e-12)
    assert out["weight_negative"] > 0.0 and out["weight_below_cut"] > 0.0
    # the integrated remainder, recovered from a cut-free, negative-free integral
    E_kept = np.concatenate([[1e-3], E[E > 1e-3]])
    g_kept = np.concatenate([[float(np.interp(1e-3, E, g))], g[E > 1e-3]])
    integrated = float(np.trapezoid(g_kept, E_kept))
    assert out["dos_modes"] == pytest.approx(
        out["weight_negative"] + out["weight_below_cut"] + integrated, rel=1e-12)


def test_unknown_negative_policy_is_rejected_even_without_negative_modes():
    E, g = _einstein_dos()
    with pytest.raises(ValueError, match="on_negative"):
        s_vib(E, g, 300.0, on_negative="clip")


def test_frozen_modes_do_not_overflow():
    """At tiny T, x = E/kT is thousands: exp(x) overflows, the mode must give 0, not nan."""
    E, g = _einstein_dos(E0=0.05, n_modes=3.0)
    out = s_vib(E, g, 1e-3)
    assert out["S_J_per_mol_K_of_dos"] == pytest.approx(0.0, abs=1e-30)


def test_the_entropy_of_a_finite_g0_spectrum_converges_as_the_cut_goes_to_zero():
    """The claim the whole low_e_cut policy rests on, on a synthetic melt-like DOS.

    A liquid has finite `g(0)`, so the integrand goes as `g(0)*(1 - ln(E/kT))` and
    diverges logarithmically. A log is integrable --
    `int_0^d (1 - ln(E/kT)) dE = d*(2 - ln(d/kT)) -> 0` -- so `S` has a finite
    `low_e_cut -> 0` limit and the cut is a REGULATOR, not a modelling choice. If that
    were false, an `S_vib` of a liquid would be one point on a divergent curve, a
    choice of cut.

    What "converges" means numerically here is bounded, not constant: the trapezoid
    rule's first panel samples `-ln(cut)` at its left edge, so the sum creeps up by
    `0.5 * R_GAS * g(0) * dE * ln(10)` per decade. That term is asserted too, because
    its SIZE is what makes the creep negligible and its FORM is what says it is
    quadrature rather than physics -- a genuinely divergent integral would not scale
    with the grid spacing.
    """
    kT = KB_EV * 933.0
    dE = 2.0e-6
    E = np.arange(0.0, 0.05, dE)
    g0 = 20.0
    g = g0 + 400.0 * E            # finite g(0), rising -- a melt, not a crystal
    g = g * (3.0 / np.trapezoid(g, E))
    g0 = float(g[0])

    cuts = [1e-18, 1e-15, 1e-12, 1e-9, 1e-6]
    S = [s_vib(E, g, 933.0, low_e_cut=c)["S_J_per_mol_K_of_dos"] for c in cuts]

    # bounded over six decades, and monotonically DOWN as the cut rises
    assert all(np.isfinite(S))
    assert S == sorted(S, reverse=True)
    assert S[0] - S[-1] < 0.01 * S[-1], (
        f"S moved by {S[0] - S[-1]:.4g} over six decades of cut; a convergent integral "
        "must not depend on the regulator at that level")

    # and the residual creep is exactly the first panel's trapezoid error
    per_decade = (S[0] - S[2]) / 6.0          # 1e-18 -> 1e-12
    predicted = 0.5 * R_GAS * g0 * dE * np.log(10.0)
    assert per_decade == pytest.approx(predicted, rel=0.02), (
        f"creep {per_decade:.4g} per decade against the trapezoid prediction "
        f"{predicted:.4g}: if these part company the creep is not quadrature")


def test_a_crystal_like_spectrum_does_not_even_creep():
    """`g ~ E^2` kills the divergence before it starts, so a solid is cut-independent.

    This is the contrast that makes the liquid result meaningful: the same sweep that
    moves a melt by 3.9% at 1e-3 eV must leave a crystal alone, or the effect is an
    artefact of the estimator rather than the physics of a finite `g(0)`.
    """
    E = np.arange(0.0, 0.05, 2.0e-6)
    g = E ** 2
    g = g * (3.0 / np.trapezoid(g, E))
    S = {c: s_vib(E, g, 933.0, low_e_cut=c)["S_J_per_mol_K_of_dos"]
         for c in (1e-18, 1e-12, 1e-6, 1e-4)}

    # over twelve decades the cut is invisible to the last digit the quadrature has
    assert S[1e-12] == pytest.approx(S[1e-18], rel=1e-12)
    assert S[1e-6] == pytest.approx(S[1e-18], rel=1e-9)

    # and even a cut 100x higher costs 3.5e-8 relative, because what it removes scales
    # as int_0^c E^2 (-ln E) dE ~ c^3 -- the mechanism, not a tolerance
    assert S[1e-4] == pytest.approx(S[1e-18], rel=1e-6)
    assert abs(S[1e-4] / S[1e-18] - 1.0) > 1e-9, (
        "a crystal's cut dependence should be tiny but not exactly zero; an exact zero "
        "would mean the cut is not reaching the integral at all")
