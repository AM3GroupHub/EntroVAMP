"""The unit boundaries, asserted rather than trusted.

Every reported entropy crosses exactly one conversion from nats: R_GAS for
J/(K mol), MEV_K_ATOM for the meV/(K atom) the LPS free-energy table uses. Applying
one of them twice, or forgetting it, is a clean factor that still looks plausible on
a plot -- 96.485 between the two unit systems, 8.3 against a bare nat. So the
relations between the constants are pinned here.
"""
import pytest

from entrovamp.constants import KB_EV, MEV_K_ATOM, R_GAS

# elementary charge x Avogadro / 1000: J/(K mol) per meV/(K atom)
EV_NA_OVER_1000 = 1.602176634e-19 * 6.02214076e23 / 1000.0


def test_the_two_entropy_units_are_consistent_with_each_other():
    assert R_GAS / MEV_K_ATOM == pytest.approx(EV_NA_OVER_1000, rel=1e-6)
    assert EV_NA_OVER_1000 == pytest.approx(96.485, rel=1e-4)


def test_mev_per_k_atom_is_kb_on_the_mev_axis():
    assert MEV_K_ATOM == pytest.approx(KB_EV * 1000.0, rel=1e-12)


def test_a_known_entropy_converts_both_ways():
    """R ln 2 per atom, in both unit systems."""
    import math
    nats = math.log(2.0)
    assert nats * R_GAS == pytest.approx(5.7632, abs=1e-4)          # J/(K mol)
    assert nats * MEV_K_ATOM == pytest.approx(0.0597308, abs=1e-6)  # meV/(K atom)
    # and the ratio is the conversion, not an independent number
    assert (nats * R_GAS) / (nats * MEV_K_ATOM) == pytest.approx(96.485, rel=1e-4)

