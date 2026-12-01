"""The trajectory -> VDOS half: unit conversions and the VACF spectrum, on synthetic data.

`read_dos`'s unit handling, and `vacf_vdos`'s normalization, frequency axis,
centre-of-mass removal, mass weighting and refusals.
"""
from __future__ import annotations

import numpy as np
import pytest

from entrovamp.thermo import MODES_PER_ATOM, PLANCK_EVS, read_dos, vacf_vdos

DT_FS = 10.0


# --- read_dos: the unit axis and its Jacobian -------------------------------------


def _write_dos(tmp_path, x, g, header="# test\n"):
    p = tmp_path / "dos.dat"
    p.write_text(header + "\n".join(f"{a:.12e} {b:.12e}" for a, b in zip(x, g)) + "\n")
    return p


@pytest.mark.parametrize(
    "unit,factor",
    [
        ("eV", 1.0),
        ("meV", 1.0e-3),
        ("THz", PLANCK_EVS * 1e12),
        ("Hz", PLANCK_EVS),
        ("cm-1", 1.239841984e-4),
    ],
)
def test_read_dos_axis_conversion_preserves_the_mode_count(tmp_path, unit, factor):
    """Same spectrum in any unit -> same energies AND same area.

    The area is the mode count; a conversion that moves the axis but not the density
    would scale every thermodynamic quantity by the conversion factor.
    """
    x = np.linspace(0.0, 10.0, 51)
    g = np.exp(-((x - 5.0) ** 2))
    E, gg = read_dos(_write_dos(tmp_path, x, g), unit=unit)
    assert np.allclose(E, x * factor, rtol=0, atol=1e-18 + 1e-12 * abs(factor))
    assert np.trapezoid(gg, E) == pytest.approx(np.trapezoid(g, x), rel=1e-12)


def test_read_dos_sorts_by_energy_and_keeps_pairs(tmp_path):
    x = np.array([3.0, 1.0, 2.0, -1.0])
    g = np.array([30.0, 10.0, 20.0, -1.0])
    E, gg = read_dos(_write_dos(tmp_path, x, g), unit="eV")
    assert np.allclose(E, [-1.0, 1.0, 2.0, 3.0])
    assert np.allclose(gg, [-1.0, 10.0, 20.0, 30.0])


def test_read_dos_rejects_an_unknown_unit(tmp_path):
    p = _write_dos(tmp_path, np.arange(5.0), np.ones(5))
    with pytest.raises(ValueError, match="unit"):
        read_dos(p, unit="rydberg")


def test_read_dos_skips_a_non_numeric_header(tmp_path):
    """The shipped reference file's first line is `E_eV  VDOS_normalized`."""
    p = _write_dos(tmp_path, np.arange(5.0), np.ones(5), header="E_eV  VDOS_normalized\n")
    E, g = read_dos(p, unit="eV")
    assert E.size == 5


# --- vacf_vdos: properties that hold for any trajectory ---------------------------


def _rng_velocities(n_frames=512, n_atoms=8, seed=0):
    return np.random.default_rng(seed).normal(size=(n_frames, n_atoms, 3))


def test_vacf_vdos_is_normalized_per_atom_and_on_the_right_axis():
    """Area 3, not 1: `vacf_vdos` returns a PER-ATOM DOS (three modes to an atom).

    The area is half of the unit of everything `harmonic.py` computes from this
    spectrum, and it used to be 1 -- a per-MODE DOS, which the advertised
    `vacf_vdos -> s_vib` pipeline then reported as J/(K mol) of atoms, three times too
    small. The number 3 is pinned against the exported constant AND against the
    literal, so renaming the constant to something else cannot move the convention.
    """
    v = _rng_velocities()
    E, g = vacf_vdos(v, dt_fs=DT_FS)
    assert MODES_PER_ATOM == 3
    assert np.trapezoid(g, E) == pytest.approx(3.0, rel=1e-12)
    assert np.trapezoid(g, E) == pytest.approx(float(MODES_PER_ATOM), rel=1e-12)
    assert E[0] == 0.0
    # Nyquist energy h/(2 dt); nothing above it can be represented.
    assert E[-1] == pytest.approx(PLANCK_EVS / (2 * DT_FS * 1e-15), rel=1e-12)
    assert np.all(np.diff(E) > 0)


def test_vacf_vdos_finds_a_single_oscillation_frequency():
    """A pure cosine at f0 must put its weight at E = h f0, not somewhere else.

    This is the gate on the energy axis itself: a factor-of-2pi or a dt in the wrong
    unit would move the peak, and nothing else in this file would notice.
    """
    n, dt_fs = 4096, 4.0
    f_thz = 5.0  # 5 THz
    t = np.arange(n) * dt_fs * 1e-15
    v = np.zeros((n, 2, 3))
    v[:, :, 0] = np.cos(2 * np.pi * f_thz * 1e12 * t)[:, None]
    E, g = vacf_vdos(v, dt_fs=dt_fs, window="hann", remove_com=False)
    assert E[int(np.argmax(g))] == pytest.approx(f_thz * 1e12 * PLANCK_EVS, rel=2e-3)


def test_vacf_vdos_removes_centre_of_mass_drift():
    """A rigid drift is a zero-frequency mode; left in, it lands on the divergence."""
    v = _rng_velocities()
    drifting = v + np.array([3.0, 0.0, 0.0])
    E, g_keep = vacf_vdos(drifting, dt_fs=DT_FS, remove_com=False)
    _, g_drop = vacf_vdos(drifting, dt_fs=DT_FS, remove_com=True)
    _, g_ref = vacf_vdos(v, dt_fs=DT_FS, remove_com=True)
    assert g_keep[0] > 10.0 * g_drop[0]
    assert np.allclose(g_drop, g_ref, atol=1e-12)


def test_vacf_vdos_mass_weighting_reweights_the_species():
    """Two species with different masses: the heavy one must dominate the spectrum."""
    rng = np.random.default_rng(1)
    n = 1024
    t = np.arange(n)
    v = np.zeros((n, 2, 3))
    v[:, 0, 0] = np.cos(2 * np.pi * t / 8.0)  # fast atom
    v[:, 1, 0] = np.cos(2 * np.pi * t / 32.0)  # slow atom
    v += 1e-6 * rng.normal(size=v.shape)
    _, g_equal = vacf_vdos(v, dt_fs=DT_FS, remove_com=False)
    _, g_heavy = vacf_vdos(v, dt_fs=DT_FS, masses=np.array([1.0, 100.0]), remove_com=False)
    i_fast, i_slow = n // 8, n // 32  # rFFT bin of a cosine of period P samples is n/P
    assert g_equal[i_fast] == pytest.approx(g_equal[i_slow], rel=1e-3)
    # weighting by m=100 vs m=1 must transfer the ratio exactly
    assert g_heavy[i_slow] / g_heavy[i_fast] == pytest.approx(100.0, rel=1e-3)


def test_vacf_vdos_rejects_bad_shapes():
    with pytest.raises(ValueError, match="shape"):
        vacf_vdos(np.zeros((10, 4)), dt_fs=DT_FS)
    with pytest.raises(ValueError, match="masses"):
        vacf_vdos(np.zeros((10, 4, 3)), dt_fs=DT_FS, masses=np.ones(3))
    with pytest.raises(ValueError, match="window"):
        vacf_vdos(np.zeros((10, 4, 3)), dt_fs=DT_FS, window="blackman")

