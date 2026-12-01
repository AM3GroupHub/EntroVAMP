"""Vibrational thermodynamics from a density of states g(E), E in eV: :func:`vacf_vdos` (velocities; per atom,
int g dE = 3) or :func:`read_dos` (a file; phonopy's per cell, 3 x natom), then :func:`s_vib`, :func:`f_vib`,
:func:`u_vib`, :func:`zpe`. Results are per mole of whatever int g dE counts, returned beside them as
``dos_modes``: ``s_vib(*vacf_vdos(v, dt_fs, masses=m), T)["S_J_per_mol_K_of_dos"]`` is J/(K mol of atoms)."""
from .harmonic import KB_EV, f_vib, s_vib, u_vib, zpe
from .vdos import (MODES_PER_ATOM, PLANCK_EVS, SegmentedSpectrum, read_dos, vacf_vdos,
                   vacf_vdos_stream)

__all__ = [
    "read_dos",
    "vacf_vdos",
    "vacf_vdos_stream",
    "SegmentedSpectrum",
    "s_vib",
    "f_vib",
    "u_vib",
    "zpe",
    "KB_EV",
    "PLANCK_EVS",
    "MODES_PER_ATOM",
]
