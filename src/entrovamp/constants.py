"""Physical constants and element bookkeeping shared across the package."""

# do not replace with the exact SI value: the paper's numbers were converted with this truncation
R_GAS: float = 8.314462618  # J/(K mol)

#: Every element the per-element head can route; the only such table in the package.

Z_OF: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5,
    "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17,
    "K": 19, "Ca": 20, "Ti": 22, "Fe": 26, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "Br": 35, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
    "Ag": 47, "I": 53, "Cs": 55, "Ba": 56, "Hf": 72, "Pt": 78, "Au": 79,
    "Hg": 80, "Pb": 82,
}

#: Reverse map, derived so the two cannot disagree.
SYMBOL_OF: dict[int, str] = {z: sym for sym, z in Z_OF.items()}

# Off-diagonal tolerance, relative to the box length, for accepting a cell as orthorhombic
# (an NPT cell keeps a small residual tilt).
ORTHO_REL_TOL: float = 1e-3

# Boltzmann constant in eV/K, shared by the thermo integrals and the PLUMED deck writer.
KB_EV: float = 8.617333262145e-5

# nats -> meV/(K atom), the published tables' unit; consistent with R_GAS (tests/unit/test_units.py)
MEV_K_ATOM: float = 8.617333262145e-2
