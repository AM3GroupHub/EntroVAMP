"""fig:si_lps_potential: energies and forces of the fine-tuned Li3PS4 potential against DFT on two held-out test sets, 800 K (gamma, beta, alpha) and 950 and 1000 K (beta, alpha)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import lps_timescales_potential as lt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402,F401  (the notebook closes figures with it)

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_lps_potential.pdf": "SI/SI_LPS_potential.pdf"}
#: the polymorphs of each test set, in the order the package draws them (gamma on top)
PHASES = {"800K": ("alpha", "beta", "gamma"), "950_1000K": ("alpha", "beta")}


def figdata() -> dict:
    """Per test set ``<set>`` (``800K``, ``950_1000K``) and phase:
    ``energy_{dft,model}_eV_per_atom_<set>_<phase>``, ``force_{dft,model}_eV_per_A_<set>_<phase>``;
    per set ``mae_energy_meV_per_atom_<set>`` and ``mae_force_meV_per_A_<set>``."""
    with np.load(FIGDATA / "si_lps_potential.npz") as z:
        return {k: z[k] for k in z.files}


def sets(d: dict) -> dict:
    """The arrays of each test set as ``lps_timescales_potential.potential_figure`` takes them; the
    float32 force components as float64, the type the package draws (and takes the limits) in."""
    out = {}
    for key, phases in PHASES.items():
        out[key] = {
            "energy": {p: (d[f"energy_dft_eV_per_atom_{key}_{p}"],
                           d[f"energy_model_eV_per_atom_{key}_{p}"]) for p in phases},
            "force": {p: tuple(d[f"force_{s}_eV_per_A_{key}_{p}"].astype(np.float64)
                               for s in ("dft", "model")) for p in phases},
            "mae_energy": float(d[f"mae_energy_meV_per_atom_{key}"]),
            "mae_force": float(d[f"mae_force_meV_per_A_{key}"]),
        }
    return out


def figure():
    """The 164 mm x 5.10 in page at its printed size."""
    return lt.potential_figure(sets(figdata()))


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_potential/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_potential.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
