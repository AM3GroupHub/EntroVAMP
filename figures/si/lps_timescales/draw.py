"""fig:si_lps_timescales: the share of time Li3PS4's Li atoms spend in state visits under 1 ps, and their vibrational spectra at 300-800 K."""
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
REFERENCE = {"si_lps_timescales.pdf": "SI/SI_LPS_timescales.pdf"}


def figdata() -> dict:
    """``share_T_K_<phase>``, ``share_lt_1ps_percent_<phase>``, ``E_meV``, ``vdos_T_K``
    and ``g_Li_per_meV_<phase>_<T>K``."""
    with np.load(FIGDATA / "si_lps_timescales.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 1.95 in page at its printed size."""
    d = figdata()
    share = {p: (d[f"share_T_K_{p}"], d[f"share_lt_1ps_percent_{p}"]) for p in lt.PH}
    temps = [int(t) for t in d["vdos_T_K"]]
    g = {(p, t): d[f"g_Li_per_meV_{p}_{t}K"] for p in lt.PH for t in temps}
    return lt.timescales_figure(share, d["E_meV"], temps, g)


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_timescales/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_timescales.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
