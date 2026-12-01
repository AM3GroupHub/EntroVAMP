"""fig:si_lps_nstates: the number of Li and S states of the three Li3PS4 polymorphs against temperature."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import lps_kselect as lk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402,F401  (the notebook closes figures with it)

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_lps_nstates.pdf": "SI/SI_LPS_nstates.pdf"}


def figdata() -> dict:
    """``temperatures_K`` and ``K_<element>_<phase>`` (one K per temperature)."""
    with np.load(FIGDATA / "si_lps_nstates.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 x 77 mm page at its printed size."""
    d = figdata()
    k = {(el, p): d[f"K_{el}_{p}"] for el in ("Li", "S") for p in lk.PHASES}
    return lk.nstates_figure(d["temperatures_K"], k)


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_nstates/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_nstates.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
