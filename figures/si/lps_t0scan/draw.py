"""Free energies for different reference temperatures (fig:si_lps_t0scan): F - F_gamma and F_alpha - F_beta of the Li3PS4 polymorphs for T0 = 300, 325, 337.5 and 350 K."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import lps_fig3 as lf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402,F401  (the notebook closes figures with it)

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_lps_t0scan.pdf": "SI/SI_LPS_t0scan.pdf"}


def figdata() -> dict:
    """The arrays of the four columns (``si_lps_t0scan.npz``)."""
    with np.load(FIGDATA / "si_lps_t0scan.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 3.45 in page at its printed size."""
    return lf.t0scan_figure(figdata())


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_t0scan/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_t0scan.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
