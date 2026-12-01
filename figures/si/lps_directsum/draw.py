"""The direct sum against the integral (fig:si_lps_directsum): entropy change and free energies of the three Li3PS4 polymorphs from 350 K."""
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
REFERENCE = {"si_lps_directsum.pdf": "SI/SI_LPS_directsum.pdf"}


def figdata() -> dict:
    """The arrays of panels a and b (``si_lps_directsum.npz``)."""
    with np.load(FIGDATA / "si_lps_directsum.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 3.40 in page at its printed size."""
    return lf.directsum_figure(figdata())


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_directsum/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_directsum.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
