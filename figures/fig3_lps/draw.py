"""Entropy and phase stability of the Li3PS4 polymorphs (fig:lps_stability): structures, Li configurational entropy, Li eigenvalues at 450 K, Li timescales and the free energies from T0 = 350 K."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent              # this directory is figures/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import lps_fig3 as lf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402,F401  (the notebook closes figures with it)
from PIL import Image  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"fig3_lps.pdf": "Fig3_LPS.pdf"}


def figdata() -> dict:
    """The arrays of panels b-e and the numbers panel e prints (``fig3_lps.npz``)."""
    with np.load(FIGDATA / "fig3_lps.npz") as z:
        return {k: z[k] for k in z.files}


def renders() -> dict:
    """Panel a: the three renders at the size they are drawn, RGBA."""
    return {p: np.asarray(Image.open(FIGDATA / f"structure_{p}.png").convert("RGBA")) for p in lf.PH}


def figure():
    """The 7.2 x 4.39 in page at its printed size."""
    return lf.fig3_figure(figdata(), renders())


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/fig3_lps/``)."""
    target = (Path(out) if out is not None else OUT) / "fig3_lps.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
