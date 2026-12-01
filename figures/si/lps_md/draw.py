"""fig:si_lps_md: U, V, S_vib and D_Li of the three Li3PS4 polymorphs against temperature, the P-P g(r) of gamma-Li3PS4 at 775-1000 K, and the reoriented PS4 against temperature."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import lps_sconfig_md as lsm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402,F401  (the notebook closes figures with it)

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_lps_md.pdf": "SI/SI_LPS_md.pdf"}


def figdata() -> dict:
    """Per polymorph ``T_K_<phase>``, ``U_<phase>``, ``U_err_<phase>``, ``V_<phase>``,
    ``V_err_<phase>``, ``Svib_<phase>``, ``T_K_D_<phase>``, ``D_Li_<phase>``,
    ``T_K_reoriented_<phase>`` and ``reoriented_<phase>``; the gamma g(r): ``gr_T_K``,
    ``r_A`` and ``g_PP``."""
    with np.load(FIGDATA / "si_lps_md.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 3.45 in page (464.882 x 248.4 pt) at its printed size."""
    return lsm.md_figure(figdata())


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_md/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_md.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
