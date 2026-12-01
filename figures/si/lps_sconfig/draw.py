"""fig:si_lps_sconfig: configurational entropy of the three Li3PS4 polymorphs, of the cell and its Li and S parts, against temperature."""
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
REFERENCE = {"si_lps_sconfig.pdf": "SI/SI_LPS_sconfig.pdf"}


def figdata() -> dict:
    """``temperatures_K`` and, per polymorph, ``cell_<phase>``, ``li_part_<phase>`` and
    ``s_part_<phase>`` (meV/K per atom of the cell; NaN where the S value does not exist)."""
    with np.load(FIGDATA / "si_lps_sconfig.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 2.05 in page (464.882 x 147.6 pt) at its printed size."""
    return lsm.sconfig_figure(figdata())


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_sconfig/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_sconfig.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
