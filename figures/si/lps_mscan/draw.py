"""fig:si_lps_mscan: the local entropy of Li in the three Li3PS4 polymorphs against the number of neighbours m at 350-700 K."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import lps_states as ls  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402,F401  (the notebook closes figures with it)

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_lps_mscan.pdf": "SI/SI_LPS_mscan.pdf"}


def figdata() -> dict:
    """``m``, ``temperatures_K`` and ``S_loc_meV_per_K_<phase>`` (temperatures x m)."""
    with np.load(FIGDATA / "si_lps_mscan.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 2.05 in page at its printed size."""
    d = figdata()
    return ls.mscan_figure(d["m"], d["temperatures_K"],
                           {p: d[f"S_loc_meV_per_K_{p}"] for p in ls.PH})


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_mscan/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_mscan.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
