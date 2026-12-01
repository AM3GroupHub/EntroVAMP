"""fig:si_lps_sitemap: the share of time each learned Li state of the three Li3PS4 polymorphs spends at each crystallographic Li site, at 350 and 450 K."""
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
REFERENCE = {"si_lps_sitemap.pdf": "SI/SI_LPS_sitemap.pdf"}


def figdata() -> dict:
    """``temperatures_K``, ``on_site_<phase>_<T>K`` (states x site families) and
    ``time_share_<phase>_<T>K`` (states)."""
    with np.load(FIGDATA / "si_lps_sitemap.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 164 mm x 3.75 in page at its printed size."""
    d = figdata()
    temps = [int(t) for t in d["temperatures_K"]]
    on_site = {(p, t): d[f"on_site_{p}_{t}K"] for p in ls.PH for t in temps}
    share = {(p, t): d[f"time_share_{p}_{t}K"] for p in ls.PH for t in temps}
    return ls.sitemap_figure(temps, on_site, share)


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_sitemap/``)."""
    target = (Path(out) if out is not None else OUT) / "si_lps_sitemap.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, metadata={"CreationDate": None})]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
