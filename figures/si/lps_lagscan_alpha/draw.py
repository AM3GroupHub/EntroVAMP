"""fig:si_lps_lagscan_alpha: eigenvalues of the Li transition matrix against lag time in alpha-Li3PS4, for the K used and for K + 1."""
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

PHASE = "alpha"
FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {f"si_lps_lagscan_{PHASE}.pdf": f"SI/SI_LPS_lagscan_{PHASE}.pdf"}


def figdata() -> dict:
    """``temperatures_K``, ``K`` and, per temperature T and k = K, K + 1,
    ``lags_ps_<T>K_K<k>`` and ``eig_<T>K_K<k>``."""
    with np.load(FIGDATA / f"si_lps_lagscan_{PHASE}.npz") as z:
        return {k: z[k] for k in z.files}


def models(d: dict) -> dict:
    """``{(T, k): (lags in ps, eigenvalues (n_lags, k))}`` for every model of the page."""
    return {(int(t), k): (d[f"lags_ps_{t}K_K{k}"], d[f"eig_{t}K_K{k}"])
            for t, kk in zip(d["temperatures_K"], d["K"]) for k in (int(kk), int(kk) + 1)}


def figure():
    """The 164 x 170 mm page at its printed size."""
    d = figdata()
    return lk.lagscan_figure(d["temperatures_K"], d["K"], models(d))


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/lps_lagscan_<phase>/``)."""
    (name,) = REFERENCE
    target = (Path(out) if out is not None else OUT) / name
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
