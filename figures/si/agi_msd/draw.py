"""Fig. S1 (fig:Ag_msd): the mean squared displacement of Ag and I in alpha-, beta- and gamma-AgI at 400 K."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_agi_msd.pdf": "SI/SI_AgI_msd_NVT.pdf"}

#: (key, legend label, colour): the paper's AgI phase colours
PHASES = [("alpha", r"$\alpha$-AgI", "#7D58BB"), ("beta", r"$\beta$-AgI", "#39B8A5"),
          ("gamma", r"$\gamma$-AgI", "#EBA600")]
DASH = (0, (2.0, 1.4))               # I dashed, Ag solid
LW = 0.6
FS = 10.0
#: The page, in mm: one column, 87 x 66.
W, H = 87.0, 66.0
LM, RM, BM, TM = 16.0, 3.0, 11.0, 2.5


def figdata() -> dict:
    """``lag_ps``, ``window_ps`` and ``msd_<phase>_<Ag|I>`` (at the drawn lags)."""
    with np.load(FIGDATA / "si_agi_msd.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The 87 x 66 mm page at its printed size."""
    ps.use_arial(FS, extra={"ytick.minor.width": 0.4, "ytick.minor.size": 1.2})
    ink = ps.INK
    d = figdata()
    t = d["lag_ps"]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([LM / W, BM / H, (W - LM - RM) / W, (H - BM - TM) / H])
    ax.set_gid("axes")
    for ph, _label, col in PHASES:
        ax.plot(t, d[f"msd_{ph}_Ag"], color=col, lw=LW, zorder=3, gid=f"msd_{ph}_Ag")
        ax.plot(t, d[f"msd_{ph}_I"], color=col, lw=LW, ls=DASH, zorder=2, gid=f"msd_{ph}_I")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 700)
    ax.set_ylim(5e-4, 1000)                       # MSD(10 fs) = 9e-4 A^2
    ax.set_xticks([0.01, 0.1, 1, 10, 100])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100, 1000])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Lag time $\tau$ [ps]", labelpad=2.0)
    ax.set_ylabel("MSD [Å²]", labelpad=2.0)
    ax.tick_params(which="both", top=False, right=False, pad=2.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h_ph = [Line2D([], [], color=c, lw=LW) for _, _, c in PHASES]
    h_sp = [Line2D([], [], color=ink, lw=LW), Line2D([], [], color=ink, lw=LW, ls=DASH)]
    leg1 = ax.legend(h_ph, [lab for _, lab, _ in PHASES], loc="upper left",
                     bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.8,
                     handletextpad=0.5, labelspacing=0.3, borderaxespad=0.3)
    leg1.set_gid("legend_phase")
    ax.add_artist(leg1)
    leg2 = ax.legend(h_sp, ["Ag", "I"], loc="upper left", bbox_to_anchor=(0.50, 1.0),
                     frameon=False, handlelength=1.8, handletextpad=0.5, labelspacing=0.3,
                     borderaxespad=0.3)
    leg2.set_gid("legend_species")
    return fig


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/agi_msd/``)."""
    target = (Path(out) if out is not None else OUT) / "si_agi_msd.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
