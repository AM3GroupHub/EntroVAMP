"""Fig. S10 (fig:agi_hongliu): the neighbor-count estimator of Hong and Liu for AgI at 400 K, against the averaging window."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_agi_hongliu.pdf": "SI/SI_AgI_HongLiu.pdf"}
#: The experiment's record of the EntroVAMP S_config per atom, the right-hand column's reference line.
AGI_TABLE = FIGURES.parent / "experiments" / "entropy_agi" / "expected" / "agi_entropy.json"

#: (phase, row label, window in ps from which the S_config curve is dashed: the cutoffs switch shell there)
PHASES = [("alpha", r"$\alpha$-AgI", 0.5), ("hcp", r"$\beta$-AgI", None),
          ("cubic", r"$\gamma$-AgI", None)]
#: The windows of the g(r) and p(n) columns, in frames of 10 fs, and their colours.
SHOW = (30, 240, 1000)
COL = {30: "#4C92C3", 240: "#FF993E", 1000: "#56B356"}
LAB = {30: "300 fs", 240: "2.4 ps", 1000: "10 ps"}
EDGE, EDGE_LW = "#333333", 0.3                 # bar edge
XLIM_G = {"g_agag": (2.0, 7.0), "g_ii": (3.5, 8.0)}
XTICK_G = {"g_agag": (3, 5, 7), "g_ii": (4, 6, 8)}   # no tick at the origin (collides with '0')
C_EV = "#B02425"
FS = 8.0
W, H = 164.0, 128.0                            # mm, the SI text width


def windows(phase: str) -> dict:
    """One phase's arrays: r, the windows (frames) and S_config at each, and g(r) and
    p(n) of Ag-Ag and I-I at the three SHOW windows (rows in SHOW order)."""
    with np.load(FIGDATA / "hong_liu_windows.npz") as z:
        assert tuple(z["show_frames"]) == SHOW
        return {"r": z[f"r_{phase}"], "windows": z[f"windows_frames_{phase}"],
                "S_config": z[f"S_config_{phase}"], "dt_ps": float(z["dt_ps"]),
                **{key: z[f"{key}_{phase}"] for key in ("g_agag", "g_ii", "p_agag", "p_ii")}}


def entrovamp_s_config() -> dict[str, float]:
    """The published EntroVAMP S_config per atom of each phase, J/mol/K."""
    phases = json.loads(AGI_TABLE.read_text())["phases"]
    return {phase: float(phases[phase]["S_config_per_atom"]) for phase, _l, _d in PHASES}


def _style(ax) -> None:
    ax.tick_params(which="both", top=False, right=False, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _g_panel(ax, d, key) -> None:
    r = d["r"]
    m = (r > XLIM_G[key][0]) & (r < XLIM_G[key][1])
    ymax = max(float(d[key][j][m].max()) for j in range(len(SHOW)))
    for j in range(len(SHOW))[::-1]:               # 10 ps drawn first, 300 fs on top
        ax.plot(r, d[key][j], color=COL[SHOW[j]], lw=1.0)
    ax.set_xlim(*XLIM_G[key])
    ax.set_xticks(XTICK_G[key])
    ax.set_ylim(0, ymax * 1.08)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.set_xlabel(r"$r$ [Å]", labelpad=1.5)
    ax.set_ylabel(r"$g(r)$", labelpad=2.0)


def _pn_panel(ax, d, key, xlab) -> None:
    P = d[key]
    nz = np.where(P.max(0) > 2e-3)[0]
    n = np.arange(nz.min(), nz.max() + 1)
    bw = 0.8 / len(SHOW)
    for j, w in enumerate(SHOW):
        ax.bar(n + (j - (len(SHOW) - 1) / 2) * bw, P[j, n], width=bw, color=COL[w],
               edgecolor=EDGE, lw=EDGE_LW)
    ax.set_xlim(n[0] - 0.7, n[-1] + 0.7)
    ax.set_ylim(0, P.max() * 1.12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.set_xlabel(xlab, labelpad=1.5)
    ax.set_ylabel(r"$\hat{p}(n)$", labelpad=2.0)


def _s_panel(ax, d, s_ev, dash_from=None) -> None:
    ink = ps.INK
    t = d["windows"] * d["dt_ps"]                  # ps
    v = d["S_config"]
    if dash_from is None:
        ax.plot(t, v, color=ink, lw=0.8, zorder=1)
    else:
        a = t <= dash_from + 1e-9
        ax.plot(t[a], v[a], color=ink, lw=0.8, zorder=1)
        b = t >= dash_from - 1e-9
        ax.plot(t[b], v[b], color=ink, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for ti, w, vi in zip(t, d["windows"], v):
        ax.plot(ti, vi, "o", ms=3.2, mfc=COL.get(int(w), "white"), mec=ink, mew=0.5, zorder=2)
    ax.axhline(s_ev, color=C_EV, lw=0.8, ls=(0, (3, 2)))
    ax.set_xscale("log")
    # explicit: matplotlib 3.11's locator drops the 2-9 minor ticks on an axis this short, 3.10 drew them
    ax.xaxis.set_minor_locator(LogLocator(10.0, subs=np.arange(2, 10), numticks=12))
    ax.set_xlim(0.07, 70)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_ylim(0, 6.2)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Window [ps]", labelpad=1.5)
    ax.set_ylabel(r"$S_\mathrm{config}$ [J/mol$_\mathrm{atom}$/K]", labelpad=2.0)


def figure():
    """Three rows (alpha, beta, gamma) by five columns, at the printed size."""
    # minor ticks at matplotlib's default 2 pt and 0.6 pt, as the research script left them
    ps.use_arial(FS, extra={"xtick.minor.size": 2.0, "xtick.minor.width": 0.6})
    LM, RM, BM, TM, GAP, VGAP = 17.0, 1.5, 15.0, 5.0, 8.4, 12.5
    nc = 5
    pw = (W - LM - RM - (nc - 1) * GAP) / nc
    ph = (H - BM - TM - 2 * VGAP) / 3
    s_ev = entrovamp_s_config()
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    titles = ("Ag–Ag", "Ag–Ag", "I–I", "I–I", r"$S_\mathrm{config}$")
    for i, (phase, label, dash) in enumerate(PHASES):
        d = windows(phase)
        y0 = BM + (2 - i) * (ph + VGAP)
        axs = [fig.add_axes([(LM + j * (pw + GAP)) / W, y0 / H, pw / W, ph / H])
               for j in range(nc)]
        _g_panel(axs[0], d, "g_agag")
        _pn_panel(axs[1], d, "p_agag", r"Ag neighbors $n$")
        _g_panel(axs[2], d, "g_ii")
        _pn_panel(axs[3], d, "p_ii", r"I neighbors $n$")
        _s_panel(axs[4], d, s_ev[phase], dash)
        for j, ax in enumerate(axs):
            _style(ax)
            ax.text(0, 1 + 2.2 / ph, titles[j], transform=ax.transAxes, fontsize=FS,
                    ha="left", va="baseline")
        fig.text(2.0 / W, (y0 + ph / 2) / H, label, rotation=90, ha="left", va="center",
                 fontsize=FS)
    hs = [plt.Line2D([], [], color=COL[w], lw=3.0, solid_capstyle="butt") for w in SHOW]
    hs.append(plt.Line2D([], [], color=C_EV, lw=0.8, ls=(0, (3, 2))))
    fig.legend(hs, [LAB[w] + " window" for w in SHOW] + ["EntroVAMP"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=len(SHOW) + 1, frameon=False,
               handlelength=2.0, columnspacing=1.6, borderaxespad=0.3)
    return fig


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/agi_hongliu/``)."""
    target = (Path(out) if out is not None else OUT) / "si_agi_hongliu.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
