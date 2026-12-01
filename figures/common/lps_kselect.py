"""Style and pages of the Li3PS4 K-selection SI figures: the number of states (``nstates_figure``,
``fig:si_lps_nstates``) and the lag-scan page of one phase (``lagscan_figure``,
``fig:si_lps_lagscan_<phase>``), from the arrays of their ``figdata/``.
Lengths are mm on the page; draw inside ``paperstyle.figure_style()``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

INK = ps.INK
FS, FS_S, FS_LET = 8.0, 8.0, 9.0                  # text, ticks, panel letters (pt)
PHASES = ("alpha", "beta", "gamma")
#: the phase colours of the paper's Li3PS4 figure
PCOL = {"alpha": "#4583B6", "beta": "#B02425", "gamma": "#FAA419"}
PLABEL = {"alpha": r"$\alpha$-Li$_\mathrm{3}$PS$_\mathrm{4}$",
          "beta": r"$\beta$-Li$_\mathrm{3}$PS$_\mathrm{4}$",
          "gamma": r"$\gamma$-Li$_\mathrm{3}$PS$_\mathrm{4}$"}
#: one colour per eigenvalue index (Okabe-Ito, lambda_1 grey); a K + 1 model's extra one is ink, dashed
LAM_COL = {1: "#999999", 2: "#0072B2", 3: "#D55E00", 4: "#009E73", 5: "#E69F00", 6: "#CC79A7"}
MM = 25.4


def style() -> str:
    """The package's rcParams; returns the face used."""
    return ps.use_arial(FS, FS_S, extra={"ytick.minor.width": 0.4, "ytick.minor.size": 1.2})


NS_W, NS_H = 164.0, 77.0
NS_LM, NS_RM, NS_BM, NS_TM, NS_GAP, NS_VGAP = 11.0, 2.0, 8.5, 5.5, 6.0, 7.0      # mm


def nstates_figure(temps, k: dict):
    """The summary page: rows Li (a-c) and S (d-f), columns alpha, beta, gamma; ``k`` maps (element, phase)
    to the K at each of ``temps``."""
    style()
    temps = [int(t) for t in temps]
    pw = (NS_W - NS_LM - NS_RM - 2 * NS_GAP) / 3
    ph = (NS_H - NS_BM - NS_TM - NS_VGAP) / 2
    fig = plt.figure(figsize=(NS_W / MM, NS_H / MM))
    for i, el in enumerate(("Li", "S")):
        for j, phase in enumerate(PHASES):
            ax = fig.add_axes([(NS_LM + j * (pw + NS_GAP)) / NS_W,
                               (NS_BM + (1 - i) * (ph + NS_VGAP)) / NS_H, pw / NS_W, ph / NS_H])
            ax.set_gid(f"axes_{el}_{phase}")
            ks = [int(v) for v in k[(el, phase)]]
            ax.step(temps, ks, where="mid", color=PCOL[phase], lw=1.0, zorder=2,
                    gid=f"step_{el}_{phase}")
            ax.plot(temps, ks, marker="o", ms=3.2, mfc=PCOL[phase], mec=INK, mew=0.4,
                    ls="none", zorder=3, gid=f"K_{el}_{phase}")
            ax.set_xlim(285, max(temps) + 12)
            ax.set_ylim(1.5, 4.5)
            ax.set_yticks([2, 3, 4])
            ax.set_xticks([t for t in (300, 400, 500, 600, 700, 800) if t <= max(temps)])
            ax.set_xticks(temps, minor=True)
            ax.tick_params(which="both", top=False, right=False, pad=1.5)
            ax.tick_params(axis="y", which="minor", left=False)
            if i == 1:
                ax.set_xlabel("Temperature [K]", labelpad=1.5)
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(rf"Number of {el} states $K$", labelpad=2.0)
            else:
                ax.set_yticklabels([])
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            # panel letter at the panel's own left edge, phase name on the same baseline
            ty = 1 + 2.2 / ph
            ax.text(0, ty, "abcdef"[3 * i + j], transform=ax.transAxes, fontsize=FS_LET,
                    fontweight="bold", ha="left", va="baseline", gid=f"letter_{el}_{phase}")
            ax.text(3.4 / pw, ty, f"{PLABEL[phase]}, {el}", transform=ax.transAxes,
                    fontsize=FS, ha="left", va="baseline", gid=f"title_{el}_{phase}")
    return fig


LS_W = 164.0
LS_LM, LS_RM, LS_BM, LS_TOP = 13.5, 3.5, 10.0, 8.5        # mm; TOP = legend band
LS_NCOL = 3
LS_PGAP, LS_IGAP = 5.0, 1.6                              # between pairs / inside a pair
LS_TITLE = 5.0                                           # mm above each row
LS_ROW_H = (170.0 - 10.0 - 8.5) / 7                      # the 7-row, 170 mm page
XMIN, XMAX = 0.18, 1000.0
YMIN, YMAX = -0.85, 1.05
EXTRA_DASH = (0, (3, 1.6))


def _lagscan_panel(ax, lags, eig, extra: bool, gid: str) -> None:
    """All eigenvalues of one model; the last one in ink, dashed, when ``extra`` (the K + 1 model)."""
    K = eig.shape[1]
    ax.axhline(0, color=INK, lw=0.4, ls=(0, (1, 1.5)), zorder=1, gid=f"{gid}_zero")
    n_solid = K - 1 if extra else K
    for k in range(1, n_solid + 1):
        ax.plot(lags, eig[:, k - 1], color=LAM_COL[k], lw=0.8, zorder=3 if k == 1 else 4,
                gid=f"{gid}_lam{k}")
    if extra:
        ax.plot(lags, eig[:, K - 1], color=INK, lw=0.8, ls=EXTRA_DASH, zorder=6,
                gid=f"{gid}_lam{K}_extra")
    ax.set_xscale("log")
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_xticks([1, 10, 100, 1000])
    # plain labels; 1000 unlabelled, it ran into the next panel's "1"
    ax.set_xticklabels(["1", "10", "100", ""])
    # explicit: matplotlib 3.11's default log locator draws no minor ticks here, 3.10 did
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.set_yticklabels(["−0.5", "0", "0.5", "1"])
    ax.tick_params(which="both", top=False, right=False, pad=1.2, labelsize=FS_S)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.97, 0.06, rf"$K = \mathrm{{{K}}}$", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=FS_S, gid=f"{gid}_K")


def lagscan_height(n_temps: int) -> float:
    """The page height in mm for ``n_temps`` temperatures, three pairs per row."""
    return LS_BM + LS_TOP + -(-n_temps // LS_NCOL) * LS_ROW_H


def lagscan_figure(temps, K, models: dict):
    """One phase's page: per temperature the K-state model and the K + 1 model side by side; ``models`` maps
    (T, k) to (lags in ps, eigenvalues of shape (n_lags, k))."""
    style()
    temps = [int(t) for t in temps]
    nrow = -(-len(temps) // LS_NCOL)
    H = lagscan_height(len(temps))
    pair_w = (LS_W - LS_LM - LS_RM - (LS_NCOL - 1) * LS_PGAP) / LS_NCOL
    pw = (pair_w - LS_IGAP) / 2
    ph = LS_ROW_H - LS_TITLE
    fig = plt.figure(figsize=(LS_W / MM, H / MM))
    for n, T in enumerate(temps):
        r, c = divmod(n, LS_NCOL)
        k_sel = int(K[n])
        y0 = H - LS_TOP - (r + 1) * LS_ROW_H
        x0 = LS_LM + c * (pair_w + LS_PGAP)
        for j, (kj, extra) in enumerate(((k_sel, False), (k_sel + 1, True))):
            if (T, kj) not in models:          # as the package: no K + 1 model, no panel
                continue
            ax = fig.add_axes([(x0 + j * (pw + LS_IGAP)) / LS_W, y0 / H, pw / LS_W, ph / H])
            ax.set_gid(f"axes_{T}K_K{kj}")
            _lagscan_panel(ax, *models[(T, kj)], extra, gid=f"{T}K_K{kj}")
            if not (c == 0 and j == 0):
                ax.set_yticklabels([])
            if n + LS_NCOL < len(temps):                   # not the bottom of its column
                ax.set_xticklabels([])
            if c == 0 and j == 0:
                ax.set_ylabel(r"$\lambda_k$", labelpad=1.0)
        # temperature over the pair, left-aligned with its first panel
        fig.text(x0 / LS_W, (y0 + ph + 1.2) / H, f"{T} K", fontsize=FS, ha="left",
                 va="bottom", gid=f"title_{T}K")
    # lag-time label under the bottom row of each column
    for c in range(LS_NCOL):
        last_r = max(r for r in range(nrow) if r * LS_NCOL + c < len(temps))
        y0 = H - LS_TOP - (last_r + 1) * LS_ROW_H
        xc = LS_LM + c * (pair_w + LS_PGAP) + pair_w / 2
        fig.text(xc / LS_W, (y0 - 4.0) / H, r"Lag time $\tau$ [ps]", fontsize=FS,
                 ha="center", va="top", gid=f"xlabel_{c}")
    handles = [Line2D([], [], color=LAM_COL[k], lw=1.0, label=rf"$\lambda_{{\mathrm{{{k}}}}}$")
               for k in range(1, 5)]
    handles.append(Line2D([], [], color=INK, lw=1.0, ls=EXTRA_DASH,
                          label=r"extra eigenvalue $\lambda_{K+\mathrm{1}}$ of the "
                                r"$K + \mathrm{1}$ model"))
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(LS_LM / LS_W, 1 - 1.0 / H),
                     ncol=5, frameon=False, handlelength=1.8, handletextpad=0.4,
                     columnspacing=1.4, borderaxespad=0)
    leg.set_gid("legend")
    return fig
