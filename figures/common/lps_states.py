"""Style and pages of two Li3PS4 SI figures on the learned Li states: the local entropy of Li against the
number of neighbours (``mscan_figure``, ``fig:si_lps_mscan``) and the share of time each learned Li state
spends at each crystallographic Li site (``sitemap_figure``, ``fig:si_lps_sitemap``), from the arrays of
their ``figdata/``. Lengths are inches on the page; draw inside ``paperstyle.figure_style()``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
# the Li3PS4 SI pages' shared style: 8.5 pt text (the package's style module sets 7, its fig3_panels,
# which si_layout imports, 8.5), the phase colours, markers and labels, the face rule (Nimbus Sans, else
# Arial, else DejaVu Sans), the shades and the axes placed in inches
from lps_timescales_potential import (COL, FS, GREEK, LW, MK, PH, W, axes,  # noqa: E402,F401
                                      grad, style)

#: the neighbour count the free energies use, marked by a dashed line
M_USED = 8

#: Li site families of the experimental structures, per phase: (column of the package's
#: state_site_map.csv without its ``on_`` prefix, legend label). gamma: 4b and 2a; beta: Li1A and Li1B,
#: the two positions of the split Li1 site, are the columns Li1_8d and Li4_8d, then Li2 (8d) and Li3 (4c);
#: alpha: 16h, 8e and 4c.
SITES = {"gamma": (("4b", "4b"), ("2a", "2a")),
         "beta": (("Li1_8d", "Li1A (8d)"), ("Li4_8d", "Li1B (8d)"), ("Li2_8d", "Li2 (8d)"),
                  ("Li3_4c", "Li3 (4c)")),
         "alpha": (("16h", "16h"), ("8e", "8e"), ("4c", "4c"))}


def site_shades(phase: str) -> list[tuple]:
    """One shade of the phase colour per site family, darkest for the first."""
    c = np.array(matplotlib.colors.to_rgb(COL[phase]))
    n = len(SITES[phase])
    f = np.linspace(-0.35, 0.62, n) if n > 2 else np.array([-0.30, 0.50])
    return [tuple(c * (1 + x) if x < 0 else c + (1 - c) * x) for x in f]


MSCAN_H = 2.05


def mscan_figure(m, temps, s_loc: dict):
    """The page: per phase S_loc of Li against m at ``temps``, light to dark; ``s_loc`` maps each phase to
    an array (len(temps), len(m)) in meV/K per Li atom."""
    style()
    m = [int(v) for v in m]
    temps = [int(t) for t in temps]
    fig = plt.figure(figsize=(W, MSCAN_H))
    ax = [axes(fig, MSCAN_H, 0.62 + k * 1.98, 0.42, 1.80, 1.45, f"axes_{p}")
          for k, p in enumerate(PH)]
    ymax = max(float(np.max(s_loc[p])) for p in PH) * 1.08
    for k, (a, p) in enumerate(zip(ax, PH)):
        for j, t in enumerate(temps):
            a.plot(m, s_loc[p][j], MK[p] + "-", color=grad(COL[p], j, len(temps)), ms=2.4, mew=0,
                   lw=LW, label=f"{t} K", gid=f"S_loc_{p}_{t}K")
        a.axvline(M_USED, color="0.55", lw=0.6, ls="--", zorder=0, gid=f"m_used_{p}")
        a.set_xlim(1, 25)
        a.set_xticks([2, 4, 6, 8, 12, 16, 24])
        a.set_ylim(0, ymax)
        a.set_xlabel("Neighbors $m$")
        if k:
            a.set_yticklabels([])
        a.text(0.05, 0.95, GREEK[p], transform=a.transAxes, ha="left", va="top", color=COL[p],
               fontsize=FS + 1, gid=f"title_{p}")
        leg = a.legend(loc="center right" if p == "alpha" else "upper right", fontsize=FS - 1,
                       handlelength=1.6, labelspacing=0.1, borderaxespad=0.2, frameon=False)
        leg.set_gid(f"legend_{p}")
    ax[0].set_ylabel(r"$S_\mathrm{loc}^{(\mathrm{Li})}$ [meV/atom$_\mathrm{Li}$/K]")
    return fig


SITEMAP_H = 3.75


def _percent(share: float) -> str:
    """The label over a bar: the state's share of Li time, in percent."""
    s = 100 * share
    return f"{s:.0f}%" if s >= 1 else f"{s:.1f}%"


def sitemap_figure(temps, on_site: dict, time_share: dict):
    """The page: rows ``temps`` (350 K above 450 K), columns gamma, beta, alpha; per learned state a bar
    stacked by site family. ``on_site`` maps (phase, T) to an array (states, sites) in the order of
    ``SITES[phase]``, ``time_share`` maps (phase, T) to each state's share of Li time."""
    style()
    temps = [int(t) for t in temps]
    fig = plt.figure(figsize=(W, SITEMAP_H))
    for r, t in enumerate(temps):
        for c, p in enumerate(PH):
            v = np.asarray(on_site[(p, t)], dtype=float)
            share = np.asarray(time_share[(p, t)], dtype=float)
            n = v.shape[0]
            a = axes(fig, SITEMAP_H, 0.62 + c * 1.98, 0.80 + (len(temps) - 1 - r) * 1.40, 1.80,
                     1.02, f"axes_{p}_{t}K")
            x = list(range(n))
            bottom = np.zeros(n)
            shades = site_shades(p)
            for i, ((key, _label), col) in enumerate(zip(SITES[p], shades)):
                bars = a.bar(x, v[:, i], 0.68, bottom=bottom, edgecolor="white", lw=0.3,
                             color=col)
                for k, rect in enumerate(bars.patches):
                    rect.set_gid(f"bar_{p}_{t}K_{key}_{k + 1}")
                bottom = bottom + v[:, i]
            for xi in x:
                a.text(xi, 1.03, _percent(share[xi]), ha="center", va="bottom",
                       fontsize=FS - 1.5, gid=f"share_{p}_{t}K_{xi + 1}")
            a.set_xticks(x)
            a.set_xticklabels([rf"$\sigma_{{\mathrm{{{i + 1}}}}}$" for i in x])
            a.set_xlim(-0.6, max(n, 3) - 0.4)
            a.set_ylim(0, 1.2)
            a.set_yticks([0, 0.5, 1])
            if c == 0:
                a.set_ylabel(f"{t} K\nShare of time", labelpad=2)
            else:
                a.set_yticklabels([])
            if r == 0:
                a.text(0.5, 1.13, GREEK[p], transform=a.transAxes, ha="center", va="bottom",
                       color=COL[p], fontsize=FS + 1, gid=f"title_{p}")
            if r == len(temps) - 1:
                # face and edge in the site's shade, as the package's legend keys are drawn
                leg = a.legend(handles=[Patch(facecolor=col, edgecolor=col, lw=0.3, label=label)
                                        for (_key, label), col in zip(SITES[p], shades)],
                               loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2,
                               fontsize=FS - 1, handlelength=1.3, columnspacing=0.8,
                               labelspacing=0.2, frameon=False)
                leg.set_gid(f"legend_{p}")
    return fig
