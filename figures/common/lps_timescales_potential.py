"""Style and pages of two Li3PS4 SI figures: the fine-tuned potential against DFT (``potential_figure``,
``fig:si_lps_potential``) and the Li timescales (``timescales_figure``, ``fig:si_lps_timescales``),
from the arrays of their ``figdata/``.
Lengths are inches on the page; draw inside ``paperstyle.figure_style()``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

INK = "#1A1A1A"
#: text and panel letters (pt)
FS, FS_LETTER = 8.5, 11.0
LW_AX, LW = 0.5, 1.0
#: the phase colours, markers and labels
COL = {"gamma": "#FAA419", "beta": "#B02425", "alpha": "#4583B6"}
MK = {"alpha": "s", "beta": "o", "gamma": "^"}
GREEK = {"gamma": r"$\gamma$", "beta": r"$\beta$", "alpha": r"$\alpha$"}
#: the order of the timescale panels, left to right
PH = ("gamma", "beta", "alpha")
#: the 164 mm page width, in inches
W = 164 / 25.4


def nimbus_available() -> bool:
    """Whether matplotlib finds Nimbus Sans among the installed fonts."""
    try:
        font_manager.findfont("Nimbus Sans", fallback_to_default=False)
        return True
    except ValueError:
        return False


def _face() -> str:
    """Nimbus Sans (the package's first choice), else Arial, else DejaVu Sans."""
    if nimbus_available():
        return "Nimbus Sans"
    return "Arial" if ps.arial_available() else "DejaVu Sans"


def style() -> str:
    """The package's rcParams at 8.5 pt text on matplotlib's defaults; returns the face used."""
    face = _face()
    if face == "DejaVu Sans":
        ps.say_font_fallback("Nimbus Sans or Arial", face)
    ps.use_li3ps4(face, FS, LW_AX, LW, INK)
    return face


def grad(c, k: int, n: int) -> tuple:
    """Shade k of n of colour c, light to dark."""
    rgb = np.array(matplotlib.colors.to_rgb(c))
    f = k / (n - 1)
    return tuple(rgb + (1 - rgb) * 0.62 * (1 - f)) if f < 0.6 else \
        tuple(rgb * (1 - 0.45 * (f - 0.6) / 0.4))


def axes(fig, height: float, x: float, y: float, w: float, h: float, gid: str):
    """Axes from absolute inches (x, y = lower left) on a page W wide."""
    ax = fig.add_axes([x / W, y / height, w / W, h / height])
    ax.set_gid(gid)
    return ax


def letters(fig, height: float, items) -> None:
    """Bold letters at the top left of each panel, level with the left edge of its y label or tick labels."""
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    for ax, letter in items:
        b = ax.get_position()
        lab = ax.yaxis.label
        x0 = (lab.get_window_extent(rr).x0 / fig.dpi) if lab.get_text() else b.x0 * W - 0.12
        tl = [t.get_window_extent(rr).x0 / fig.dpi for t in ax.get_yticklabels() if t.get_text()]
        x0 = min([x0] + tl)
        fig.text(max(x0 - 0.02, 0.01) / W, (b.y1 * height + 0.04) / height, letter,
                 fontsize=FS_LETTER, fontweight="bold", ha="left", va="bottom",
                 gid=f"letter_{letter}")


POT_H = 5.10
#: the two held-out test sets, left to right: (key, panel title, the phases of its legend)
POT_SETS = (("800K", "Held-out test set, 800 K", ("gamma", "beta", "alpha")),
            ("950_1000K", "Held-out test set, 950 and 1000 K", ("beta", "alpha")))
#: the columns' left edges, the rows' lower edges (energy on top), the panels' size (in)
POT_X, POT_Y, POT_W = (1.05, 3.85), (2.90, 0.45), 1.75


def _parity(ax, points: dict, ms: float, txt: str, gid: str) -> None:
    """One parity panel: ``points`` maps each phase, in drawing order, to (DFT, potential)."""
    for p, (x, y) in points.items():
        ax.plot(x, y, MK[p], color=COL[p], ms=ms, mew=0, alpha=0.55, rasterized=True,
                gid=f"{gid}_{p}")
    xs = np.concatenate([x for x, _ in points.values()])
    ys = np.concatenate([y for _, y in points.values()])
    lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
    pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, lw=0.5, zorder=0,
            gid=f"{gid}_diagonal")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, ha="left", va="top", gid=f"{gid}_mae")


def potential_figure(sets: dict):
    """The page: per held-out test set (columns, ``POT_SETS``), energy per atom (top: a, b) and force
    components (bottom: c, d), potential against DFT. ``sets[key]`` holds ``energy`` and ``force``, each
    mapping the set's phases, in drawing order (alpha, beta, gamma), to (DFT, potential), and the MAEs
    ``mae_energy`` (meV/atom) and ``mae_force`` (meV/A) it prints."""
    style()
    fig = plt.figure(figsize=(W, POT_H))
    top, bottom = [], []
    for j, (key, title, legend) in enumerate(POT_SETS):
        s = sets[key]
        ae = axes(fig, POT_H, POT_X[j], POT_Y[0], POT_W, POT_W, f"axes_energy_{key}")
        af = axes(fig, POT_H, POT_X[j], POT_Y[1], POT_W, POT_W, f"axes_force_{key}")
        _parity(ae, s["energy"], 2.0, f"MAE {s['mae_energy']:.2f} meV/atom", f"energy_{key}")
        ae.set_title(title, fontsize=FS, gid=f"title_{key}")
        ae.set_xlabel("DFT energy [eV/atom]")
        ae.set_ylabel("Potential energy [eV/atom]")
        ae.xaxis.set_major_locator(MultipleLocator(0.05))
        ae.yaxis.set_major_locator(MultipleLocator(0.05))
        hs = [Line2D([], [], ls="", marker=MK[p], color=COL[p], ms=3.2, mew=0, label=GREEK[p])
              for p in legend]
        leg = ae.legend(handles=hs, loc="lower right", handletextpad=0.1, borderaxespad=0.2,
                        labelspacing=0.15, fontsize=FS - 1)
        leg.set_gid(f"legend_{key}")
        _parity(af, s["force"], 0.7, f"MAE {s['mae_force']:.1f} meV/" + r"$\mathrm{\AA}$",
                f"force_{key}")
        af.set_xlabel(r"DFT force [eV/$\mathrm{\AA}$]")
        af.set_ylabel(r"Potential force [eV/$\mathrm{\AA}$]")
        top.append(ae)
        bottom.append(af)
    letters(fig, POT_H, [(top[0], "a"), (top[1], "b"), (bottom[0], "c"), (bottom[1], "d")])
    return fig


TS_H = 1.95


def _taxis(ax) -> None:
    """300-800 K, labels every 200 K."""
    ax.set_xlim(285, 815)
    ax.set_xticks(range(300, 801, 100))
    ax.set_xticklabels(["", "400", "", "600", "", "800"])
    ax.set_xlabel("Temperature [K]")


def _panel_share(ax, share: dict) -> None:
    """a: ``share`` maps each phase to (T in K, percent)."""
    for p in PH:
        t, s = share[p]
        ax.plot(t, s, MK[p] + "-", color=COL[p], ms=2.4, mew=0, lw=LW, label=GREEK[p],
                gid=f"share_{p}")
    _taxis(ax)
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Time in visits < 1 ps [%]", labelpad=2)
    leg = ax.legend(loc="upper left", handlelength=1.6, labelspacing=0.2, borderaxespad=0.3)
    leg.set_gid("legend")


def _panel_vdos(axs, energy, temps, g: dict) -> None:
    """b: per phase the spectra at ``temps``, light to dark; ``g`` maps (phase, T) to g_Li per meV on
    ``energy``."""
    n = len(temps)
    for j, (ax, p) in enumerate(zip(axs, PH)):
        for k, t in enumerate(temps):
            ax.plot(energy, g[(p, t)], color=grad(COL[p], k, n), lw=0.8, gid=f"g_Li_{p}_{t}K")
        ax.set_xlim(0, 90)
        ax.set_xticks([0, 30, 60, 90])
        ax.set_xticklabels(["0" if j == 0 else "", "30", "60", "90" if j == 2 else ""])
        ax.set_ylim(0, 0.2)
        ax.set_yticks([0, 0.1, 0.2])
        ax.text(0.96, 0.95, GREEK[p], transform=ax.transAxes, ha="right", va="top",
                color=COL[p], fontsize=FS + 1, gid=f"title_{p}")
        x0, x1, yb = 0.07, 0.36, 0.88
        for k in range(n):
            ax.plot([x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n], [yb, yb],
                    color=grad(COL[p], k, n), lw=2.2, solid_capstyle="butt",
                    transform=ax.transAxes, clip_on=False, gid=f"key_{p}_{k}")
        ax.text(x0, yb - 0.04, "300", transform=ax.transAxes, ha="center", va="top",
                fontsize=FS - 1)
        ax.text(x1, yb - 0.04, "800 K", transform=ax.transAxes, ha="center", va="top",
                fontsize=FS - 1)
        if j:
            ax.set_yticklabels([])
    axs[0].set_ylabel(r"$g_\mathrm{Li}(E)$ [1/meV]", labelpad=2)
    axs[1].set_xlabel("Energy [meV]")


def timescales_figure(share: dict, energy, temps, g: dict):
    """The page: a, the share of time in visits under 1 ps against temperature; b, g_Li(E) of gamma, beta
    and alpha at ``temps``."""
    style()
    temps = [int(t) for t in temps]
    fig = plt.figure(figsize=(W, TS_H))
    a = axes(fig, TS_H, 0.50, 0.40, 1.55, 1.28, "axes_share")
    _panel_share(a, share)
    b = [axes(fig, TS_H, 2.62 + j * 1.29, 0.40, 1.20, 1.28, f"axes_vdos_{p}")
         for j, p in enumerate(PH)]
    _panel_vdos(b, energy, temps, g)
    letters(fig, TS_H, [(a, "a"), (b[0], "b")])
    return fig
