"""Style and pages of two Li3PS4 SI figures: the configurational entropy of the cell (``sconfig_figure``,
``fig:si_lps_sconfig``) and the MD summary (``md_figure``, ``fig:si_lps_md``), from the arrays of their
``figdata/``. Lengths are inches on the page; draw inside ``paperstyle.figure_style()``.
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
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

INK = "#1A1A1A"
FS, FS_LETTER, LW, LW_AX = 8.5, 11.0, 1.0, 0.5          # pt
#: the order the polymorphs are drawn in
PHASES = ("gamma", "beta", "alpha")
#: the paper's Li3PS4 palette
COL = {"gamma": "#FAA419", "beta": "#B02425", "alpha": "#4583B6"}
MK = {"alpha": "s", "beta": "o", "gamma": "^"}
GREEK = {"gamma": r"$\gamma$", "beta": r"$\beta$", "alpha": r"$\alpha$"}
#: the page width (in)
W = 164 / 25.4
XT = range(300, 1001, 100)


def face() -> str:
    """Nimbus Sans (the package's first choice), else Arial, else DejaVu Sans."""
    try:
        font_manager.findfont("Nimbus Sans", fallback_to_default=False)
        return "Nimbus Sans"
    except ValueError:
        return "Arial" if ps.arial_available() else "DejaVu Sans"


def style() -> str:
    """The package's rcParams on matplotlib's defaults; returns the face used."""
    f = face()
    if f == "DejaVu Sans":
        ps.say_font_fallback("Nimbus Sans or Arial", f)
    ps.use_li3ps4(f, FS, LW_AX, LW, INK)
    return f


def axes(fig, H, x, y, w, h, gid):
    """Axes from absolute inches (x, y = lower left)."""
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_gid(gid)
    return ax


def letters(fig, H, items) -> None:
    """Bold letters at the top left of each panel, level with the left edge of its y label or tick labels."""
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    for ax, letter in items:
        b = ax.get_position()
        lab = ax.yaxis.label
        x0 = (lab.get_window_extent(rr).x0 / fig.dpi) if lab.get_text() else b.x0 * W - 0.12
        tl = [t.get_window_extent(rr).x0 / fig.dpi for t in ax.get_yticklabels() if t.get_text()]
        x0 = min([x0] + tl)
        fig.text(max(x0 - 0.02, 0.01) / W, (b.y1 * H + 0.04) / H, letter, fontsize=FS_LETTER,
                 fontweight="bold", ha="left", va="bottom", gid=f"letter_{letter}")


def taxis(a, label=True) -> None:
    """300-1000 K, labels every 200 K."""
    a.set_xlim(285, 1015)
    a.set_xticks(list(XT))
    a.set_xticklabels([str(t) if t % 200 == 0 else "" for t in XT])
    if label:
        a.set_xlabel("Temperature [K]")


def sconfig_figure(d: dict):
    """One panel per polymorph: the cell's S_config (solid, symbols) and its Li (dashed) and S (dotted)
    parts, meV/K per atom of the cell; the cell and the S part skip the temperatures where the S value
    is NaN (it does not exist), the Li part does not."""
    style()
    h = 2.05
    fig = plt.figure(figsize=(W, h))
    ax = [axes(fig, h, 0.62 + k * 1.98, 0.42, 1.80, 1.45, f"axes_{p}")
          for k, p in enumerate(PHASES)]
    T = d["temperatures_K"]
    for k, (a, p) in enumerate(zip(ax, PHASES)):
        c = COL[p]
        ok = np.isfinite(d[f"cell_{p}"])
        a.plot(T[ok], d[f"cell_{p}"][ok], MK[p] + "-", color=c, ms=2.4, mew=0, lw=LW,
               label="cell", gid=f"cell_{p}")
        a.plot(T, d[f"li_part_{p}"], "--", color=c, lw=0.9, label="Li part", gid=f"li_part_{p}")
        a.plot(T[ok], d[f"s_part_{p}"][ok], ":", color=c, lw=1.1, label="S part",
               gid=f"s_part_{p}")
        a.set_xlim(285, 815)
        a.set_xticks(range(300, 801, 100))
        a.set_xticklabels([str(v) if v % 200 == 0 else "" for v in range(300, 801, 100)])
        a.set_ylim(0, 0.038)
        a.set_yticks([0, 0.01, 0.02, 0.03])
        a.set_xlabel("Temperature [K]")
        a.text(0.05, 0.95, GREEK[p], transform=a.transAxes, ha="left", va="top", color=c,
               fontsize=FS + 1, gid=f"greek_{p}")
        if k:
            a.set_yticklabels([])
        else:
            a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            a.set_ylabel(r"$S_\mathrm{config}$ [meV/atom/K]", labelpad=2)
    hs = [Line2D([], [], color=INK, lw=LW, marker="o", ms=2.4, mew=0, label="cell"),
          Line2D([], [], color=INK, lw=0.9, ls="--",
                 label=r"Li, $\frac{\mathrm{3}}{\mathrm{8}}S_\mathrm{config}^{(\mathrm{Li})}$"),
          Line2D([], [], color=INK, lw=1.1, ls=":",
                 label=r"S, $\frac{\mathrm{4}}{\mathrm{8}}S_\mathrm{config}^{(\mathrm{S})}$")]
    leg = ax[0].legend(handles=hs, loc="upper left", bbox_to_anchor=(0.0, 0.86),
                       handlelength=2.0, labelspacing=0.2, borderaxespad=0.3, fontsize=FS - 1)
    leg.set_gid("legend")
    return fig


#: the page height, the three columns' left edges, the panels' size (in)
MD_H, MD_XS, MD_AW, MD_AH = 3.45, (0.62, 2.62, 4.75), 1.22, 1.08
D_MIN = 1e-8


def _panel_a(axs, d) -> None:
    """U, V, S_vib and D_Li against T."""
    labs = ("$U$ [meV/atom]", r"$V$ [$\mathrm{\AA}^\mathrm{3}$/atom]",
            r"$S_\mathrm{vib}$ [meV/atom/K]", r"$D_\mathrm{Li}$ [cm$^\mathrm{2}$/s]")
    for p in PHASES:
        T = d[f"T_K_{p}"]
        kw = dict(color=COL[p], ms=2.2, mew=0, lw=0.8, label=GREEK[p])
        for a, q in ((axs[0], "U"), (axs[1], "V")):
            eb = a.errorbar(T, d[f"{q}_{p}"], d[f"{q}_err_{p}"], fmt=MK[p] + "-",
                            elinewidth=0.6, capsize=0, **kw)
            eb.lines[0].set_gid(f"{q}_{p}")
            eb.lines[2][0].set_gid(f"{q}_err_{p}")
        axs[2].plot(T, d[f"Svib_{p}"], MK[p] + "-", gid=f"Svib_{p}", **kw)
        axs[3].plot(d[f"T_K_D_{p}"], d[f"D_Li_{p}"], MK[p] + "-", gid=f"D_Li_{p}", **kw)
    for a, lab in zip(axs, labs):
        taxis(a)
        a.set_ylabel(lab, labelpad=2)
    axs[0].set_ylim(-6940, -6660)
    axs[0].set_yticks(range(-6900, -6690, 100))
    axs[1].set_ylim(19.4, 21.2)
    axs[1].set_yticks([19.5, 20.0, 20.5, 21.0])
    axs[1].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axs[2].set_ylim(0.22, 0.62)
    axs[2].set_yticks([0.3, 0.4, 0.5, 0.6])
    axs[2].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axs[3].set_yscale("log")
    axs[3].set_ylim(D_MIN, 2e-4)
    leg = axs[0].legend(loc="upper left", handlelength=1.4, labelspacing=0.2, borderaxespad=0.3)
    leg.set_gid("legend_a")


def _panel_gr(ag, d) -> None:
    """The gamma P-P g(r), one inferno shade per T."""
    cm = plt.get_cmap("inferno")
    ls = ("-", "--", "-", "--", "-", "--")
    temps = [int(t) for t in d["gr_T_K"]]
    for k, T in enumerate(temps):
        c = cm(0.08 + 0.72 * k / (len(temps) - 1))
        ag.plot(d["r_A"], d["g_PP"][k], ls[k], color=c, lw=0.9, label=f"{T} K",
                gid=f"g_PP_{T}K")
    ag.set_xlim(4, 8)
    ag.set_ylim(0, 4.2)
    ag.set_xticks(range(4, 9))
    ag.set_yticks(range(0, 5))
    ag.set_xlabel(r"$r$ [$\mathrm{\AA}$]")
    ag.set_ylabel(r"$g_\mathrm{PP}(r)$", labelpad=2)
    ag.text(0.03, 0.96, GREEK["gamma"], transform=ag.transAxes, ha="left", va="top",
            color=COL["gamma"], fontsize=FS + 1, gid="greek_gamma")


def _panel_reoriented(af, d) -> None:
    """f: the number of PS4 tetrahedra (of 64) reoriented during the run, against T."""
    for p in PHASES:
        af.plot(d[f"T_K_reoriented_{p}"], d[f"reoriented_{p}"], MK[p] + "-", color=COL[p],
                ms=2.2, mew=0, lw=0.8, gid=f"reoriented_{p}")
    taxis(af)
    af.set_ylim(-3, 68)
    af.set_yticks([0, 32, 64])
    af.set_ylabel("Reoriented\n" + r"PS$_\mathrm{4}$", labelpad=2)


def md_figure(d: dict):
    """a-d U, V, S_vib, D_Li against T (2 x 2), e the gamma P-P g(r) with its legend below it, f the
    reoriented PS4 against T."""
    style()
    h = MD_H
    fig = plt.figure(figsize=(W, h))
    names = ("U", "V", "Svib", "D_Li")
    aa = [axes(fig, h, x, y, MD_AW, MD_AH, f"axes_{names[2 * i + j]}")
          for i, y in enumerate((2.10, 0.42)) for j, x in enumerate(MD_XS[:2])]
    _panel_a(aa, d)
    for a in aa[:2]:
        a.set_xlabel("")
    ag = axes(fig, h, MD_XS[2], 2.10, MD_AW + 0.30, MD_AH, "axes_g_PP")
    _panel_gr(ag, d)
    ag.set_yticks([0, 2, 4])
    h_, l_ = ag.get_legend_handles_labels()
    leg = fig.legend(h_, l_, loc="upper left", bbox_to_anchor=((MD_XS[2] - 0.12) / W, 1.60 / h),
                     ncol=3, handlelength=1.3, labelspacing=0.15, columnspacing=0.6,
                     handletextpad=0.4, borderaxespad=0.0, fontsize=FS - 1)
    leg.set_gid("legend_e")
    af = axes(fig, h, MD_XS[2], 0.42, MD_AW + 0.30, 0.66, "axes_reoriented")
    _panel_reoriented(af, d)
    letters(fig, h, [(aa[0], "a"), (aa[1], "b"), (aa[2], "c"), (aa[3], "d"), (ag, "e"),
                     (af, "f")])
    return fig
