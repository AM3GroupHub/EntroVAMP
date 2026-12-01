"""Style and pages of the Li3PS4 free-energy figures: Fig. 3 (``fig3_figure``), the direct-sum SI figure
(``directsum_figure``) and the T0-scan SI figure (``t0scan_figure``), from the arrays of their ``figdata/``.
Nothing here computes a drawn number, only where it goes. Lengths are inches on the page; draw inside
``paperstyle.figure_style()``.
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
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

INK = "#1A1A1A"
PH = ("gamma", "beta", "alpha")
#: the phase colours and markers of the paper's Li3PS4 figures
COL = {"gamma": "#FAA419", "beta": "#B02425", "alpha": "#4583B6"}
MK = {"alpha": "s", "beta": "o", "gamma": "^"}
GREEK = {"gamma": r"$\gamma$", "beta": r"$\beta$", "alpha": r"$\alpha$"}
FS, FS_LETTER = 8.5, 11.0          # text and panel letters (pt)
LW_AX, LW = 0.5, 1.0
EXP_ALPHA = 0.14                   # the experimental ranges' pale bands


def face() -> str:
    """Nimbus Sans (the package's first choice), else Arial, else DejaVu Sans."""
    try:
        font_manager.findfont("Nimbus Sans", fallback_to_default=False)
        return "Nimbus Sans"
    except ValueError:
        return "Arial" if ps.arial_available() else "DejaVu Sans"


def style() -> str:
    """The package's rcParams at the 8.5 pt text both pages set; returns the face."""
    f = face()
    if f == "DejaVu Sans":
        ps.say_font_fallback("Nimbus Sans or Arial", f)
    # savefig.pad_inches moves nothing: paperstyle.save passes its own pad_inches
    ps.use_li3ps4(f, FS, LW_AX, LW, INK, savefig_pad_inches=0.0)
    return f


W3, H3 = 7.2, 4.54 - 0.15          # in; H is 4.54 + DH
DH = -0.15
MS_SCALE, MS_SCALE_INSET, MS_KEY = 1.6, 1.25, 4.6
LS = {2: "-", 3: "--", 4: ":"}
T_C = 450
TGRAD = (300, 400, 500, 600, 700, 800)


def _ax(fig, x, y, w, h, W=W3, H=H3):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def grad(c, k, n):
    """Light (k = 0) to dark (k = n - 1) in the colour ``c``."""
    rgb = np.array(matplotlib.colors.to_rgb(c))
    f = k / (n - 1)
    return tuple(rgb + (1 - rgb) * 0.62 * (1 - f)) if f < 0.6 else tuple(rgb * (1 - 0.45 * (f - 0.6) / 0.4))


def _log_time_axis(a, last: bool) -> None:
    a.set_xscale("log")
    a.set_xlim(0.01, 1e4)
    a.set_xticks([0.01, 1, 100, 1e4])
    a.xaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10) * 0.1, numticks=20))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xticklabels(["0.01", "1", "100", r"$\mathrm{10}^\mathrm{4}$"] if last else [])


def _panel_sconfig(ax, d) -> None:
    """b: S_config of Li per Li atom, 300-800 K."""
    for p in PH:
        ax.plot(d[f"b_T_{p}"], d[f"b_sconfig_Li_{p}"], MK[p] + "-", color=COL[p], ms=2.6 * MS_SCALE,
                mew=0, zorder=3 if p == "alpha" else 2, gid=f"b_{p}")
    ax.set_xlim(285, 815)
    ax.set_ylim(0, 0.095)
    ax.set_xticks(range(300, 801, 100))
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel("Temperature [K]")
    ax.set_ylabel(r"$S_\mathrm{config}^{(\mathrm{Li})}$ [meV/atom$_\mathrm{Li}$/K]", labelpad=2)
    ax.yaxis.set_label_coords(-0.13, 0.30)


def _panel_free_energy(ax, axi, d) -> None:
    """e and its inset."""
    eg = d["e_own2s_gamma"]
    tg = d["e_T_gamma"]
    ax.fill_between(tg, -eg, eg, color=COL["gamma"], alpha=0.22, lw=0, zorder=1, gid="e_band_gamma")
    ax.plot([tg[0], tg[-1]], [0, 0], color=COL["gamma"], lw=LW, zorder=2, gid="e_gamma")
    for p in ("beta", "alpha"):
        T, dd, eo = d[f"e_T_{p}"], d[f"e_dF_{p}"], d[f"e_own2s_{p}"]
        ax.fill_between(T, dd - eo, dd + eo, color=COL[p], alpha=0.15, lw=0, zorder=2, gid=f"e_band_{p}")
        ax.plot(T, dd, MK[p] + "-", color=COL[p], ms=2.6 * MS_SCALE, mew=0, zorder=3, gid=f"e_{p}")
    x, c2 = float(d["cross_gamma_beta_K"]), float(d["cross_gamma_beta_2sigma_K"])
    ax.annotate(f"{x:.0f} $\\pm$ {c2:.0f} K", (x, 0), xytext=(x - 190, -1.7), color=COL["beta"],
                arrowprops=dict(arrowstyle="-", color=COL["beta"], lw=0.5, shrinkA=0, shrinkB=1.5),
                gid="e_cross")
    ax.set_xlim(285, 815)
    ax.set_ylim(-5.6, 11.2)
    ax.set_xticks(range(300, 801, 100))
    ax.set_yticks(range(-4, 11, 2))
    ax.set_xlabel("Temperature [K]")
    ax.set_ylabel(r"$F - F_\gamma$ [meV/atom]")
    # the reference temperature of the integral, a triangle on the temperature axis
    t0 = float(d["T0_K"])
    ax.plot([t0], [-5.6], marker="^", color=INK, ms=3.2 * MS_SCALE, mew=0, clip_on=False, zorder=5,
            gid="e_T0")
    ax.text(t0, -5.0, r"$T_\mathrm{0}$", ha="center", va="bottom", color=INK, fontsize=FS, gid="e_T0_label")
    # the experimental ranges, each band up to its label, the label in its colour on top
    y0, y1 = ax.get_ylim()
    for (lo_, hi_), ph, ytop, lab in (((523, 573), "beta", 9.7, r"exp. $\gamma\rightarrow\beta$"),
                                      ((723, 773), "alpha", 1.3, r"exp. $\beta\rightarrow\alpha$")):
        ax.axvspan(lo_, hi_, ymax=(ytop - y0) / (y1 - y0), color=COL[ph], alpha=EXP_ALPHA, lw=0,
                   zorder=0, gid=f"e_exp_{ph}")
        ax.text((lo_ + hi_) / 2, ytop + 0.2, lab, color=COL[ph], ha="center", va="bottom",
                fontsize=FS - 0.5, gid=f"e_exp_label_{ph}")
    # inset: F_alpha - F_beta, 600-1000 K, with the 2 sigma band of the difference
    T, dd, e = d["inset_T"], d["inset_dF"], d["inset_diff2s"]
    axi.axvspan(723, 773, color=COL["alpha"], alpha=EXP_ALPHA, lw=0, zorder=0, gid="inset_exp")
    axi.plot([T[0], T[-1]], [0, 0], color=COL["beta"], lw=LW * 0.8, zorder=1, gid="inset_beta")
    axi.fill_between(T, dd - e, dd + e, color=COL["alpha"], alpha=0.25, lw=0, zorder=2, gid="inset_band")
    axi.plot(T, dd, MK["alpha"] + "-", color=COL["alpha"], ms=2.4 * MS_SCALE_INSET, mew=0, zorder=3,
             gid="inset_alpha")
    x0 = float(d["beta_alpha_zero_K"])
    axi.plot([x0], [0], "v", color=INK, ms=3 * MS_SCALE_INSET, mew=0, zorder=4, gid="inset_zero")
    axi.annotate(f"{x0:.0f} K", (x0, 0), xytext=(x0 - 60, -1.05), fontsize=FS - 0.5, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=0, shrinkB=1.5),
                 gid="inset_zero_label")
    axi.set_xlim(590, 1010)
    axi.set_xticks([600, 800, 1000])
    axi.tick_params(labelsize=FS - 0.5, length=1.8)
    axi.set_ylim(-1.4, 2)
    axi.set_yticks([-1, 0, 1, 2])
    axi.set_ylabel(r"$F_\alpha - F_\beta$", fontsize=FS - 0.5, labelpad=1)
    axi.set_facecolor("white")
    axi.set_zorder(3)


def _structures_row(fig, xs, y, cw, renders, size_in) -> None:
    """a: the three renders side by side, each framed, the phase label and key above."""
    iw, ih = (float(v) for v in size_in)
    for p, x in zip(PH, xs):
        a = _ax(fig, x + (cw - iw) / 2, y, iw, ih)
        a.set_gid(f"a_{p}")
        a.imshow(renders[p], interpolation="none")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color("0.55")
            sp.set_linewidth(0.5)
        xm, ym = x + cw / 2, y + ih + 0.04
        fig.add_artist(Line2D([(xm - 0.05) / W3, (xm + 0.08) / W3, (xm + 0.21) / W3], [(ym + 0.06) / H3] * 3,
                              color=COL[p], lw=LW, marker=MK[p], markevery=[1], ms=MS_KEY, mew=0,
                              transform=fig.transFigure, gid=f"a_key_{p}"))
        fig.text((xm - 0.10) / W3, ym / H3, GREEK[p], color=COL[p], ha="right", va="bottom",
                 fontsize=FS + 1, gid=f"a_label_{p}")


def _eigen_row(axs, d) -> None:
    """c: the Li eigenvalues lambda_2..lambda_K against lag at 450 K and, thin dash-dot,
    the extra eigenvalue of the K + 1 model."""
    for i, (a, p) in enumerate(zip(axs, PH)):
        a.axhline(1, color="0.9", lw=0.5, zorder=0)
        a.axhline(0, color="0.6", lw=0.5, ls=(0, (1, 2)))
        t, ev = d[f"c_lags_ps_{p}"], d[f"c_eig_{p}"]
        K = ev.shape[1] + 1
        for k in range(2, K + 1):
            a.plot(t, ev[:, k - 2], LS.get(k, "-."), color=COL[p], lw=LW, gid=f"c_{p}_lam{k}")
        t2, e2 = d[f"c_lags_ps_kp1_{p}"], d[f"c_eig_kp1_extra_{p}"]
        K2 = K + e2.shape[1]
        for k in range(K + 1, K2 + 1):
            a.plot(t2, e2[:, k - K - 1], "-." if k == K2 else LS.get(k, "--"), color=COL[p],
                   lw=0.6 * LW, zorder=1, gid=f"c_{p}_lam{k}_kp1")
        a.set_ylim(-0.55, 1.15)
        a.set_yticks([0, 0.5, 1])
        _log_time_axis(a, False)
        if i:
            a.set_yticklabels([])
    axs[0].text(0.96, 0.07, f"{T_C} K", transform=axs[0].transAxes, ha="right", va="bottom",
                fontsize=FS - 0.5, gid="c_T")
    hs = [Line2D([], [], color=INK, lw=LW, ls=LS[k], label=rf"$\lambda_\mathrm{{{k}}}$") for k in (2, 3, 4)]
    hs.append(Line2D([], [], color=INK, lw=0.6 * LW, ls="-.", label=r"$\lambda_{K+\mathrm{1}}$"))
    axs[0].legend(handles=hs, loc="center right", bbox_to_anchor=(1.0, 0.64), ncol=1, handlelength=1.8,
                  labelspacing=0.15, borderaxespad=0.2, fontsize=FS - 0.5).set_gid("c_legend")


def _timescales(axs, d) -> None:
    """d: state-lifetime distributions of Li (fills, light 300 K to dark 800 K) against
    the Li vibrational periods (grey to black)."""
    x = d["d_t_ps"]
    n = len(TGRAD)
    for i, (a, p) in enumerate(zip(axs, PH)):
        for k, T in enumerate(TGRAD):
            ys = d[f"d_life_{p}_{T}K"]
            a.fill_between(x, ys, color=grad(COL[p], k, n), alpha=0.18, lw=0, gid=f"d_life_fill_{p}_{T}K")
            a.plot(x, ys, color=grad(COL[p], k, n), lw=0.8, gid=f"d_life_{p}_{T}K")
        for k, T in enumerate(TGRAD):
            a.plot(x, d[f"d_vib_{p}_{T}K"], color=str(round(0.72 * (1 - k / (n - 1)), 3)), lw=0.7,
                   gid=f"d_vib_{p}_{T}K")
        a.set_ylim(0, 1.5)
        a.set_yticks([])
        _log_time_axis(a, i == len(axs) - 1)
        x0, x1, yb = 0.40, 0.66, 0.735
        for k in range(n):
            a.plot([x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n], [yb, yb],
                   color=grad(COL[p], n - 1 - k, n), lw=2.2, solid_capstyle="butt",
                   transform=a.transAxes, clip_on=False, gid=f"d_key_{p}_{k}")
        a.text(x0 - 0.015, yb, "800", transform=a.transAxes, ha="right", va="center", fontsize=FS - 1)
        a.text(x1 + 0.015, yb, "300 K", transform=a.transAxes, ha="left", va="center", fontsize=FS - 1)
    axs[0].text(0.02, 0.98, "vibra-\ntional", transform=axs[0].transAxes, ha="left", va="top",
                fontsize=FS - 0.5, linespacing=1.0)
    axs[0].text(0.98, 0.98, "state\nlifetime", transform=axs[0].transAxes, ha="right", va="top",
                fontsize=FS - 0.5, linespacing=1.0)


def fig3_figure(d: dict, renders: dict):
    """The five-panel page: ``d`` the arrays of ``fig3_lps.npz``, ``renders`` the three RGBA renders by phase."""
    style()
    fig = plt.figure(figsize=(W3, H3))
    BOT, XR, WR = 0.45, 4.68, 2.27
    a1 = _ax(fig, XR, 3.45 + DH, WR, 0.96)
    a1.set_gid("b")
    _panel_sconfig(a1, d)
    HE = 2.43 + DH
    a2 = _ax(fig, XR, 0.50, WR, HE)
    a2.set_gid("e")
    a2i = _ax(fig, XR + 1.57, 1.95 + 0.72 * DH, 0.70, 0.86)
    a2i.set_gid("e_inset")
    _panel_free_energy(a2, a2i, d)
    X0, CW, CG = 0.50, 1.11, 0.11
    xs = [X0 + j * (CW + CG) for j in range(3)]
    _structures_row(fig, xs, 3.49 + DH, CW, renders, d["structure_size_in"])
    HD, YD, YC, HR = 1.35, BOT, 2.15, 1.02
    c = [_ax(fig, x, YC, CW, HR) for x in xs]
    for a, p in zip(c, PH):
        a.set_gid(f"c_{p}")
    _eigen_row(c, d)
    dd = [_ax(fig, x, YD, CW, HD) for x in xs]
    for a, p in zip(dd, PH):
        a.set_gid(f"d_{p}")
    _timescales(dd, d)
    for j, (ac, ad) in enumerate(zip(c, dd)):
        for a in (ac, ad):
            a.set_xticks([0.01, 1, 100, 1e4])
            a.set_xticklabels(["0.01", "1", "100", r"$\mathrm{10}^\mathrm{4}$" if j == 2 else ""])
    c[0].set_ylabel(r"Li eigenvalue $\lambda_k$", labelpad=1)
    c[0].yaxis.set_label_coords(-0.27, 0.5)
    dd[0].set_ylabel("Li distribution")
    dd[1].set_xlabel("Time [ps]")
    c[1].set_xlabel("Lag time [ps]", labelpad=0.5)
    # the letters, left of the leftmost y label of their column
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    xr = (a2.yaxis.label.get_window_extent(rr).x0 / fig.dpi) - 0.02
    xl = min(c[0].yaxis.label.get_window_extent(rr).x0,
             dd[0].yaxis.label.get_window_extent(rr).x0) / fig.dpi - 0.02
    for x, y, letter in ((xl, 4.33 + DH, "a"), (xr, 4.33 + DH, "b"), (xl, YC + HR - 0.05, "c"),
                         (xl, YD + HD - 0.05, "d"), (xr, 0.50 + HE - 0.05, "e")):
        fig.text(max(x, 0.02) / W3, y / H3, letter, fontsize=FS_LETTER, fontweight="bold", ha="left",
                 va="bottom", gid=f"letter_{letter}")
    return fig


WD, HD_ = 164 / 25.4, 3.40         # in
YD_SUM, YT_SUM, YTL_SUM = (-0.005, 0.020), [0, 0.01, 0.02], ["0.00", "0.01", "0.02"]


def _taxis(a, label: bool) -> None:
    a.set_xlim(285, 815)
    a.set_xticks(range(300, 801, 100))
    a.set_xticklabels(["300", "", "500", "", "700", ""] if label else [])


def _directsum_a(top, bot, d) -> None:
    for j, (at, ab, p) in enumerate(zip(top, bot, PH)):
        c = COL[p]
        T = d[f"a_T_{p}"]
        sti, s2 = d[f"a_dS_TI_{p}"], d[f"a_dS_TI_2s_{p}"]
        ssum, ss2 = d[f"a_dS_sum_{p}"], d[f"a_dS_sum_2s_{p}"]
        ex, ee = d[f"a_sum_minus_TI_{p}"], d[f"a_sum_minus_TI_2s_{p}"]
        on = float(d[f"a_onset_K_{p}"])
        at.fill_between(T, sti - s2, sti + s2, color=c, alpha=0.2, lw=0, gid=f"a_TI_band_{p}")
        at.plot(T, sti, MK[p] + "-", color=c, ms=2.4, mew=0, lw=LW, gid=f"a_TI_{p}")
        at.fill_between(T, ssum - ss2, ssum + ss2, color=c, alpha=0.2, lw=0, gid=f"a_sum_band_{p}")
        at.plot(T, ssum, MK[p] + "--", color=c, ms=2.4, mfc="white", mew=0.6, lw=0.8, gid=f"a_sum_{p}")
        ab.axhline(0, color=INK, lw=0.4)
        ab.fill_between(T, ex - ee, ex + ee, color=c, alpha=0.25, lw=0, gid=f"a_diff_band_{p}")
        ab.plot(T, ex, MK[p] + "-", color=c, ms=2.0, mew=0, lw=0.8, gid=f"a_diff_{p}")
        for a in (at, ab):
            a.axvline(on, color=INK, ls=":", lw=0.7, gid=f"a_onset_{p}")
        last = j == len(PH) - 1
        _taxis(at, last)
        _taxis(ab, last)
        at.set_ylim(-0.06, 0.29)
        at.set_yticks([0, 0.1, 0.2])
        at.set_yticklabels(["0.0", "0.1", "0.2"])
        ab.set_ylim(*YD_SUM)
        ab.set_yticks(YT_SUM)
        ab.set_yticklabels(YTL_SUM)
        at.text(0.05, 0.95, GREEK[p], transform=at.transAxes, ha="left", va="top", color=c, fontsize=FS + 1)
        at.text(on + 8, -0.045, f"{on:.0f} K", ha="left", va="bottom", fontsize=FS - 1, gid=f"a_onset_label_{p}")
        if last:
            at.set_xlabel("Temperature [K]")
            ab.set_xlabel("Temperature [K]")
    top[1].set_ylabel(rf"$\Delta S$ from {float(d['T0_K']):.0f} K [meV/atom/K]", labelpad=2)
    bot[1].set_ylabel("Sum $-$ integral [meV/atom/K]", labelpad=2)
    hs = [Line2D([], [], color=INK, marker="o", ms=2.4, mew=0, lw=LW, label="energy integral"),
          Line2D([], [], color=INK, marker="o", ms=2.4, mfc="white", mew=0.6, ls="--", lw=0.8,
                 label=r"$S_\mathrm{vib}^\mathrm{cl} + S_\mathrm{config}$")]
    bot[1].legend(handles=hs, loc="upper left", bbox_to_anchor=(0.12, 1.0), fontsize=FS - 1,
                  handlelength=2.0, labelspacing=0.2, borderaxespad=0.3).set_gid("a_legend")


def _directsum_b(a, d) -> None:
    a.fill_between(d["b_T_gamma"], -d["b_own2s_gamma"], d["b_own2s_gamma"], color=COL["gamma"],
                   alpha=0.22, lw=0, zorder=1, gid="b_band_gamma")
    a.fill_between(d["b_Tsum_gamma"], -d["b_own2s_sum_gamma"], d["b_own2s_sum_gamma"],
                   color=COL["gamma"], alpha=0.22, lw=0, zorder=1, gid="b_band_sum_gamma")
    a.plot([300, 800], [0, 0], color=COL["gamma"], lw=LW, zorder=2, gid="b_gamma")
    for p in ("beta", "alpha"):
        c = COL[p]
        T, dd, eo = d[f"b_T_{p}"], d[f"b_dF_{p}"], d[f"b_own2s_{p}"]
        a.fill_between(T, dd - eo, dd + eo, color=c, alpha=0.15, lw=0, zorder=2, gid=f"b_band_{p}")
        a.plot(T, dd, MK[p] + "-", color=c, ms=2.4, mew=0, lw=LW, zorder=3, gid=f"b_{p}")
        Ts, ds, es = d[f"b_Tsum_{p}"], d[f"b_dFsum_{p}"], d[f"b_own2s_sum_{p}"]
        a.fill_between(Ts, ds - es, ds + es, color=c, alpha=0.15, lw=0, zorder=2, gid=f"b_band_sum_{p}")
        a.plot(Ts, ds, MK[p] + "--", color=c, ms=2.4, mfc="white", mew=0.6, lw=0.8, zorder=3,
               gid=f"b_sum_{p}")
    a.set_xlim(285, 815)
    a.set_xticks(range(300, 801, 100))
    a.set_xlabel("Temperature [K]")
    a.set_ylim(-20, 11)
    a.set_yticks(range(-20, 11, 5))
    a.set_ylabel(r"$F - F_\gamma$ [meV/atom]", labelpad=2)
    hs = [Line2D([], [], color=COL[p], marker=MK[p], ms=2.4, mew=0, lw=LW, label=GREEK[p]) for p in PH]
    hs += [Line2D([], [], color=INK, lw=LW, label="energy integral"),
           Line2D([], [], color=INK, ls="--", lw=0.8, marker="o", ms=2.4, mfc="white", mew=0.6,
                  label="direct sum")]
    a.legend(handles=hs, loc="lower left", fontsize=FS - 1, handlelength=2.0, labelspacing=0.2,
             borderaxespad=0.3, ncol=1).set_gid("b_legend")


def _letters(fig, H, items) -> None:
    """Bold letters at the top left of each panel, level with the left edge of its y label or tick labels."""
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    for ax, letter in items:
        b = ax.get_position()
        lab = ax.yaxis.label
        x0 = (lab.get_window_extent(rr).x0 / fig.dpi) if lab.get_text() else b.x0 * WD - 0.12
        tl = [t.get_window_extent(rr).x0 / fig.dpi for t in ax.get_yticklabels() if t.get_text()]
        x0 = min([x0] + tl)
        fig.text(max(x0 - 0.02, 0.01) / WD, (b.y1 * H + 0.04) / H, letter, fontsize=FS_LETTER,
                 fontweight="bold", ha="left", va="bottom", gid=f"letter_{letter}")


def directsum_figure(d: dict):
    """The direct-sum page at its printed size."""
    style()
    fig = plt.figure(figsize=(WD, HD_))
    RH, RG, Y0 = 0.82, 0.10, 0.42
    ys = [Y0 + (2 - j) * (RH + RG) for j in range(3)]
    top = [_ax(fig, 0.62, y, 1.40, RH, WD, HD_) for y in ys]
    bot = [_ax(fig, 2.58, y, 1.40, RH, WD, HD_) for y in ys]
    for a, b_, p in zip(top, bot, PH):
        a.set_gid(f"a_top_{p}")
        b_.set_gid(f"a_bottom_{p}")
    _directsum_a(top, bot, d)
    b = _ax(fig, 4.62, Y0, 1.72, 3 * RH + 2 * RG, WD, HD_)
    b.set_gid("b")
    _directsum_b(b, d)
    _letters(fig, HD_, [(top[0], "a"), (b, "b")])
    return fig


HT0 = 3.45                         # in, the T0-scan page's height
EXP = {"beta": (523, 573), "alpha": (723, 773)}


def t0_key(t0: float) -> str:
    """The suffix of a column's arrays: ``300``, ``325``, ``337p5``, ``350``."""
    return f"{t0:g}".replace(".", "p")


def _t0_column(a, b, d, t0) -> None:
    """One reference temperature: a, F - F_gamma with the gamma -> beta crossing; b, F_alpha - F_beta."""
    k = t0_key(t0)
    for p, (lo, hi) in EXP.items():
        a.axvspan(lo, hi, color=COL[p], alpha=EXP_ALPHA, lw=0, zorder=0, gid=f"a_exp_{p}_{k}")
    b.axvspan(*EXP["alpha"], color=COL["alpha"], alpha=EXP_ALPHA, lw=0, zorder=0, gid=f"b_exp_{k}")
    a.axhline(0, color=COL["gamma"], lw=LW, zorder=1, gid=f"a_gamma_{k}")
    for p in ("beta", "alpha"):
        T, dd, e = d[f"a_T_{p}_{k}"], d[f"a_dF_{p}_{k}"], d[f"a_2s_{p}_{k}"]
        a.fill_between(T, dd - e, dd + e, color=COL[p], alpha=0.2, lw=0, zorder=2, gid=f"a_band_{p}_{k}")
        a.plot(T, dd, MK[p] + "-", color=COL[p], ms=1.8, mew=0, lw=0.8, zorder=3, gid=f"a_{p}_{k}")
    x, s2 = float(d[f"cross_K_{k}"]), float(d[f"cross_2sigma_K_{k}"])
    a.axvline(x, color="0.35", ls="--", lw=0.6, zorder=1, gid=f"a_cross_{k}")
    a.text(x + 12, 9.2, f"{x:.0f} $\\pm$ {s2:.0f} K", fontsize=FS - 1.5, va="top", color=COL["beta"],
           gid=f"a_cross_label_{k}")
    a.plot([t0], [-6.0], marker="^", color=INK, ms=3.2, mew=0, clip_on=False, zorder=5, gid=f"a_T0_{k}")
    a.set_xlim(285, 815)
    a.set_ylim(-6.0, 11)
    a.set_xticks([400, 600, 800])
    a.set_yticks([-5, 0, 5, 10])
    a.set_title(rf"$T_\mathrm{{0}}$ = {t0:g} K", fontsize=FS, pad=3)
    T, dd, e = d[f"b_T_{k}"], d[f"b_dF_{k}"], d[f"b_2s_{k}"]
    b.axhline(0, color=COL["beta"], lw=LW * 0.8, zorder=1, gid=f"b_beta_{k}")
    b.fill_between(T, dd - e, dd + e, color=COL["alpha"], alpha=0.22, lw=0, zorder=2, gid=f"b_band_{k}")
    b.plot(T, dd, MK["alpha"] + "-", color=COL["alpha"], ms=1.8, mew=0, lw=0.8, zorder=3, gid=f"b_alpha_{k}")
    x0, lo = float(d[f"zero_K_{k}"]), float(d[f"lower_K_{k}"])
    if np.isfinite(x0):
        b.axvline(x0, color="0.35", ls="--", lw=0.6, zorder=1, gid=f"b_zero_{k}")
    if np.isfinite(lo):
        b.axvline(lo, color="0.35", ls=":", lw=0.8, zorder=1, gid=f"b_lower_{k}")
    txt = ((f"zero: {x0:.0f} K" if np.isfinite(x0) else "zero: none") + "\n"
           + (f"lower end: {lo:.0f} K" if np.isfinite(lo) else "lower end: none"))
    b.text(0.96, 0.96, txt, transform=b.transAxes, ha="right", va="top", fontsize=FS - 1.5, zorder=6,
           bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85), gid=f"b_label_{k}")
    b.set_xlim(590, 1010)
    b.set_ylim(-1.6, 2.6)
    b.set_xticks([700, 900])
    b.set_yticks([-1, 0, 1, 2])
    b.set_xlabel("Temperature [K]")


def t0scan_figure(d: dict):
    """The T0-scan page at its printed size: one column per reference temperature of ``d["T0_K"]``."""
    style()
    fig = plt.figure(figsize=(WD, HT0))
    tops, bots = [], []
    for j, t0 in enumerate(float(t) for t in d["T0_K"]):
        a = _ax(fig, 0.60 + j * 1.48, 2.02, 1.30, 1.10, WD, HT0)
        b = _ax(fig, 0.60 + j * 1.48, 0.42, 1.30, 1.10, WD, HT0)
        a.set_gid(f"a_{t0_key(t0)}")
        b.set_gid(f"b_{t0_key(t0)}")
        _t0_column(a, b, d, t0)
        if j:
            a.set_yticklabels([])
            b.set_yticklabels([])
        tops.append(a)
        bots.append(b)
    tops[0].set_ylabel(r"$F - F_\gamma$ [meV/atom]", labelpad=2)
    bots[0].set_ylabel(r"$F_\alpha - F_\beta$ [meV/atom]", labelpad=2)
    _letters(fig, HT0, [(tops[0], "a"), (bots[0], "b")])
    return fig
