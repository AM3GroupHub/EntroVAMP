"""Fig. 2 (fig:toy_agi): EntroVAMP on a three-well model, the Ag states of gamma-AgI, and the AgI entropies against experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import paperstyle as ps  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = HERE.parent / "out" / HERE.name
REFERENCE = {"fig2_toy_agi.pdf": "Fig2_toy_AgI.pdf"}
#: The experiment's records: EntroVAMP S_config and S_vib per atom, the measured transition entropy, Hong-Liu S_config.
EXPECTED = HERE.parents[1] / "experiments" / "entropy_agi" / "expected"
AGI_TABLE = EXPECTED / "agi_entropy.json"
HONG_LIU_TABLE = EXPECTED / "agi_hong_liu.json"
#: The paper's phase names -> the runs' own.
RUN_PHASE = {"alpha": "alpha", "beta": "hcp", "gamma": "cubic"}

NAVY, NAVY_L = "#2E4A62", "#A9BCCF"
COL = {"Hong–Liu": NAVY_L, "EntroVAMP": NAVY}
C_EXPT = "white"
EDGE, EDGE_LW = "#333333", 0.3
H_VIB, H_EXP = "//////", "/"
SCOL = ["#7D58BB", "#4D4D4D", "#39B8A5", "#EBA600", "#4A86C5"]    # model states sigma0..4
ORDER = [1, 4, 0, 3, 2]                                          # model state of each column
DISP = {k: j + 1 for j, k in enumerate(ORDER)}                   # -> displayed sigma_1..sigma_5
ACOL = dict(I="#8661C5", Ag="#FFB900", centre="#B02425")
LAM_COL = {1: "#999999", 2: "#0072B2", 3: "#D55E00", 4: "#009E73", 5: "#E69F00", 6: "#CC79A7"}
WELL_COL = [tuple(0.45 * np.array(matplotlib.colors.to_rgb(c)) + 0.55)
            for c in ("#7D58BB", "#39B8A5", "#EBA600")]
FS, FS_LET = 9.0, 10.0

# layout (mm), bottom-up
W = 508.0 / 72.0 * 25.4                                  # 179.2 mm, the manuscript's text width
LM, RM = 13.0, 1.5
IW, HW, IG, HG = 26.0, 26.0, 12.0, 12.0                  # g, f: equal widths
IX = W - RM - IW
HX = IX - IG - HW
CG = 2.5
CW = (HX - HG - LM - 4 * CG) / 5                         # state column width
IN_FW, IN_Y0 = 0.76, 3.0                                 # inset: width fraction, g value of its bottom
IMG_W = IN_FW * CW
PH_E = 36.0
Y_E = 10.0
Y_HI = Y_E                                               # f, g: bottom aligned with e
PH_HI = Y_E + PH_E - Y_HI
KEY_DY, KEY_ROW = 8.0, 4.2                               # e legend: top row above e, row pitch
Y_R2, PH_R2 = Y_E + PH_E + KEY_DY + 10.5, 12.0           # row of d
PH_D = 12.0
Y_D = Y_R2
PH_TOP = 25.0
Y_TOP = Y_R2 + PH_R2 + 12.5
H = Y_TOP + PH_TOP + 5.0
GAP = 12.5
D_I_KEY = 2.3                                            # legend: I sphere diameter [mm]


def toy() -> dict:
    with np.load(FIGDATA / "toy.npz") as z:
        return {k: z[k] for k in z.files}


def rdf() -> dict:
    with np.load(FIGDATA / "rdf_states.npz") as z:
        return {k: z[k] for k in z.files}


def entropies() -> dict:
    """S_vib and S_config per atom (J/mol/K) of alpha, beta, gamma by method, and the
    measured transition entropy with its uncertainty."""
    agi = json.loads(AGI_TABLE.read_text())
    hl = json.loads(HONG_LIU_TABLE.read_text())["phases"]
    ph = agi["phases"]
    expt = agi["transitions"]["hcp_to_alpha"]
    assert expt["experiment"] == agi["transitions"]["cubic_to_alpha"]["experiment"]
    return {
        "S_vib": {p: float(ph[r]["S_vib"]) for p, r in RUN_PHASE.items()},
        "S_config": {"Hong–Liu": {p: float(hl[r]["S_config"]) for p, r in RUN_PHASE.items()},
                     "EntroVAMP": {p: float(ph[r]["S_config_per_atom"])
                                   for p, r in RUN_PHASE.items()}},
        "expt": float(expt["experiment"]), "expt_err": float(expt["experiment_uncertainty"]),
    }


def figure():
    """The page at its printed size, 179.2 mm wide."""
    ps.use_arial(FS, extra={"hatch.linewidth": 0.5})
    ink = ps.INK
    t = toy()
    dt = float(t["dt"])
    scan = t["scan_lags"] * dt
    with np.load(FIGDATA / "cells.npz") as z:
        pw0, ph0 = (int(v) for v in z["layout_size_px"])
    img_h = IMG_W * ph0 / pw0
    y_gtop = max(IN_Y0 / (1 - img_h / PH_E), 4.7)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    pw = (W - LM - RM - 2 * GAP) / 3

    def axes_mm(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def style(ax):
        ax.tick_params(which="both", top=False, right=False, pad=1.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    def letter(ax, ch, dx_mm, w_mm, h_mm):
        ax.text(dx_mm / w_mm, 1 + 1.5 / h_mm, ch, transform=ax.transAxes, fontsize=FS_LET,
                fontweight="bold", ha="left", va="baseline")

    def text_width_mm(txt):
        fig.canvas.draw()
        return txt.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).width * 25.4

    # a: the potential and its three wells
    ax = axes_mm(LM, Y_TOP, pw, PH_TOP)
    x, U, bar = t["x"], t["U_kT"], t["barriers"]
    edges = np.concatenate([[x[0]], bar, [x[-1]]])
    for i in range(3):
        m = (x >= edges[i]) & (x <= edges[i + 1])
        ax.fill_between(x[m], -6, U[m], color=WELL_COL[i], lw=0)
        ax.text((-2.5, 0.0, 2.5)[i], -5.0, str(i + 1), fontsize=FS, ha="center", va="center")
    ax.plot(x, U, color=ink, lw=1.0)
    for b in bar:
        ax.axvline(b, color=ink, lw=0.5, ls=(0, (2, 1.5)))
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5.5, 1.0)
    ax.set_xlabel("$x$", labelpad=2.0)
    ax.set_ylabel(r"$U(x)/k_\mathrm{B}T$", labelpad=1.5)
    ax.set_xticks([-4, 0, 4])
    ax.set_yticks([-4, -2, 0])
    style(ax)
    letter(ax, "a", -10.0, pw, PH_TOP)

    # b: the smallest eigenvalue of each K-state model against lag
    ax = axes_mm(LM + pw + GAP, Y_TOP, pw, PH_TOP)
    ax.axhline(0, color=ink, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
    ax.plot(scan, t["eig_K2"][:, 0], color=LAM_COL[1], lw=1.0, zorder=2, label=r"$\lambda_\mathrm{1}$")
    for K in (2, 3, 4, 5):
        ax.plot(scan, t[f"eig_K{K}"][:, K - 1], color=LAM_COL[K], lw=1.0,
                ls="-" if K <= 3 else (0, (3, 1.6)), zorder=4 if K <= 3 else 3,
                label=rf"$\lambda_{{\mathrm{{{K}}}}}$")
    ax.set_xscale("log")
    ax.set_xlim(scan[0], scan[-1])
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.set_ylim(-0.17, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"Lag time $\tau$", labelpad=1.5)
    ax.set_ylabel(r"$\lambda_K$", labelpad=1.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.15), frameon=False, handlelength=1.5,
              ncol=2, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.15, columnspacing=0.8)
    style(ax)
    letter(ax, "b", -10.0, pw, PH_TOP)

    # c: the selected K against the training lag, three seeds
    ax = axes_mm(LM + 2 * (pw + GAP), Y_TOP, pw, PH_TOP)
    ax.axhline(3, color=ink, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
    sel = t["selected_K"].astype(float)
    m, sd = sel.mean(0), sel.std(0)
    ax.errorbar(t["tau_train"], m, yerr=sd if sd.any() else None, color=NAVY, lw=0.8,
                marker="o", ms=3.2, mfc=NAVY, mec="none", mew=0, elinewidth=0.6, capsize=1.5,
                capthick=0.6, zorder=4)
    ax.set_xlim(-0.8, 19.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(1.5, 4.5)
    ax.set_yticks([2, 3, 4])
    ax.set_xlabel(r"Training lag $\tau_\mathrm{train}$", labelpad=1.5)
    ax.set_ylabel(r"Selected $K$", labelpad=1.5)
    style(ax)
    letter(ax, "c", -10.0, pw, PH_TOP)

    # d: ground-truth and EntroVAMP states along a segment of the trajectory
    fl = 17.0
    wd = W - RM - LM - fl
    ax = axes_mm(LM + fl - 4.0, Y_D, wd, PH_D)
    truth, state, relabel = t["truth"], t["state"], t["relabel"]
    n0, n1 = 0, len(truth)
    tt = np.arange(n0, n1) * dt
    for row, lab in ((1, truth[n0:n1]), (0, relabel[state[n0:n1]])):
        cuts = np.flatnonzero(np.diff(lab)) + 1
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts, [len(lab)]])
        for s0, s1 in zip(starts, ends):
            ax.add_patch(plt.Rectangle((tt[s0], row + 0.1), tt[min(s1, len(tt) - 1)] - tt[s0] + dt,
                                       0.8, color=WELL_COL[int(lab[s0])], lw=0))
    ax.set_xlim(tt[0], tt[-1] + dt)
    ax.set_ylim(0, 2)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["EntroVAMP", "Ground truth"])
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.annotate("", xy=(1.02, -0.12), xytext=(0.0, -0.12), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color=ink,
                                lw=0.6, shrinkA=0, shrinkB=0))
    tr_x = ax.get_xaxis_transform()
    for tick in (0, 100, 200, 300):
        ax.plot([tick, tick], [-0.12, -0.04], color=ink, lw=0.5, transform=tr_x, clip_on=False)
        ax.text(tick, -0.22, str(tick), transform=tr_x, ha="center", va="top", fontsize=FS)
    ax.text(-0.012, -0.12, "Time $t$", transform=ax.transAxes, ha="right", va="center",
            fontsize=FS)
    letter(ax, "d", -(fl - 4.0) - 10.0, wd, PH_D)

    # e: Ag-Ag g(r) of each gamma-AgI state, its cell as an inset
    d = rdf()
    r = d["r"]
    for j, k in enumerate(ORDER):
        x0 = LM + j * (CW + CG)
        ax = axes_mm(x0, Y_E, CW, PH_E)
        ax.plot(r, d["g_ag_all"], color="#D0D0D0", lw=2.2, solid_capstyle="round", zorder=1)
        ax.plot(r, d["g_ag_state"][k], color=SCOL[k], lw=1.0, zorder=2)
        ax.axhline(1.0, color="#B3B3B3", lw=0.4, ls=(0, (2, 1.4)), zorder=0)
        ax.set_xlim(2.4, 8.0)
        ax.set_ylim(0, y_gtop)
        ax.set_xticks([3, 5, 7])
        ax.set_xlabel(r"$r$ [Å]", labelpad=1.0)
        if j == 0:
            ax.set_ylabel(r"$g_\sigma^{\mathrm{Ag–Ag}}(r)$", labelpad=1.5, y=0.5)
            letter(ax, "e", -10.0, CW, PH_E)
        else:
            ax.tick_params(labelleft=False)
        style(ax)
        ax.set_yticks([0, 2, 4, 6] if y_gtop >= 6 else [0, 2, 4])
        ia = ax.inset_axes([1 - IMG_W / CW, 1 - img_h / PH_E, IMG_W / CW, img_h / PH_E])
        ia.imshow(np.asarray(Image.open(FIGDATA / f"cell_sigma{k}.png").convert("RGB")),
                  interpolation="none")
        ia.set_axis_off()

    # e legend: two rows above e, centred over the five state columns
    rows = [[("line", "#D0D0D0", "all Ag")]
            + [("line", SCOL[k], rf"$\sigma_\mathrm{{{DISP[k]}}}$") for k in ORDER],
            [("ball", ACOL["I"], "I"), ("ball", ACOL["Ag"], "Ag"),
             ("ball", ACOL["centre"], "central Ag")]]
    hl0, hg, ig = 4.0, 1.0, 3.6                          # handle length, handle-text gap, item gap
    e_x0, e_x1 = LM, LM + 5 * CW + 4 * CG
    icons = {"I": "legend_sphere_I.png", "Ag": "legend_sphere_Ag.png",
             "central Ag": "legend_sphere_centralAg.png"}
    for ri, items in enumerate(rows):
        ky = Y_E + PH_E + KEY_DY - ri * KEY_ROW
        ws = []
        for _, _, txt in items:
            tx = fig.text(0, 0, txt, fontsize=FS)
            ws.append(text_width_mm(tx))
            tx.remove()
        hls = [hl0 if k_ == "line" else 2.2 for k_, _, _ in items]
        tot = sum(h_ + hg + w for h_, w in zip(hls, ws)) + ig * (len(items) - 1)
        kx = e_x0 + (e_x1 - e_x0 - tot) / 2
        for (kind, c, txt), w, hl in zip(items, ws, hls):
            if kind == "line":
                fig.add_artist(plt.Line2D([kx / W, (kx + hl) / W], [ky / H, ky / H], color=c,
                                          lw=2.2 if txt == "all Ag" else 1.0,
                                          solid_capstyle="round", transform=fig.transFigure))
            else:
                # the VESTA sphere at its true relative radius: 304 px is the I sphere's diameter
                ic = Image.open(FIGDATA / icons[txt]).convert("RGBA")
                rr = 0.5 * ic.width * D_I_KEY / 304.0
                sa = axes_mm(kx + hl / 2 - rr, ky - rr, 2 * rr, 2 * rr)
                px = max(8, int(round(2 * rr / 25.4 * 1200)))   # 1200 dpi at print size
                sa.imshow(np.asarray(ic.resize((px, px), Image.LANCZOS)), interpolation="none")
                sa.set_axis_off()
            fig.text((kx + hl + hg) / W, ky / H, txt, ha="left", va="center", fontsize=FS)
            kx += hl + hg + w + ig

    # f: S_config by method
    s = entropies()
    ax = axes_mm(HX, Y_HI, HW, PH_HI)
    xb = np.arange(3)
    bw = 0.36
    for mi, meth in enumerate(COL):
        ax.bar(xb + (mi - 0.5) * (bw + 0.03), [s["S_config"][meth][p] for p in RUN_PHASE], bw,
               color=COL[meth], edgecolor=EDGE, lw=EDGE_LW)
    ax.set_xticks(xb)
    ax.set_xticklabels([r"$\alpha$", r"$\beta$", r"$\gamma$"])
    ax.tick_params(axis="x", length=0, pad=2.5)
    g_top = 7.6                                          # legend headroom above the 0-6 axis
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, g_top)
    ax.set_yticks([0, 2, 4, 6])
    ax.spines["left"].set_bounds(0, 6)
    ax.set_ylabel(r"$S_\mathrm{config}$ [J/mol$_\mathrm{atom}$/K]", labelpad=1.5, y=6 / 2 / g_top)
    style(ax)
    letter(ax, "f", -11.0, HW, PH_HI)
    ax.legend([Patch(facecolor=COL[m_], edgecolor=EDGE, lw=EDGE_LW) for m_ in COL], list(COL),
              loc="upper right", frameon=False, handlelength=1.1, handletextpad=0.4,
              labelspacing=0.25, borderaxespad=0.1)

    # g: Delta S of the two transitions against experiment
    ax = axes_mm(IX, Y_HI, IW, PH_HI)

    def hatch_col(c):
        if c == "white":
            return EDGE
        rr, gg, bb = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return "white" if 0.2126 * rr + 0.7152 * gg + 0.0722 * bb < 0.32 else EDGE

    bw = 0.27
    pairs = (("beta", r"$\beta\rightarrow\alpha$"), ("gamma", r"$\gamma\rightarrow\alpha$"))
    for gi_, (ph, _) in enumerate(pairs):
        dv = s["S_vib"]["alpha"] - s["S_vib"][ph]
        for mi, meth in enumerate(COL):
            xbar = gi_ + (mi - 1) * (bw + 0.03)
            dc = s["S_config"][meth]["alpha"] - s["S_config"][meth][ph]
            ax.bar(xbar, dv, bw, color=COL[meth], edgecolor=hatch_col(COL[meth]), lw=0,
                   hatch=H_VIB, zorder=2)
            ax.bar(xbar, dc, bw, bottom=dv, color=COL[meth], lw=0, zorder=2)
            ax.bar(xbar, dv + dc, bw, fill=False, edgecolor=EDGE, lw=EDGE_LW, zorder=3)
            ax.plot([xbar - bw / 2, xbar + bw / 2], [dv, dv], color=EDGE, lw=EDGE_LW, zorder=3)
        xe = gi_ + (bw + 0.03)
        ax.bar(xe, s["expt"], bw, color=C_EXPT, edgecolor=EDGE, lw=0, hatch=H_EXP, zorder=2)
        ax.bar(xe, s["expt"], bw, fill=False, edgecolor=ink, lw=0.6, zorder=3)
        ax.errorbar(xe, s["expt"], yerr=s["expt_err"], fmt="none", ecolor=ink, elinewidth=0.6,
                    capsize=1.8, capthick=0.6, zorder=4)
    ax.set_xticks(range(2))
    ax.set_xticklabels([lab for _, lab in pairs])
    ax.tick_params(axis="x", length=0, pad=2.5)
    h_top = 10.9
    ax.set_xlim(-0.7, 1.7)                               # 2.4 = 3.2 x 0.27 / 0.36: f's bar width
    ax.set_ylim(0, h_top)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_ylabel(r"$\mathrm{\Delta} S$ [J/mol$_\mathrm{atom}$/K]", labelpad=1.5, y=8.6 / 2 / h_top)
    style(ax)
    ax.spines["left"].set_bounds(0, 8.6)
    letter(ax, "g", -11.0, IW, PH_HI)
    ax.legend([Patch(facecolor=C_EXPT, edgecolor=EDGE, lw=EDGE_LW, hatch=H_EXP),
               Patch(facecolor="white", edgecolor=EDGE, lw=EDGE_LW, hatch=H_VIB)],
              ["Expt.", r"$\mathrm{\Delta} S_\mathrm{vib}$"], loc="upper left", ncol=1, frameon=False,
              handlelength=1.1, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    return fig


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/fig2_toy_agi/``)."""
    target = (Path(out) if out is not None else OUT) / "fig2_toy_agi.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
