"""Fig. S4 (fig:alanine): EntroVAMP state identification on the alanine dipeptide."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_alanine.pdf": "SI/SI_alanine_dipeptide.pdf"}

MINUS = "−"
ANG_TICKS = [-180, 0, 180]
ANG_LABELS = [f"{MINUS}180", "0", "180"]
#: Eigenvalue colours as fig:agi_ksel (lambda_1 grey, then Okabe-Ito); 7 and 8 continue it.
LAM_COL = {1: "0.6", 2: "#0072B2", 3: "#D55E00", 4: "#009E73", 5: "#E69F00", 6: "#CC79A7",
           7: "#56B4E9", 8: "#1A1A1A"}
#: The four states in population order: the AgI phase colours, the fourth (0.15 %) the Li3PS4 beta red.
STATE_COL = ["#7D58BB", "#39B8A5", "#EBA600", "#B02425"]
UNSAMPLED = "#D9D9D6"
FS = FS_S = 8.0
FMAX = 12.0

#: The page, in mm: 468 TeX pt = 164.5 mm, one row of four panels.
W, H = 164.4, 40.0
BM, TM = 8.0, 4.5                  # bottom: tick labels + x label; top: room for the letters
PH = H - BM - TM                   # axes height of b, c, d
AX_B = (39.0, PH)                  # (left, width); b and d are square
CB_X, CB_W = AX_B[0] + PH + 1.6, 1.6
AX_C = (91.0, 24.0)
AX_D = (W - 3.5 - PH, PH)
A_W = 30.0
#: The two backbone bonds by 0-based atom index (PDB serials 7-9, 9-15): phi about N-CA, psi about CA-C.
BONDS = (((6, 8), r"$\phi$"), ((8, 14), r"$\psi$"))


def fes():
    """F/kT on the 100 x 100 (phi, psi) grid, unsampled bins masked, and the bin centres."""
    with np.load(FIGDATA / "fes.npz") as z:
        return np.ma.masked_invalid(z["F_kT"]), z["phi_deg"], z["psi_deg"]


def eigenvalues():
    """Lags in ps and the K = 8 model's eigenvalues at each, (n_lags, 8)."""
    with np.load(FIGDATA / "eigenvalues_k8.npz") as z:
        return z["lags_ps"], z["eig"]


def states():
    """Every frame's (phi, psi) in radians and its argmax state in the K = 4 model."""
    with np.load(FIGDATA / "states_k4.npz") as z:
        return z["phi_rad"], z["psi_rad"], z["assignments"].astype(int)


def density_alpha(phi, psi, n_bins=300, a_min=0.05, a_max=0.85):
    """Per-point opacity from the local 2-D density of one state, a drawing device only."""
    hist, xe, ye = np.histogram2d(phi, psi, bins=n_bins, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
    xi = np.clip(np.digitize(phi, xe) - 1, 0, n_bins - 1)
    yi = np.clip(np.digitize(psi, ye) - 1, 0, n_bins - 1)
    dd = hist[xi, yi].astype(float)
    return a_min + (a_max - a_min) * dd / dd.max()


def populations() -> list[float]:
    """The four states' shares of the frames, in percent, largest first."""
    _phi, _psi, s = states()
    _st, counts = np.unique(s, return_counts=True)
    return sorted((100.0 * counts / counts.sum()).tolist(), reverse=True)


def figure():
    """One row of four panels at the printed size."""
    ps.use_arial(FS, extra={"ytick.minor.width": 0.4})
    ink = ps.INK
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def axes(left, width):
        return fig.add_axes([left / W, BM / H, width / W, PH / H])

    def letter(x_mm, s):
        fig.text(x_mm / W, 1 - 0.6 / H, s, fontsize=9, fontweight="bold", ha="left", va="top")

    def ang_axes(ax):
        ax.set_xlim(-180, 180)
        ax.set_ylim(-180, 180)
        ax.set_xticks(ANG_TICKS)
        ax.set_xticklabels(ANG_LABELS)
        # at 8 pt the x and y end labels meet at the lower-left corner: pull the x ends in
        xt = ax.get_xticklabels()
        xt[0].set_ha("left")
        xt[-1].set_ha("right")
        ax.set_yticks(ANG_TICKS)
        ax.set_yticklabels(ANG_LABELS)
        ax.set_xlabel(r"$\phi$", labelpad=1.0)
        ax.set_ylabel(r"$\psi$", labelpad=0.5)
        ax.tick_params(axis="y", pad=1.5)
        ax.tick_params(axis="x", pad=2.6)
        ax.set_aspect("equal")

    # a: the molecule, and the two bonds whose torsions are phi and psi
    img = plt.imread(FIGDATA / "molecule.png")
    with np.load(FIGDATA / "molecule_atoms.npz") as z:
        pos, (sw, sh) = z["atom_xy_px"], z["svg_size_px"]
    ax = fig.add_axes([0, 0, A_W / W, (H - TM + 1.0) / H])
    ax.imshow(img, extent=(0, sw, sh, 0), interpolation="lanczos")
    pad = 0.05 * sw                                     # crop the renderer's padding to the atoms
    ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
    ax.set_ylim(pos[:, 1].max() + pad, pos[:, 1].min() - 2.2 * pad)   # SVG px, y down
    ax.set_aspect("equal", anchor="C")
    ax.axis("off")
    # a short curved arrow across each bond at its midpoint, the label on its upper end
    for (i, j), lab in BONDS:
        p, q = pos[i], pos[j]
        m, t = 0.5 * (p + q), (q - p) / np.linalg.norm(q - p)
        nrm = np.array([t[1], -t[0]])
        if nrm[1] > 0:                                  # nrm points up on the page (y down)
            nrm = -nrm
        r = 0.045 * sw
        ax.add_patch(FancyArrowPatch(m + r * nrm - 0.25 * r * t, m - r * nrm - 0.25 * r * t,
                                     connectionstyle="arc3,rad=-0.6",
                                     arrowstyle="-|>,head_length=2.0,head_width=1.1",
                                     lw=0.6, color=ink, shrinkA=0, shrinkB=0, zorder=5))
        ax.text(*(m + 1.55 * r * nrm - 0.25 * r * t), lab, fontsize=FS, ha="center",
                va="center", zorder=6)
    letter(0.0, "a")

    # b: the free-energy surface of the raw MD
    F, xc, yc = fes()
    levels = np.linspace(0, FMAX, 13)
    cmap = plt.get_cmap("viridis").copy()
    ax = axes(*AX_B)
    ax.set_facecolor(UNSAMPLED)
    cf = ax.contourf(xc, yc, F.T, levels=levels, cmap=cmap, extend="neither")
    ax.contour(xc, yc, F.T, levels=levels, colors="k", linewidths=0.2, alpha=0.3)
    ang_axes(ax)
    cax = fig.add_axes([CB_X / W, BM / H, CB_W / W, PH / H])
    cb = fig.colorbar(cf, cax=cax, ticks=[0, 4, 8, 12])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=1.5, pad=1.2, labelsize=FS_S, direction="in")
    cb.ax.minorticks_off()
    cb.set_label("$F$ [$k_{\\mathrm{B}}T$ ]", labelpad=1.5)   # thin space: T kerns into ]
    letter(AX_B[0] - 8.5, "b")

    # c: eigenvalues of the K = 8 model against lag
    lags, ev = eigenvalues()
    k_all = ev.shape[1]
    ax = axes(*AX_C)
    for k in range(k_all, 0, -1):
        ax.plot(lags, ev[:, k - 1], color=LAM_COL[k], lw=1.0,
                ls="-" if k <= 4 else (0, (3, 1.6)), zorder=3 if k == 1 else 4)
    x0 = lags[0]
    # the gap arrow, off the y axis, between lambda_4 and lambda_5 (log-interpolated)
    xg = 1.3 * x0
    l4, l5 = (np.interp(np.log(xg), np.log(lags), ev[:, k]) for k in (3, 4))
    ax.annotate("", xy=(xg, l4 - 0.012), xytext=(xg, l5 + 0.012),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.25,head_width=0.12",
                                mutation_scale=10, lw=0.5, color=ink, shrinkA=0, shrinkB=0))
    ax.text(xg * 1.12, 0.5 * (l4 + l5), "gap", fontsize=FS_S, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(x0, lags[-1])
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"Lag time $\tau$ [ps]", labelpad=1.5)
    ax.set_ylabel("Eigenvalues", labelpad=1.5)
    ax.tick_params(which="both", top=False, right=False, pad=1.5)
    # the key: a box beside the axes, its full height, one evenly spaced row per lambda_k
    lb_x, lb_w = 1.0 / AX_C[1], 6.6 / AX_C[1]
    ax.add_patch(plt.Rectangle((1 + lb_x, 0), lb_w, 1, transform=ax.transAxes,
                               facecolor="white", edgecolor=ink, lw=0.5, clip_on=False,
                               zorder=5))
    for k in range(1, k_all + 1):
        yk = 1 - (k - 0.5) / k_all
        x1 = 1 + lb_x + 0.9 / AX_C[1]
        ax.plot([x1, x1 + 2.4 / AX_C[1]], [yk, yk], transform=ax.transAxes, color=LAM_COL[k],
                lw=1.0, ls="-" if k <= 4 else (0, (3, 1.6)), clip_on=False, zorder=6,
                solid_capstyle="butt")
        ax.text(x1 + 3.0 / AX_C[1], yk, rf"$\lambda_{{\mathrm{{{k}}}}}$",
                transform=ax.transAxes, ha="left", va="center", fontsize=FS, zorder=6)
    letter(AX_C[0] - 8.5, "c")

    # d: every frame coloured by its state in the K = 4 model, numbered by population
    phi, psi, s = states()
    st, counts = np.unique(s, return_counts=True)
    order = st[np.argsort(-counts)]
    rgba = np.zeros((len(s), 4))
    for rank, state in enumerate(order):
        m = s == state
        rgba[m, :3] = matplotlib.colors.to_rgb(STATE_COL[rank])
        rgba[m, 3] = density_alpha(phi[m], psi[m])
    drawn = np.argsort(rgba[:, 3])
    ax = axes(*AX_D)
    ax.scatter(np.degrees(phi[drawn]), np.degrees(psi[drawn]), c=rgba[drawn], s=0.15,
               edgecolors="none", rasterized=True)
    for rank, state in enumerate(order):
        m = s == state
        cx = np.degrees(np.arctan2(np.sin(phi[m]).mean(), np.cos(phi[m]).mean()))
        cy = np.degrees(np.arctan2(np.sin(psi[m]).mean(), np.cos(psi[m]).mean()))
        cy = np.clip(cy, -180 + 14, 180 - 14)          # state 4 sits on psi = +-180
        ax.scatter(cx, cy, s=34, facecolor="white", edgecolor=ink, linewidth=0.5, zorder=5)
        ax.text(cx, cy, str(rank + 1), fontsize=FS_S, ha="center", va="center_baseline",
                zorder=6)
    ang_axes(ax)
    letter(AX_D[0] - 8.5, "d")
    return fig


def draw(out: Path | None = None) -> list[Path]:
    """Draw the row into ``out`` (default ``figures/out/si/alanine/``)."""
    target = (Path(out) if out is not None else OUT) / "si_alanine.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white", dpi=600)]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
