"""Fig. S5 (fig:agi_ksel): eigenvalues of the Ag transition matrix against lag time, for the K_Ag used and for K_Ag + 1."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
sys.path.insert(0, str(FIGURES / "common"))
import paperstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
REFERENCE = {"si_agi_ksel.pdf": "SI/SI_AgI_K_selection.pdf"}

#: Columns: (title, the run's phase, the paper's K_Ag); row 2 has K_Ag + 1, its extra eigenvalue dashed in ink.
PHASES = [(r"$\alpha$-AgI", "alpha", 5), (r"$\beta$-AgI", "hcp", 4),
          (r"$\gamma$-AgI", "cubic", 5)]
#: One colour per eigenvalue index (Okabe-Ito, lambda_1 grey), shared with fig:alanine (c).
LAM_COL = {1: "#999999", 2: "#0072B2", 3: "#D55E00", 4: "#009E73", 5: "#E69F00", 6: "#CC79A7",
           7: "#56B4E9", 8: "#1A1A1A"}
FS = 8.0
#: The page, in mm: the SI text width is 468 pt = 164.5 mm.
W, H = 164.0, 100.0
LM, RM, BM, TM, GAP, VGAP = 13.0, 3.5, 8.5, 5.5, 6.0, 13.0


def eigenvalues() -> dict:
    """(lags in ps, eigenvalues (n_lags, K) in descending order) per (phase, K)."""
    with np.load(FIGDATA / "eigenvalues.npz") as z:
        dt = float(z["dt_ps"])
        return {(phase, k): (z[f"lags_frames_{phase}_K{k}"] * dt, z[f"eig_{phase}_K{k}"])
                for _title, phase, kp in PHASES for k in (kp, kp + 1)}


def figure():
    """The two-row, three-column page at its printed size."""
    ps.use_arial(FS)
    ink = ps.INK
    eig = eigenvalues()
    pw = (W - LM - RM - 2 * GAP) / 3
    ph = (H - BM - TM - VGAP) / 2
    ymin = min(-0.05, min(e.min() for _x, e in eig.values()) - 0.04)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    for i in range(2):                                     # row 0: paper K, row 1: K + 1
        for j, (title, phase, k_paper) in enumerate(PHASES):
            x, e = eig[(phase, k_paper + i)]
            k = e.shape[1]
            n_ok = k - 1 if i == 1 else k                  # eigenvalues drawn solid
            y0 = BM + (1 - i) * (ph + VGAP)
            ax = fig.add_axes([(LM + j * (pw + GAP)) / W, y0 / H, pw / W, ph / H])
            ax.axhline(0, color=ink, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
            for n in range(1, n_ok + 1):
                ax.plot(x, e[:, n - 1], color=LAM_COL[n], lw=1.0, zorder=3 if n == 1 else 4,
                        label=rf"$\lambda_{{\mathrm{{{n}}}}}$")
            if i == 1:                                     # the extra eigenvalue of K + 1
                ax.plot(x, e[:, k - 1], color=ink, lw=1.0, ls=(0, (3, 1.6)), zorder=6,
                        label=rf"$\lambda_{{\mathrm{{{k}}}}}$")
            ax.set_xscale("log")
            ax.set_xlim(x[0], 100.0)                       # 0.3-100 ps; computed to T/4
            ax.set_xticks([1, 10, 100])
            ax.set_xticklabels(["1", "10", "100"])
            ax.set_ylim(ymin, 1.04)
            ax.set_yticks([-0.5, 0, 0.5, 1.0])             # one scale for both rows
            ax.set_yticklabels(["−0.5", "0", "0.5", "1"] if j == 0 else [])
            ax.set_xlabel(r"Lag time $\tau$ [ps]", labelpad=1.5)
            if j == 0:
                ax.set_ylabel(r"Eigenvalue $\lambda_k$", labelpad=2.0)
            ax.tick_params(which="both", top=False, right=False, pad=1.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(loc="upper right", frameon=False, handlelength=1.4, handletextpad=0.4,
                      borderaxespad=0.2, labelspacing=0.25, ncol=2, columnspacing=0.9)
            # letter at the panel's own left edge, title on the same baseline after it
            ty = 1 + 2.2 / ph
            ax.text(0, ty, "abcdef"[3 * i + j], transform=ax.transAxes, fontsize=9,
                    fontweight="bold", ha="left", va="baseline")
            ax.text(3.4 / pw, ty, f"{title}, $K_{{\\mathrm{{Ag}}}} = \\mathrm{{{k}}}$",
                    transform=ax.transAxes, fontsize=FS, ha="left", va="baseline")
    return fig


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/si/agi_ksel/``)."""
    target = (Path(out) if out is not None else OUT) / "si_agi_ksel.pdf"
    with ps.figure_style():
        return [ps.save(figure(), target, facecolor="white")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
