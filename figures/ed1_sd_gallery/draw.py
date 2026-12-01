"""Extended Data Fig. 1 (edfig:agi_sd_gallery_gnn): the stacking sequences of stacking-disordered AgI sampled by the runs biasing h_alpha at 380 K, one panel per distinct unit, 2 x 4."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import paperstyle as ps  # noqa: E402
import es_blocks as eb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = HERE.parent / "out" / HERE.name
REFERENCE = {"ed1_sd_gallery.pdf": "EDFig1_AgI_sd_gallery_GNN.pdf"}
INK = eb.INK

#: A panel in px (0.056 A/px) and in inches; a pixel column is 1/600 in.
PANEL_PX = (622, 561)
PANEL_IN = (1.036, 0.935)
DPI = 600
PANEL_MM = tuple(v * 25.4 for v in PANEL_IN)
#: The page (mm): 179 wide, 4 columns; rows of GAP_TOP + panel + GAP_ROW; a key band.
W_MM = 179.0
N_COL = 4
GAP_TOP, GAP_ROW, KEY_H = 1.0, 3.0, 7.0
SHIFT_RIGHT = 1.5
#: The stacking letters: 6 pt, their right edge 35 px (600 dpi) left of the panel's ink.
FS_LETTERS = 6.0
LETTER_GAP_PX = 35
FS_KEY = 9.0
#: The key, in the class order of ``snap_class_*`` (bcc, hcp, fcc, other); hcp and fcc
#: are always listed, bcc and other only when a panel shows one.
KEY_LABELS = ("bcc I (α)", "hcp I (β)", "fcc I (γ)", "other I")
KEY_ALWAYS = (1, 2)


def n_rows(n_panels: int) -> int:
    return -(-n_panels // N_COL)


def page_mm(n_panels: int = 8) -> tuple[float, float]:
    """The page (mm): 179 wide; rows of 1.0 + panel + 3.0 mm, and the 7 mm key."""
    return W_MM, n_rows(n_panels) * (GAP_TOP + PANEL_MM[1] + GAP_ROW) + KEY_H


def figdata():
    """The committed arrays (``ed1_sd_gallery.npz``), loaded into memory."""
    with np.load(FIGDATA / "ed1_sd_gallery.npz") as z:
        return {k: z[k] for k in z.files}


class _Panel(dict):
    """Panel ``i`` of the gallery under the names es_blocks reads (row ``panel``)."""
    @property
    def files(self):
        return list(self)


def panel_view(data, i: int) -> _Panel:
    v = _Panel({k: data[k] for k in ("snap_window_A", "snap_disc_radius_A", "snap_disc_edge_A")})
    for k in ("xy", "class", "layers", "layer_y"):
        v[f"snap_{k}_panel_{i}"] = data[f"snap_{k}_{i}"]
    return v


def panel_rect_mm(i: int, n_panels: int = 8) -> tuple[float, float, float, float]:
    """Panel ``i``'s axes in mm from the page's lower left: (left, bottom, width, height)."""
    w, h = page_mm(n_panels)
    pw, ph = PANEL_MM
    cw = w / N_COL
    col, row = i % N_COL, i // N_COL
    x0 = col * cw + (cw - pw) / 2 + SHIFT_RIGHT
    y0 = h - row * (GAP_TOP + ph + GAP_ROW) - GAP_TOP - ph
    return x0, y0, pw, ph


def ink_left_px(data, i: int) -> int:
    """The panel's leftmost non-white pixel column: the column holding the leftmost
    disc's outer edge (its centre - radius - outline), clipped to the panel."""
    xy = np.asarray(data[f"snap_xy_{i}"], float)
    win_w = float(data["snap_window_A"][0])
    a_per_px = win_w / PANEL_PX[0]
    reach = float(data["snap_disc_radius_A"]) + float(data["snap_disc_edge_A"])
    return max(0, math.floor((xy[:, 0].min() + win_w / 2 - reach) / a_per_px))


def _letters(fig, data, i: int, rect_mm) -> list:
    """The stacking letters of panel ``i``, top down, right-aligned 35 px (600 dpi) left
    of the panel's ink, centred on each lettered row (``va='center_baseline'``)."""
    w, h = fig.get_size_inches() * 25.4
    x0, y0, pw, ph = rect_mm
    win_h = float(data["snap_window_A"][1])
    x = x0 + (ink_left_px(data, i) - LETTER_GAP_PX) / DPI * 25.4
    out = []
    for letter, ya in zip(str(data[f"snap_layers_{i}"]),
                          np.asarray(data[f"snap_layer_y_{i}"], float)):
        y = y0 + ph / 2 + ya * ph / win_h
        t = fig.text(x / w, y / h, letter, fontsize=FS_LETTERS, ha="right",
                     va="center_baseline", gid=f"letters_{i}")
        out.append(t)
    return out


def classes_shown(data) -> list[int]:
    n = len(data["panel_run"])
    seen = set(np.concatenate([np.asarray(data[f"snap_class_{i}"], int) for i in range(n)]))
    return [c for c in range(4) if c in seen or c in KEY_ALWAYS]


def _key(fig, data, h_mm: float):
    handles = [Line2D([], [], ls="none", marker="o", ms=7, mfc=eb.CLASS_COLOURS[c],
                      mec=eb.DISC_EDGE, mew=0.6, label=KEY_LABELS[c])
               for c in classes_shown(data)]
    leg = fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False,
                     fontsize=FS_KEY, bbox_to_anchor=(0.5, (KEY_H / 2) / h_mm),
                     handletextpad=0.3, columnspacing=1.6)
    leg.set_gid("key")
    return leg


def figure():
    """The page: eight panels in two rows of four, their letters, and the key."""
    ps.use_arial(FS_KEY)
    data = figdata()
    n = len(data["panel_run"])
    w, h = page_mm(n)
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    for i in range(n):
        rect = panel_rect_mm(i, n)
        ax = fig.add_axes([rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h])
        ax.set_gid(f"panel_{i}")
        eb.draw_snapshot(ax, panel_view(data, i), "panel", i)
        _letters(fig, data, i, rect)
    _key(fig, data, h)
    return fig


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/ed1_sd_gallery/``)."""
    target = (Path(out) if out is not None else OUT) / "ed1_sd_gallery.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    with ps.figure_style():
        fig = figure()
        fig.savefig(target, bbox_inches=None, pad_inches=0.0, facecolor="white",
                    metadata={"CreationDate": None})    # the same bytes on every run
        plt.close(fig)
    return [target]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
