"""Blocks of the AgI enhanced-sampling figures (Fig. 4, Extended Data Figs. 1 and 2) on their figdata
schema: ``draw_row`` (a row of iodine snapshots and per-Ag CV hexbins),
``draw_strip`` (a run's a-CNA class fractions against time), ``draw_colorbar``, ``basin_markers`` and
``place_text`` (text anchored as a TikZ node), ``fit_fontsize`` (a label's size shrunk to fit a width).
Positions in mm are from the page's lower left.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cbook
from matplotlib import transforms as mtransforms
from matplotlib.collections import EllipseCollection, PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath, text_to_path

#: Ink of text, axes and lines.
INK = "#1A1A1A"
#: The paper's AgI phase colours, in the class order of ``snap_class_*``: bcc, hcp, fcc, other.
C_ALPHA, C_HCP, C_CUBIC, C_OTHER = "#7D58BB", "#39B8A5", "#EBA600", "#D9D9D6"
CLASS_COLOURS = (C_ALPHA, C_HCP, C_CUBIC, C_OTHER)
#: The outline of every disc.
DISC_EDGE = "#2B2B2B"

#: Hexbin colour scale: Ag atoms per frame in a hexagon, log 0.2-50 (0.2 is one Ag in five pooled frames).
HEX_CMAP = "YlGnBu"
HEX_VMIN, HEX_VMAX = 0.2, 50.0
HEX_TICKS = (0.2, 1, 5, 50)
HEX_EDGE_LW = 0.2            # pt, edgecolors="face": closes the seams between hexagons
#: Basin markers in the order of ``anchors`` (alpha, beta, gamma): marker, colour, area relative to the square.
BASINS = (("s", C_ALPHA, 1.0), ("^", C_HCP, 1.35), ("*", C_CUBIC, 2.3))
BASIN_S = 20.0               # pt^2, the square's area in the small cells
#: The mean-CV track: line and the white marker at the cell's own time.
TRACK_LW, TRACK_MS, TRACK_MEW = 0.6, 1.8, 0.5
#: Ticks of the hexbin cells.
HEX_TICK_LEN, HEX_TICK_PAD = 1.6, 2.0

#: Strip of class fractions: the 3-point running mean the published panel draws.
STRIP_SMOOTH = 3
#: A class line is drawn only where that class holds at least this share (%).
STRIP_LINE_MIN = 3.0
STRIP_LW = 1.0
TICK_LEN = 2.6

#: Stacking letters: printed size and their right edge's gap to the snapshot.
FS_LETTERS = 6.0
LETTER_GAP_MM = 0.4
#: The time label's top sits this far under its snapshot.
LABEL_GAP_MM = 0.9

MM = 1.0 / 25.4


def lighten(colour, f: float = 0.70) -> tuple:
    """``colour`` mixed with white, ``f`` of the way."""
    rgb = np.asarray(mcolors.to_rgb(colour))
    return tuple(rgb + (1 - rgb) * f)


def running_mean(x, n: int) -> np.ndarray:
    """Running mean of width ``n``, edge-padded, same length."""
    xp = np.pad(np.asarray(x, float), n // 2, mode="edge")
    return np.convolve(xp, np.ones(n) / n, mode="valid")


def strip_percent(data, row: str) -> np.ndarray:
    """The drawn strip of ``row`` in %: the running mean of the raw bcc, hcp, fcc fractions, one column each."""
    frac = np.asarray(data[f"strip_frac_{row}"], float)
    return np.stack([100 * running_mean(frac[:, j], STRIP_SMOOTH) for j in range(3)], 1)


def hex_norm() -> mcolors.LogNorm:
    return mcolors.LogNorm(vmin=HEX_VMIN, vmax=HEX_VMAX)


def hex_centres(data) -> np.ndarray:
    """Every hexagon centre of the committed lattice, in ``hex_<r>_<k>`` order: the first lattice at
    (x_edges[i], y_edges[j]), x-major, then the second at the midpoints."""
    xe, ye = np.asarray(data["hex_x_edges"], float), np.asarray(data["hex_y_edges"], float)
    sx, sy = xe[1] - xe[0], ye[1] - ye[0]
    first = np.stack([np.repeat(xe, len(ye)), np.tile(ye, len(xe))], 1)
    second = np.stack([np.repeat(xe[:-1] + sx / 2, len(ye) - 1),
                       np.tile(ye[:-1] + sy / 2, len(xe) - 1)], 1)
    return np.concatenate([first, second])


def hex_polygon(data) -> np.ndarray:
    """The hexagon ``Axes.hexbin`` draws for this lattice, about its centre."""
    xe, ye = np.asarray(data["hex_x_edges"], float), np.asarray(data["hex_y_edges"], float)
    sx, sy = xe[1] - xe[0], ye[1] - ye[0]
    return [sx, sy / 3] * np.array([[.5, -.5], [.5, .5], [0., 1.], [-.5, .5], [-.5, -.5],
                                    [0., -1.]])


def row_times(data, row: str) -> list[float]:
    """The times (ps) of ``row``, in time-index order."""
    i = list(data["rows"]).index(row)
    return [float(t) for t in data["row_times_ps"][i] if np.isfinite(t)]


def _ink_extent(s: str, fontsize: float) -> tuple[float, float]:
    """Top and bottom of the ink of ``s`` about its baseline, in points, in the current font."""
    family = plt.rcParams["font.sans-serif"][0]
    path = TextPath((0, 0), s, size=fontsize, prop=FontProperties(family=family))
    ext = path.get_extents()
    return float(ext.y1), float(ext.y0)


def text_width_mm(s: str, fontsize: float, **font) -> float:
    """Width of ``s`` set in the current font, in mm: the unhinted advance widths a saved PDF places the
    glyphs at (matplotlib's text-to-path renderer; Agg's hinted extent at screen dpi is off by up to a mm)."""
    prop = FontProperties(size=fontsize, **font)
    w, _, _ = text_to_path.get_text_width_height_descent(s, prop, ismath=cbook.is_math_text(s))
    return w / 72 * 25.4


def fit_fontsize(s: str, fontsize: float, width_mm: float, **font) -> float:
    """``fontsize``, or the largest size below it, to 0.01 pt, at which ``s`` is at most ``width_mm`` wide in the
    current font (``text_width_mm``); never larger than ``fontsize``."""
    w = text_width_mm(s, fontsize, **font)
    if w <= width_mm:
        return fontsize
    size = np.floor(100 * fontsize * width_mm / w + 1e-9) / 100     # widths scale with the size
    while text_width_mm(s, size, **font) > width_mm:
        size = round(size - 0.01, 2)
    return float(size)


def place_text(fig, x_mm: float, y_mm: float, s: str, *, anchor: str = "center",
               fontsize: float, **kw):
    """``fig.text`` at a point in mm, anchored as a TikZ node with ``inner sep=0`` on the ink, not the line
    box: ``anchor`` is center, base or a compass point (north west, base east, ...)."""
    w, h = fig.get_size_inches() / MM
    top, bottom = _ink_extent(s, fontsize)
    parts = anchor.split()
    ha = "left" if "west" in parts else "right" if "east" in parts else "center"
    if "north" in parts:
        dy = -top
    elif "south" in parts:
        dy = -bottom
    elif "base" in parts:
        dy = 0.0
    else:
        dy = -(top + bottom) / 2
    t = fig.text(x_mm / w, (y_mm + dy / 72 * 25.4) / h, s, ha=ha, va="baseline",
                 fontsize=fontsize, **kw)
    return t


def _rect_mm(fig, rect) -> tuple[float, float, float, float]:
    """A figure-fraction rect [l, b, w, h] in mm."""
    w, h = fig.get_size_inches() / MM
    l, b, rw, rh = rect
    return l * w, b * h, rw * w, rh * h


def basin_markers(ax, data, *, s: float = BASIN_S):
    """The three recalibrated anchors, alpha (square), beta (triangle), gamma (star)."""
    out = []
    for (x, y), (mk, col, area) in zip(np.asarray(data["anchors"], float), BASINS):
        out.append(ax.scatter([x], [y], marker=mk, s=s * area, c=[col], edgecolors=INK,
                              linewidths=0.5, zorder=6))
    return out


def has_track(data, row: str) -> bool:
    """Whether the figdata carries a mean-CV track for ``row`` (the biased rows do)."""
    return f"track_t_{row}" in data.files


def draw_hexbin(ax, data, row: str, k: int, *, labels: bool = False,
                track: bool | None = None) -> PolyCollection:
    """One per-Ag CV cell: the density of ``row`` at time index ``k`` (empty hexagons not drawn), the basin
    anchors and, if ``track`` (default: when the row has one), the mean-CV track up to this time."""
    dens = np.asarray(data[f"hex_{row}_{k}"], float)
    keep = dens > 0
    coll = PolyCollection([hex_polygon(data)], offsets=hex_centres(data)[keep],
                          offset_transform=mtransforms.AffineDeltaTransform(ax.transData),
                          edgecolors="face", linewidths=HEX_EDGE_LW, cmap=HEX_CMAP,
                          norm=hex_norm(), rasterized=True)
    coll.set_array(dens[keep])
    coll.set_gid(f"hex_{row}_{k}")
    ax.add_collection(coll, autolim=False)
    t0 = row_times(data, row)[k]
    if track is None:
        track = has_track(data, row)
    if track:
        tt = np.asarray(data[f"track_t_{row}"], float)
        xy = np.asarray(data[f"track_xy_{row}"], float)[tt <= t0]
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], color=INK, lw=TRACK_LW, zorder=5,
                    gid=f"track_{row}_{k}")
            ax.plot(xy[-1, 0], xy[-1, 1], "o", ms=TRACK_MS, mfc="white", mec=INK,
                    mew=TRACK_MEW, zorder=7, gid=f"track_end_{row}_{k}")
    basin_markers(ax, data)
    x0, x1, y0, y1 = (float(v) for v in data["hex_extent"])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([0, 2, 4])
    ax.set_yticks([0, 4, 8])
    ax.tick_params(length=HEX_TICK_LEN, pad=HEX_TICK_PAD, top=False, right=False)
    if labels:
        ax.set_xlabel(r"$h_{i{,}\mathrm{\alpha}}$ [nats]", labelpad=1.0)
        ax.set_ylabel(r"$h_{i{,}\mathrm{\beta}}$ [nats]", labelpad=1.0)
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    for sp in ax.spines.values():                   # a closed box: all four spines
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    return coll


def draw_snapshot(ax, data, row: str, k: int) -> EllipseCollection:
    """The shown iodine of ``row`` at time index ``k``: one disc per atom, coloured by a-CNA class, far first,
    in an axes spanning exactly the committed window."""
    xy = np.asarray(data[f"snap_xy_{row}_{k}"], float)
    cls = np.asarray(data[f"snap_class_{row}_{k}"], int)
    win_w, win_h = (float(v) for v in data["snap_window_A"])
    radius, edge = float(data["snap_disc_radius_A"]), float(data["snap_disc_edge_A"])
    ax.set_xlim(-win_w / 2, win_w / 2)
    ax.set_ylim(-win_h / 2, win_h / 2)
    ax.set_axis_off()
    width_pt = ax.get_position().width * ax.figure.get_size_inches()[0] * 72
    d = 2 * (radius + edge / 2)
    coll = EllipseCollection(np.full(len(xy), d), np.full(len(xy), d), np.zeros(len(xy)),
                             units="xy", offsets=xy, offset_transform=ax.transData,
                             facecolors=[CLASS_COLOURS[c] for c in cls],
                             edgecolors=DISC_EDGE, linewidths=edge * width_pt / win_w)
    coll.set_gid(f"snap_{row}_{k}")
    ax.add_collection(coll)
    return coll


def draw_letters(fig, ax, data, row: str, k: int, *, fontsize: float = FS_LETTERS) -> list:
    """The stacking letters of a snapshot, one per lettered layer, right-aligned ``LETTER_GAP_MM`` left of it."""
    letters = str(data[f"snap_layers_{row}_{k}"])
    ys = np.asarray(data[f"snap_layer_y_{row}_{k}"], float)
    if not letters:
        return []
    x, y, _, h = _rect_mm(fig, ax.get_position().bounds)
    win_h = float(data["snap_window_A"][1])
    out = []
    for letter, ya in zip(letters, ys):
        t = place_text(fig, x - LETTER_GAP_MM, y + h / 2 + ya * h / win_h, letter,
                       anchor="east", fontsize=fontsize)
        t.set_gid(f"letters_{row}_{k}")
        out.append(t)
    return out


def draw_row(fig, axes_spec: Mapping[str, Sequence[float]], data, row: str, *,
             labels: Sequence[str] | None = None, hex_labels: bool = False,
             track: bool | None = None, fontsize: float = 9.0) -> None:
    """One row: per time index k, the snapshot in ``axes_spec["snap_<k>"]`` with its letters and time label,
    and the CV cell in ``axes_spec["hex_<k>"]`` (figure-fraction rects). ``labels`` replaces "<t> ps"."""
    times = row_times(data, row)
    for k, t in enumerate(times):
        snap = fig.add_axes(axes_spec[f"snap_{k}"])
        draw_snapshot(snap, data, row, k)
        draw_letters(fig, snap, data, row, k)
        x, y, w, _ = _rect_mm(fig, axes_spec[f"snap_{k}"])
        text = labels[k] if labels is not None else f"{t:g} ps"
        place_text(fig, x + w / 2, y - LABEL_GAP_MM, text, anchor="north",
                   fontsize=fontsize).set_gid(f"label_{row}_{k}")
        if f"hex_{k}" in axes_spec:
            ax = fig.add_axes(axes_spec[f"hex_{k}"])
            draw_hexbin(ax, data, row, k, labels=hex_labels, track=track)


def draw_colorbar(fig, rect, *, extendfrac: float = 0.06):
    """The shared hexbin scale, vertical, in ``rect`` (figure fractions)."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=hex_norm(), cmap=HEX_CMAP), cax=cax,
                      extend="max", extendfrac=extendfrac)
    cb.outline.set_linewidth(0.5)
    cb.set_ticks(list(HEX_TICKS))
    cb.set_ticklabels([f"{v:g}" for v in HEX_TICKS])
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=TICK_LEN, width=0.5, pad=1.2)
    return cb


def draw_strip(ax, data, row: str, *, label: str | None = None,
               xlim: tuple[float, float] = (0, 1000)) -> None:
    """The iodine a-CNA fractions of ``row`` against time: stacked pale fills of bcc, hcp and fcc, each with
    a line on its upper edge where it holds at least ``STRIP_LINE_MIN`` %."""
    t = np.asarray(data[f"strip_t_{row}"], float)
    sm = strip_percent(data, row)
    poly = ax.stackplot(t, sm[:, 0], sm[:, 1], sm[:, 2],
                        colors=[lighten(c) for c in CLASS_COLOURS[:3]], lw=0)
    for p, name in zip(poly, ("bcc", "hcp", "fcc")):
        p.set_gid(f"strip_fill_{row}_{name}")
    cum = np.zeros(len(t))
    for j, (name, col) in enumerate(zip(("bcc", "hcp", "fcc"), CLASS_COLOURS)):
        cum = cum + sm[:, j]
        e = cum.copy()
        e[sm[:, j] < STRIP_LINE_MIN] = np.nan
        ax.plot(t, e, color=col, lw=STRIP_LW, solid_capstyle="round",
                gid=f"strip_{row}_{name}")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 100])
    ax.set_xticks([0, 500, 1000])
    ax.tick_params(length=TICK_LEN, pad=1.5, top=False, right=False)
    if label:
        ax.text(0.0, 1.06, label, transform=ax.transAxes, ha="left", va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
