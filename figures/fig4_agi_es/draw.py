"""Fig. 4 (fig:agi_es): entropy-driven transitions of AgI at 380 K, biasing h_alpha from the alpha phase into beta, gamma and stacking-disordered AgI."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import paperstyle as ps  # noqa: E402
import es_blocks as eb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import (FancyBboxPatch, Circle, PathPatch,  # noqa: E402
                                Polygon, RegularPolygon)
from matplotlib.path import Path as MPath  # noqa: E402

FIGDATA = HERE / "figdata"
OUT = HERE.parent / "out" / HERE.name
REFERENCE = {"fig4_agi_es.pdf": "Fig4_AgI.pdf"}
INK = eb.INK

#: The page, in pt (the published PDF's MediaBox), and in mm.
PAGE_PT = (510.24, 297.5)
W_MM, H_MM = (v / 72 * 25.4 for v in PAGE_PT)
#: TikZ y of the page's top edge (highest node 2.5 mm, border 0.6 mm); every y below is TikZ's, the page's is y + Y0.
Y_TOP = 3.1
Y0 = H_MM - Y_TOP
#: Column 2 (panel c) is shifted 58 mm right; its alpha row 5 mm up.
X_C, Y_ALPHA = 58.0, 5.0

FS, FS_LETTER = 9.0, 10.0
#: A TeX point (TikZ's pt), in mm; matplotlib's pt is 1/72 in.
TEX_PT = 25.4 / 72.27
LW_LINE = 0.5 * 72 / 72.27     # matplotlib pt: trunk, arrows (TikZ line width=0.5pt)
#: The tips, mm: TikZ's Stealth[length=4pt], whose default width and inset are 0.75 and 0.325 of the
#: length (PGF 3.1.12, pgflibraryarrows.meta.code.tex: width' = +0pt .75, inset' = +0pt 0.325);
#: arrows.meta fills and strokes the tip with the path's line width (``_stealth``).
ARROW_LEN = 4.0 * TEX_PT
ARROW_W, ARROW_INSET = 0.75 * ARROW_LEN, 0.325 * ARROW_LEN
#: TikZ's default outer sep (0.2 pt): an anchor, so an arrow's end, sits this far outside a node's fill.
#: The picture's bounding box starts at the schematic's corner, which is this far inside its anchor, so
#: on the page an anchor point lands this far left of and above its TikZ value (the published content
#: stream: the trunk at x = 175.549 pt, 62 mm less 0.2 pt), while a node placed by its north west
#: corner, as every snapshot is, lands where its TikZ coordinates say.
OUTER_SEP = 0.2 * TEX_PT
#: Snapshot width (mm); its height follows the committed window's aspect.
SNAP_W = 16.0
#: Panel c, TikZ mm local to column 2: snapshot and hexbin columns, trunk x, branch-row tops, boxes, hexbin side.
X_SNAP = (46.0, 88.6)
X_HEX = (63.0, 106.8)
X_TRUNK = 4.0
BRANCH_TOP = {"beta": -32.0, "gamma": -56.5, "sd": -81.0}
BOX_W, BOX_H, BOX_R, BOX_DX = 35.5, 9.0, 1.0, 3.0
#: The boxes' inner xsep (mm): a label wider than BOX_W less twice this is set smaller (``_box_label``).
BOX_PAD = 1.0
HEX = 15.0
#: Box tints: the phase colour, 14 % on white; the sd box shades from the hcp tint to 16 % of the fcc colour.
BOX_COLOUR = {"start": eb.C_ALPHA, "beta": eb.C_HCP, "gamma": eb.C_CUBIC}
BOX_TEXT = {"start": r"start: $\mathrm{\alpha}$-AgI", "beta": r"$\mathrm{\beta}$-AgI",
            "gamma": r"$\mathrm{\gamma}$-AgI", "sd": "stacking-disordered AgI"}
#: Panel b: the strips' page (50.2 mm wide, its top at TikZ y -60.705) and its layout in inches.
STRIP_TOP = -60.705
STRIP_W_IN = 50.2 * eb.MM
STRIP_ROW, STRIP_GAP, STRIP_BM, STRIP_LM, STRIP_RM = 0.26, 0.19, 0.29, 0.43, 0.012
STRIP_LABEL = {"beta": r"$\mathrm{\beta}$-AgI", "gamma": r"$\mathrm{\gamma}$-AgI",
               "sd": "stacking-disordered AgI"}
#: The schematic of panel a: its top-left corner at TikZ (0, 2.5) mm.
SCHEMATIC = FIGDATA / "schematic.pdf"
SCHEMATIC_AT = (0.0, 2.5)
#: What draw() says when pypdf, which places the schematic, is not installed.
PYPDF_MISSING = ('fig4_agi_es needs pypdf (>= 3.7) to place its schematic: '
                 'pip install -e ".[figures]"')


def figdata():
    """The committed arrays (``fig4_agi_es.npz``), loaded into memory."""
    with np.load(FIGDATA / "fig4_agi_es.npz") as z:
        return {k: z[k] for k in z.files}


class _Data(dict):
    """The arrays with the ``files`` attribute of an ``NpzFile``, for es_blocks."""
    @property
    def files(self):
        return list(self)


def _rect(x0: float, y_top: float, w: float, h: float) -> list[float]:
    """A figure-fraction rect from a TikZ (x, y of the top edge) and a size, in mm."""
    return [x0 / W_MM, (y_top - h + Y0) / H_MM, w / W_MM, h / H_MM]


def _xy(x: float, y: float) -> tuple[float, float]:
    """A TikZ point (mm) on the page (mm from the lower left)."""
    return x, y + Y0


def _snap_h(data) -> float:
    win_w, win_h = (float(v) for v in data["snap_window_A"])
    return SNAP_W * win_h / win_w


def _miter_outline(poly, d: float) -> np.ndarray:
    """What a closed polygon covers when filled and stroked ``2 d`` wide with miter joins: its sides moved
    ``d`` outward, each corner where two neighbours meet."""
    p = np.asarray(poly, float)
    turn = np.sign(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    t = np.roll(p, -1, axis=0) - p
    t /= np.linalg.norm(t, axis=1)[:, None]
    q = p + d * turn * np.stack([t[:, 1], -t[:, 0]], 1)        # each side's start, moved out
    out = []
    for i in range(len(p)):
        (a, ta), (b, tb) = (q[i - 1], t[i - 1]), (q[i], t[i])
        s = np.linalg.solve(np.array([ta, -tb]).T, b - a)
        out.append(a + s[0] * ta)
    return np.array(out)


def _stealth(length: float = ARROW_LEN, width: float = ARROW_W, inset: float = ARROW_INSET,
             lw: float = LW_LINE * 25.4 / 72) -> tuple[np.ndarray, float]:
    """TikZ's Stealth tip as arrows.meta draws it (its setup and drawing code, PGF 3.1.12): the outline it
    fills and strokes ``lw`` wide, pulled in by the miters so the stroke ends near the hull, and where it
    ends the line. In the tip's frame, mm: x along the path, 0 at the path's end. Returns the area the
    filled and stroked outline covers (point, back corner, inset point, back corner) and the line's end."""
    lw = min(lw, 0.25 * (length - inset))                    # the cap on the line width
    front = 0.5 * lw * np.hypot(1, 2 * length / width)       # front miter
    a_tip, a_in = np.arctan2(length, width / 2), np.arctan2(inset, width / 2)
    half = (a_tip - a_in) / 2
    miter = 0.5 * lw / np.tan(half)
    back, top = miter * np.sin(a_in + half), miter * np.cos(a_in + half)
    in_miter = 0.5 * lw * np.hypot(1, 2 * inset / width)
    outline = [(length - front, 0.0), (back, width / 2 - top), (inset + in_miter, 0.0),
               (back, top - width / 2)]
    tip = _miter_outline(outline, lw / 2) - [length, 0.0]
    return tip, inset + in_miter - 0.25 * lw - length


def _arrow(canvas, path_xy) -> tuple[PathPatch, Polygon]:
    """A TikZ ``-{Stealth[length=4pt]}`` path through the TikZ anchors ``path_xy`` (mm), each placed as an
    anchor lands on the page (``OUTER_SEP``). The tip is drawn as the area it covers, a filled polygon
    without a stroke, its point at the path's end; the line ends inside it, where arrows.meta ends it."""
    p = np.array([_xy(x - OUTER_SEP, y + OUTER_SEP) for x, y in path_xy])
    u = p[-1] - p[-2]
    u /= np.linalg.norm(u)
    tip, line_end = _stealth()
    frame = np.array([u, [-u[1], u[0]]])
    head = Polygon(p[-1] + tip @ frame, closed=True, fc=INK, ec="none", lw=0, gid="arrow_tip")
    verts = np.concatenate([p[:-1], [p[-1] + line_end * u]])
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1)
    line = PathPatch(MPath(verts, codes), fill=False, ec=INK, lw=LW_LINE, capstyle="butt",
                     joinstyle="miter", gid="arrow_line")
    canvas.add_patch(line)
    canvas.add_patch(head)
    return line, head


def _box_label(fig, key: str, x0: float, y_mid: float):
    """The box's text, centred; set smaller, never larger, if wider than the box less its inner xsep in
    the font in use (Arial's widest, "stacking-disordered AgI", is 33.2 mm of 33.5 on the published page)."""
    size = eb.fit_fontsize(BOX_TEXT[key], FS, BOX_W - 2 * BOX_PAD)
    t = eb.place_text(fig, *_xy(x0 + BOX_W / 2, y_mid), BOX_TEXT[key], anchor="center",
                      fontsize=size)
    t.set_gid(f"box_{key}")
    return t



def _box(canvas, key: str, x0: float, y_mid: float) -> None:
    """A borderless tinted box (TikZ ``fill=bc!14``, rounded 1 mm), its text centred."""
    xy = _xy(x0, y_mid - BOX_H / 2)
    style = f"round,pad=0,rounding_size={BOX_R}"
    if key == "sd":
        patch = FancyBboxPatch(xy, BOX_W, BOX_H, boxstyle=style, fc="none", ec="none")
        canvas.add_patch(patch)
        left, right = (np.array(eb.lighten(c, f)) for c, f in ((eb.C_HCP, 0.86),
                                                                 (eb.C_CUBIC, 0.84)))
        ramp = np.linspace(0, 1, 256)[None, :, None]
        img = canvas.imshow(left * (1 - ramp) + right * ramp, aspect="auto",
                            extent=(xy[0], xy[0] + BOX_W, xy[1], xy[1] + BOX_H),
                            interpolation="bilinear", zorder=0.5)
        img.set_clip_path(patch)
    else:
        canvas.add_patch(FancyBboxPatch(xy, BOX_W, BOX_H, boxstyle=style, ec="none",
                                        fc=eb.lighten(BOX_COLOUR[key], 0.86), zorder=0.5))


def _key(fig, canvas) -> None:
    """The two-column key of panel c: the disc colours, and the basin markers."""
    lx, lxb, ly, pitch = X_C + 90.2, X_C + 106.8, -11.4 + Y_ALPHA, 3.9
    discs = (("bcc I ($\\mathrm{\\alpha}$)", eb.C_ALPHA), ("hcp I ($\\mathrm{\\beta}$)", eb.C_HCP),
             ("fcc I ($\\mathrm{\\gamma}$)", eb.C_CUBIC), ("other", eb.C_OTHER))
    for i, (text, col) in enumerate(discs):
        y = ly - i * pitch
        canvas.add_patch(Circle(_xy(lx, y), 1.0, fc=col, ec=INK, lw=0.3))
        eb.place_text(fig, *_xy(lx + 2.0, y), text, anchor="west", fontsize=FS)
    # TikZ regular polygon / star: "minimum size" is the circumscribed circle's diameter
    for i, (text, col) in enumerate(((r"$\mathrm{\alpha}$ basin", eb.C_ALPHA),
                                     (r"$\mathrm{\beta}$ basin", eb.C_HCP),
                                     (r"$\mathrm{\gamma}$ basin", eb.C_CUBIC))):
        x, y = _xy(lxb, ly - i * pitch)
        if i == 0:
            p = RegularPolygon((x, y), 4, radius=1.1, orientation=np.pi / 4)
        elif i == 1:
            p = RegularPolygon((x, y), 3, radius=1.3)
        else:
            r_out = 1.4
            r_in = r_out / 2.3
            ang = np.pi / 2 + np.arange(10) * np.pi / 5
            rad = np.where(np.arange(10) % 2 == 0, r_out, r_in)
            p = Polygon(np.stack([x + rad * np.cos(ang), y + rad * np.sin(ang)], 1))
        p.set(fc=col, ec=INK, lw=0.3)
        canvas.add_patch(p)
        eb.place_text(fig, *_xy(lxb + 2.0, ly - i * pitch), text, anchor="west",
                      fontsize=FS)


def _panel_c(fig, canvas, data) -> None:
    sh = _snap_h(data)
    # the alpha start: box, unbiased snapshot, its labelled cell, scale, key
    top_a = -10.0 + Y_ALPHA
    _box(canvas, "start", X_C, -17.22 + Y_ALPHA)
    eb.draw_row(fig, {"snap_0": _rect(X_C + 37.0, top_a, SNAP_W, sh),
                      "hex_0": _rect(X_C + 63.0, top_a, HEX, HEX)},
                data, "start", labels=["unbiased"], hex_labels=True, track=False,
                fontsize=FS)          # the unbiased start: no mean-CV track
    eb.place_text(fig, *_xy(X_C + 37.0 + SNAP_W / 2, top_a + 1.0), "I sublattice",
                  anchor="south", fontsize=FS)
    eb.draw_colorbar(fig, _rect(X_C + 79.6, top_a, 2.0, HEX))
    _key(fig, canvas)
    # the three branches
    for row, top in BRANCH_TOP.items():
        y_mid = top - 7.22
        eb.draw_row(fig, {"snap_0": _rect(X_C + X_SNAP[0], top, SNAP_W, sh),
                          "hex_0": _rect(X_C + X_HEX[0], top, HEX, HEX),
                          "snap_1": _rect(X_C + X_SNAP[1], top, SNAP_W, sh),
                          "hex_1": _rect(X_C + X_HEX[1], top, HEX, HEX)},
                    data, row, track=True, fontsize=FS)
        x_box = X_C + X_TRUNK + BOX_DX
        _box(canvas, row, x_box, y_mid)
        _box_label(fig, row, x_box, y_mid)
        # TikZ anchors: the box's east (its west anchor at x_box, 35.5 mm of fill between two outer
        # seps) to the snapshot's west (its north west anchor at the row top)
        _arrow(canvas, [(x_box + BOX_W + 2 * OUTER_SEP, y_mid),
                        (X_C + X_SNAP[0], top - OUTER_SEP - sh / 2)])
        if row != "sd":
            _arrow(canvas, [(X_C + X_TRUNK, y_mid), (x_box, y_mid)])
    _box_label(fig, "start", X_C, -17.22 + Y_ALPHA)
    # one trunk from under the start box (its south anchor), a right-angle elbow into the last branch
    y_last = BRANCH_TOP["sd"] - 7.22
    _arrow(canvas, [(X_C + X_TRUNK, -17.22 + Y_ALPHA - BOX_H / 2 - OUTER_SEP),
                    (X_C + X_TRUNK, y_last), (X_C + X_TRUNK + BOX_DX, y_last)])


def _panel_b(fig, data) -> None:
    w_ax = STRIP_W_IN - STRIP_LM - STRIP_RM
    y_page_in = (STRIP_TOP + Y0) * eb.MM          # the strips' page top, in inches
    h_page_in = STRIP_BM + 3 * STRIP_ROW + 2 * STRIP_GAP + 0.17
    bottom_in = y_page_in - h_page_in
    W_IN, H_IN = (v / 72 for v in PAGE_PT)
    ax = None
    for i, row in enumerate(("beta", "gamma", "sd")):
        y0 = bottom_in + STRIP_BM + (2 - i) * (STRIP_ROW + STRIP_GAP)
        ax = fig.add_axes([STRIP_LM / W_IN, y0 / H_IN, w_ax / W_IN, STRIP_ROW / H_IN])
        eb.draw_strip(ax, data, row, label=STRIP_LABEL[row])
        if i < 2:
            ax.set_xticklabels([])
    ax.set_xlabel(r"$t$ [ps]", labelpad=1.5)
    ticks = ax.xaxis.get_major_ticks()
    ticks[0].label1.set_horizontalalignment("left")
    ticks[-1].label1.set_horizontalalignment("right")
    fig.text(0.085 / W_IN, (bottom_in + STRIP_BM + 1.5 * STRIP_ROW + STRIP_GAP) / H_IN,
             "I atoms [%]", rotation=90, ha="center", va="center", fontsize=FS)


def figure():
    """The page, 510.24 x 297.5 pt, without panel a (``draw`` places the schematic)."""
    ps.use_arial(FS, extra={"xtick.major.size": eb.TICK_LEN,
                            "ytick.major.size": eb.TICK_LEN,
                            "lines.linewidth": 1.0, "axes.titlesize": FS})
    data = _Data(figdata())
    fig = plt.figure(figsize=(PAGE_PT[0] / 72, PAGE_PT[1] / 72))
    fig.patch.set_alpha(0.0)
    # a canvas in page millimetres for the boxes, arrows and key (under everything)
    canvas = fig.add_axes([0, 0, 1, 1], zorder=-1)
    canvas.set_xlim(0, W_MM)
    canvas.set_ylim(0, H_MM)
    canvas.set_axis_off()
    canvas.set_gid("canvas")
    _panel_b(fig, data)
    _panel_c(fig, canvas, data)
    for letter, (x, y) in (("a", (0.0, 2.5)), ("b", (0.0, STRIP_TOP)),
                           ("c", (X_C - 4.5, 2.5))):
        eb.place_text(fig, *_xy(x, y), letter, anchor="north west", fontsize=FS_LETTER,
                      fontweight="bold")
    return fig


def _pypdf():
    """pypdf's reader, writer and transformation, or a one-line error naming the extra."""
    try:
        from pypdf import PdfReader, PdfWriter, Transformation
    except ImportError:
        raise ImportError(PYPDF_MISSING) from None
    return PdfReader, PdfWriter, Transformation


def _place_schematic(page_pdf: bytes, target: Path) -> None:
    """Put the schematic under the drawn page, its top-left corner at ``SCHEMATIC_AT``."""
    PdfReader, PdfWriter, Transformation = _pypdf()
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(page_pdf)))
    page = writer.pages[0]
    schematic = PdfReader(SCHEMATIC).pages[0]
    box = schematic.mediabox
    x_pt = SCHEMATIC_AT[0] / 25.4 * 72 - float(box.left)
    y_pt = (SCHEMATIC_AT[1] + Y0) / 25.4 * 72 - float(box.top)
    page.merge_transformed_page(schematic, Transformation().translate(x_pt, y_pt),
                                over=False)
    with open(target, "wb") as fh:
        writer.write(fh)


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/fig4_agi_es/``)."""
    _pypdf()                                       # before drawing: fail fast, and say why
    target = (Path(out) if out is not None else OUT) / "fig4_agi_es.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with ps.figure_style():
        fig = figure()
        fig.savefig(buf, format="pdf", bbox_inches=None, pad_inches=0.0, dpi=1200,
                    facecolor="none", metadata={"CreationDate": None})   # same bytes each run
        plt.close(fig)
    _place_schematic(buf.getvalue(), target)
    return [target]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
