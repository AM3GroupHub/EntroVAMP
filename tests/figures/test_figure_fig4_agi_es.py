"""figures/fig4_agi_es: the paper's Fig. 4 (fig:agi_es), drawn from its committed arrays.

Bare clone only (``test_committed_*``): the page is the published one's size, carries
the committed schematic as panel a, prints nothing below 7 pt but the 6 pt stacking
letters the published page has, and every drawn mark is the committed array it claims
to be (each artist checked against arithmetic done here, not by the drawing's own
helpers); and the committed arrays still say what the research records say.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
FIGDIR = FIGURES / "fig4_agi_es"
NPZ = FIGDIR / "figdata" / "fig4_agi_es.npz"
SCHEMATIC_SHA256 = "a0b85fd86a67b7e62c38e641ac3b4453c920213ef07c7762c9d16632b6c282ca"
#: The published Fig4_AgI.pdf's MediaBox, pt (pdfinfo).
PAGE_PT = (510.24, 297.5)
ROWS = ("start", "beta", "gamma", "sd")
CLASS_COLOURS = ("#7D58BB", "#39B8A5", "#EBA600", "#D9D9D6")


def _load():
    spec = importlib.util.spec_from_file_location("figure_fig4_agi_es", FIGDIR / "draw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F4 = _load()


@pytest.fixture(scope="module")
def drawn():
    """The page as draw() builds it (inside figure_style, then everything put back)."""
    sys.path.insert(0, str(FIGURES / "common"))
    import paperstyle as ps
    with ps.figure_style():
        fig = F4.figure()
        fig.canvas.draw()
        yield fig
    matplotlib.pyplot.close(fig)


@pytest.fixture(scope="module")
def data():
    with np.load(NPZ) as z:
        return {k: z[k] for k in z.files}


def _all_gid(fig, gid):
    return fig.findobj(lambda a: a.get_gid() == gid)


def _by_gid(fig, gid):
    found = _all_gid(fig, gid)
    assert found, f"nothing drawn with gid {gid!r}"
    return found


def _times(data, row):
    return [t for t in data["row_times_ps"][ROWS.index(row)] if np.isfinite(t)]


def test_committed_page_is_510_24_by_297_5_pt(tmp_path):
    """One page at the published MediaBox, with panel a, the committed schematic, under it."""
    from paperstyle import figures_extra   # figures/common/, on the path once a draw.py loads
    PdfReader = figures_extra("pypdf", "this test").PdfReader

    (pdf,) = F4.draw(tmp_path)
    reader = PdfReader(pdf)
    assert len(reader.pages) == 1
    box = reader.pages[0].mediabox
    assert (round(float(box.width), 2), round(float(box.height), 2)) == PAGE_PT
    text = reader.pages[0].extract_text()
    for words in ("EntroVAMP", "(superionic)", "(hexagonal)", "I sublattice", "unbiased"):
        assert words in text, words
    # panel a is the schematic as committed, byte for byte the published build
    sha = hashlib.sha256((FIGDIR / "figdata" / "schematic.pdf").read_bytes()).hexdigest()
    assert sha == SCHEMATIC_SHA256


#: sha256 of the committed arrays. A legitimate change of the arrays updates the pin.
ARRAYS_SHA256 = {
    "fig4_agi_es.npz": "788aca6f760722b99c1fe24eaaaaa251104c42ec63f2c1604f18182dbbfcab8d",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte."""
    for name, sha in ARRAYS_SHA256.items():
        got = hashlib.sha256((FIGDIR / "figdata" / name).read_bytes()).hexdigest()
        assert got == sha, name


def test_committed_without_pypdf_draw_says_which_extra(tmp_path, monkeypatch):
    """pypdf places panel a; without it draw() stops before drawing, in one line naming
    the extra that installs it, which pyproject.toml declares."""
    import tomllib

    monkeypatch.setitem(sys.modules, "pypdf", None)          # import pypdf now fails
    with pytest.raises(ImportError) as err:
        F4.draw(tmp_path)
    msg = str(err.value)
    assert "\n" not in msg and "pypdf" in msg and '".[figures]"' in msg
    assert list(tmp_path.iterdir()) == []
    extra = tomllib.loads((REPO / "pyproject.toml").read_text())["project"][
        "optional-dependencies"]["figures"]
    assert "pypdf>=3.7" in extra and ">= 3.7" in msg


def test_committed_no_font_below_7_pt(drawn):
    """Every text of the page is at least 7 pt, except the stacking letters, which are
    6 pt as on the published page (make_letters.py): 7 pt capitals are 1.77 mm tall on
    a 1.76 mm layer pitch and would touch."""
    texts = [t for t in drawn.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip()]
    assert len(texts) > 40
    letters = [t for t in texts if str(t.get_gid()).startswith("letters_")]
    assert len(letters) == 24                     # 8 layers x 3 products
    assert {t.get_fontsize() for t in letters} == {6.0}
    small = [(t.get_text(), t.get_fontsize()) for t in texts
             if t not in letters and t.get_fontsize() < 7.0]
    assert not small, small


def _lattice(data):
    """The hexagon centres, from the committed edges, in matplotlib's hexbin order."""
    xe, ye = data["hex_x_edges"], data["hex_y_edges"]
    sx, sy = xe[1] - xe[0], ye[1] - ye[0]
    first = [(x, y) for x in xe for y in ye]
    second = [(x + sx / 2, y + sy / 2) for x in xe[:-1] for y in ye[:-1]]
    return np.array(first + second)


def _has_run(vertices, xy) -> bool:
    """Whether ``xy`` appears in ``vertices`` as one contiguous run, either way round."""
    v = np.asarray(vertices, float)
    for seq in (xy, xy[::-1]):
        starts = np.where(np.all(np.isclose(v, seq[0], rtol=0, atol=1e-9), 1))[0]
        for s in starts:
            if s + len(seq) <= len(v) and np.allclose(v[s:s + len(seq)], seq, rtol=0,
                                                      atol=1e-9):
                return True
    return False


def _running_mean_3(x):
    x = np.asarray(x, float)
    p = np.concatenate([x[:1], x, x[-1:]])
    return (p[:-2] + p[1:-1] + p[2:]) / 3


def test_committed_each_panel_draws_the_figdata_arrays(drawn, data):
    """Each drawn mark is the committed array: the hexagons and their densities, the
    tracks up to each cell's time, the basin anchors, the iodine discs and their
    classes, the stacking letters, and panel b's 100 x 3-point running mean."""
    centres = _lattice(data)
    for row in ROWS:
        for k, t in enumerate(_times(data, row)):
            # the per-Ag CV cell: the committed density on its hexagons, empty ones not drawn
            (hexes,) = _by_gid(drawn, f"hex_{row}_{k}")
            dens = data[f"hex_{row}_{k}"]
            np.testing.assert_array_equal(hexes.get_array(), dens[dens > 0])
            np.testing.assert_allclose(hexes.get_offsets(), centres[dens > 0], rtol=0,
                                       atol=1e-12)
            assert (hexes.norm.vmin, hexes.norm.vmax) == (0.2, 50.0)
            ax = hexes.axes
            anchors = np.concatenate([c.get_offsets() for c in ax.collections
                                      if c is not hexes])
            np.testing.assert_array_equal(anchors, data["anchors"])
            # the mean-CV track, up to this cell's time and no further; none for the start
            if row == "start":
                assert not _all_gid(drawn, f"track_{row}_{k}")
            else:
                (line,) = _by_gid(drawn, f"track_{row}_{k}")
                tt = data[f"track_t_{row}"]
                np.testing.assert_array_equal(line.get_xydata(),
                                              data[f"track_xy_{row}"][tt <= t])
                assert 0 < len(line.get_xydata()) < len(tt)
            # the snapshot: one disc per shown iodine, in the committed draw order
            (discs,) = _by_gid(drawn, f"snap_{row}_{k}")
            np.testing.assert_array_equal(discs.get_offsets(), data[f"snap_xy_{row}_{k}"])
            want = matplotlib.colors.to_rgba_array(
                [CLASS_COLOURS[c] for c in data[f"snap_class_{row}_{k}"]])
            np.testing.assert_array_equal(discs.get_facecolors(), want)
            assert discs.axes.get_xlim() == pytest.approx(
                (-data["snap_window_A"][0] / 2, data["snap_window_A"][0] / 2))
            # the letters of a product, top down, each on its layer's row
            letters = _all_gid(drawn, f"letters_{row}_{k}")
            assert "".join(t.get_text() for t in letters) == str(data[f"snap_layers_{row}_{k}"])
            if letters:
                ys = [t.get_position()[1] for t in letters]
                lay = data[f"snap_layer_y_{row}_{k}"]
                # spaced on the page as the layers in the crystal: a linear map, up to the
                # baseline shift of each glyph's ink (0.3 pt; C overshoots its baseline)
                fit = np.polyval(np.polyfit(lay, ys, 1), lay)
                assert np.polyfit(lay, ys, 1)[0] > 0
                np.testing.assert_allclose(ys, fit, rtol=0, atol=0.3 / PAGE_PT[1])
            (label,) = _by_gid(drawn, f"label_{row}_{k}")
            assert label.get_text() == ("unbiased" if row == "start" else f"{t:g} ps")
    # panel b: drawn = 100 x the 3-point running mean of the raw committed fractions
    for row in ROWS[1:]:
        t = data[f"strip_t_{row}"]
        sm = np.stack([100 * _running_mean_3(data[f"strip_frac_{row}"][:, j])
                       for j in range(3)], 1)
        cum = np.cumsum(sm, 1)
        for j, name in enumerate(("bcc", "hcp", "fcc")):
            (line,) = _by_gid(drawn, f"strip_{row}_{name}")
            want = np.where(sm[:, j] < 3.0, np.nan, cum[:, j])
            np.testing.assert_array_equal(line.get_xdata(), t)
            np.testing.assert_allclose(line.get_ydata(), want, rtol=0, atol=1e-12)
        # the pale fills are the same smoothed fractions: each class's polygon runs
        # along its stacked upper edge
        for j, name in enumerate(("bcc", "hcp", "fcc")):
            (fill,) = _by_gid(drawn, f"strip_fill_{row}_{name}")
            assert _has_run(fill.get_paths()[0].vertices, np.stack([t, cum[:, j]], 1)), name
        # and the drawn values are not the raw ones: the smoothing is applied once
        raw = 100 * data[f"strip_frac_{row}"][:, 0]
        assert not np.allclose(sm[:, 0], raw)


def test_committed_figdata_numbers_are_the_records(data):
    """The committed arrays say what the research records say: every hexbin holds the
    256 Ag of a frame; the product units are h, c and ccchchhh; the start's mean CV over
    its +-2 ps hexbin is (0.14, 7.20) nats (the research README's 7.19 is the older
    20 ps window); the basin fractions are tree_halpha_final/README.md's."""
    assert list(data["rows"]) == list(ROWS)
    assert list(data["row_run"]) == ["agi380_alpha_s1", "es380_agi_halpha_s20",
                                     "es380_agi_halpha_s2", "es380_agi_halpha_s18"]
    assert list(data["row_product"]) == ["alpha", "beta", "gamma", "sd"]
    n = 0
    for row in ROWS:
        for k, _t in enumerate(_times(data, row)):
            assert data[f"hex_{row}_{k}"].sum() == pytest.approx(256.0, abs=1e-9)
            assert int(data[f"hex_nframes_{row}_{k}"]) == 5
            assert data[f"snap_counts_{row}_{k}"].sum() == 256
            n += 1
    assert n == 7
    assert str(data["snap_unit_beta_1"]) == "h"
    assert str(data["snap_unit_gamma_1"]) == "c"
    assert str(data["snap_unit_sd_1"]) == "ccchchhh"
    assert [str(data[f"snap_layers_{r}_1"]) for r in ("beta", "gamma", "sd")] == [
        "BABABABA", "BACBACBA", "ABABACBA"]
    assert np.round(data["hex_mean_start_0"], 2).tolist() == [0.14, 7.20]
    readme = {("beta", 0): (0.60, 0.21, 0.19), ("beta", 1): (0.04, 0.92, 0.05),
              ("gamma", 0): (0.56, 0.03, 0.40), ("gamma", 1): (0.06, 0.11, 0.83),
              ("sd", 0): (0.72, 0.05, 0.22), ("sd", 1): (0.06, 0.55, 0.39)}
    for (row, k), want in readme.items():
        assert tuple(np.round(data[f"basin_frac_{row}_{k}"], 2)) == want, (row, k)
    np.testing.assert_array_equal(data["basin_frac_start_0"], [1.0, 0.0, 0.0])


# ---- panel c's arrows and box labels (shared with ed2_agi_es_latent, which imports this layout)

MM_PT = 72 / 25.4
#: The published page's arrow tips, pt of 1/72 in, read from Fig4_AgI.pdf's content stream
#: (identical in EDFig2_AgI_ES_latent.pdf), 2026-11-30: each tip is a closed path filled and
#: stroked 0.498 pt wide with miter joins; what it covers (the outline moved out by half the
#: line width) is 4.021 pt from point to back corners, 3.042 pt between them, its concave
#: point 1.335 pt in front of them. Points: the trunk's three ends, then the three
#: box-to-snapshot arrows.
PAPER_TIP = {"L": 4.021, "W": 3.042, "inset": 1.335}
PAPER_POINTS = [(184.048, 177.741), (184.048, 108.292), (184.048, 38.844),
                (294.599, 177.555), (294.599, 108.106), (294.599, 38.657)]
#: and the lines, (start, end) of each; the elbow's corner is at (175.549, 38.844)
PAPER_LINES = [((175.549, 241.321), (181.568, 38.844)), ((175.549, 177.741), (181.568, 177.741)),
               ((175.549, 108.292), (181.568, 108.292)), ((285.081, 177.741), (292.120, 177.603)),
               ((285.081, 108.292), (292.120, 108.154)), ((285.081, 38.844), (292.120, 38.706))]


def _tip_geometry(poly, u):
    """Point, length, width and inset (pt) of a 4-vertex tip whose axis is ``u``."""
    v = np.array([-u[1], u[0]])
    along, across = poly @ u, poly @ v
    point = int(np.argmax(along))
    rest = [i for i in range(4) if i != point]
    backs = sorted(rest, key=lambda i: -abs(across[i] - across[point]))[:2]
    (notch,) = [i for i in rest if i not in backs]
    back = along[backs].mean()
    return (poly[point], along[point] - back, abs(across[backs[0]] - across[backs[1]]),
            along[notch] - back)


def _arrows(fig):
    """(line, its vertices in pt, its last direction, tip, the tip's corners in pt) per arrow."""
    tips = _all_gid(fig, "arrow_tip")
    out = []
    for line in _all_gid(fig, "arrow_line"):
        verts = line.get_path().vertices * MM_PT
        u = (verts[-1] - verts[-2]) / np.linalg.norm(verts[-1] - verts[-2])
        tip = min(tips, key=lambda t: np.linalg.norm(t.get_xy()[:4].mean(0) * MM_PT - verts[-1]))
        out.append((line, verts, u, tip, tip.get_xy()[:4] * MM_PT))
    return out


def test_committed_arrow_tips_are_the_papers_stealth(drawn):
    """Every arrow of panel c ends in TikZ's Stealth[length=4pt] as the published page has
    it: one filled polygon without a stroke, as long, wide and inset as the area the
    published tip covers and within 0.06 pt of the hull arrows.meta defines (length 4 TeX
    pt, width 0.75 and inset 0.325 of it), its point where the published point is; each
    line ends inside its tip, 0.498 pt wide, butt-capped, the trunk's elbow a mitred right
    angle; every line starts and ends where the published one does."""
    arrows = _arrows(drawn)
    assert len(arrows) == 6 and len(_all_gid(drawn, "arrow_tip")) == 6
    length = 4 * 72 / 72.27
    points, ends = [], []
    for line, verts, u, tip, poly in arrows:
        assert len(tip.get_xy()) in (4, 5)                 # four corners (closed: 5)
        assert tip.get_fill() and tip.get_linewidth() == 0
        assert tip.get_edgecolor()[3] == 0                 # no stroke
        point, L, W, inset = _tip_geometry(poly, u)
        assert (L, W, inset) == pytest.approx(
            (PAPER_TIP["L"], PAPER_TIP["W"], PAPER_TIP["inset"]), abs=0.005)
        assert (L, W, inset) == pytest.approx((length, 0.75 * length, 0.325 * length), abs=0.06)
        # the line ends inside the tip: in front of the concave point, behind the point
        to_end = (point - verts[-1]) @ u
        assert 0 < to_end < L - inset
        assert line.get_linewidth() == pytest.approx(0.5 * 72 / 72.27)
        assert line.get_capstyle() == "butt" and line.get_joinstyle() == "miter"
        assert not line.get_fill()
        points.append(point)
        ends.append((verts[0], verts[-1]))
        if len(verts) == 3:                                # the trunk: down, then right
            assert verts[0][0] == pytest.approx(verts[1][0])
            assert verts[1][1] == pytest.approx(verts[2][1])
    assert sum(len(v) == 3 for _, v, *_ in arrows) == 1
    for want in PAPER_POINTS:
        assert min(np.linalg.norm(p - want) for p in points) < 0.01, want
    for s, e in PAPER_LINES:
        assert min(np.linalg.norm(a - s) + np.linalg.norm(b - e) for a, b in ends) < 0.02, (s, e)


def test_the_tip_point_is_at_the_paths_end():
    """_arrow puts the tip's point at its path's end, an anchor placed as TikZ places it
    (0.2 TeX pt left and up), short of it by the 0.005 pt arrows.meta's miters leave, for
    a horizontal, a vertical and a slanted path."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(F4.PAGE_PT[0] / 72, F4.PAGE_PT[1] / 72))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, F4.W_MM)
    canvas.set_ylim(0, F4.H_MM)
    sep = 0.2 * 25.4 / 72.27
    try:
        for end in [(80.0, -40.0), (50.0, -70.0), (95.0, -52.0)]:
            _, tip = F4._arrow(canvas, [(50.0, -40.0), end])
            want = np.array(F4._xy(end[0] - sep, end[1] + sep)) * MM_PT
            u = want - np.array(F4._xy(50.0 - sep, -40.0 + sep)) * MM_PT
            u /= np.linalg.norm(u)
            point, *_ = _tip_geometry(tip.get_xy()[:4] * MM_PT, u)
            assert np.linalg.norm(point - want) < 0.01
            assert (want - point) @ u == pytest.approx(0.0055, abs=0.002)
    finally:
        plt.close(fig)


def test_committed_box_labels_fit_their_boxes_in_the_fallback_font(monkeypatch):
    """Drawn in DejaVu Sans, the fallback when Arial is absent, no box label is wider than
    its box less the 1 mm inner xsep on each side (on the advance widths the saved PDF
    sets the glyphs at); a label that fits at 9 pt keeps 9 pt, the one that does not
    ("stacking-disordered AgI") is set at the largest size, to 0.01 pt, that fits."""
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path
    import paperstyle as ps

    monkeypatch.setattr(ps, "arial_available", lambda: False)
    room = 35.5 - 2 * 1.0

    def width(s, size):
        w, _, _ = text_to_path.get_text_width_height_descent(
            s, FontProperties(size=size), ismath="$" in s)
        return w / 72 * 25.4

    sizes = {}
    with ps.figure_style():
        fig = F4.figure()
        assert plt.rcParams["font.sans-serif"] == ["DejaVu Sans"]
        for key in ROWS:
            (t,) = _by_gid(fig, f"box_{key}")
            s, size = t.get_text(), t.get_fontsize()
            sizes[key] = size
            assert width(s, size) <= room, key
            if width(s, 9.0) <= room:
                assert size == 9.0, key
            else:
                assert 7.0 <= size < 9.0 and width(s, size + 0.01) > room, key
        plt.close(fig)
    assert sizes["sd"] < 9.0 and {sizes[k] for k in ("start", "beta", "gamma")} == {9.0}


def test_a_label_is_shrunk_only_when_wider_than_its_room(monkeypatch):
    """fit_fontsize never enlarges: in a faked narrow box a label is set just small enough
    to fit; in a box it fits, it keeps its size. A label of Arial's published width
    (33.22 mm at 9 pt, Fig4_AgI.pdf; matplotlib's Arial advance is 33.18 mm, 2026-11-30)
    in the 33.5 mm room keeps 9 pt, so with Arial the page's labels are unchanged."""
    import matplotlib.pyplot as plt
    import es_blocks as eb

    s = "stacking-disordered AgI"
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]}):
        w9 = eb.text_width_mm(s, 9.0)
        narrow = 0.613 * w9
        size = eb.fit_fontsize(s, 9.0, narrow)
        assert eb.text_width_mm(s, size) <= narrow < eb.text_width_mm(s, size + 0.01)
        assert size == pytest.approx(9.0 * 0.613, abs=0.01)
        assert eb.fit_fontsize(s, 9.0, w9) == 9.0
        assert eb.fit_fontsize(s, 9.0, 10 * w9) == 9.0
    # Arial's advance widths, faked: the rule leaves the box label at 9 pt
    monkeypatch.setattr(eb, "text_width_mm", lambda text, size, **kw: 33.22 * size / 9.0)
    assert eb.fit_fontsize(s, 9.0, F4.BOX_W - 2 * F4.BOX_PAD) == 9.0
