"""figures/ed2_agi_es_latent: the paper's Extended Data Fig. 2 (edfig:agi_es_latent), drawn from its committed arrays.

Bare clone only (``test_committed_*``): the page is the published one's size and carries
this figure's own schematic (not Fig. 4's) as panel a; its rows are the latent runs
``halpha_s7``, ``halpha_s18`` and ``halpha_s28``, all biasing h_alpha, under the unbiased
alpha start, every axes where the published layout (the research figure's ``tree.tex``,
``panels_right.py``) puts it; every
drawn mark is the committed array it claims to be, each artist checked against arithmetic
done here, not by the drawing's own helpers; the mean-CV tracks keep their start; nothing
on the page, and nothing the notebook prints for it, is a basin fraction.
"""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
FIGDIR = FIGURES / "ed2_agi_es_latent"
NPZ = FIGDIR / "figdata" / "ed2_agi_es_latent.npz"
#: The published EDFig2_AgI_ES_latent.pdf's MediaBox, pt (pdfinfo and pypdf: [0 0 510.24 297.5]).
PAGE_PT = (510.24, 297.5)
#: This figure's schematic (the research repository's tree/schematic.pdf, the build the
#: published page includes), and Fig. 4's, which differs from it in one label.
SCHEMATIC_SHA256 = "0181b38a7761e2f5b68dc583bee643e6df4fa43dd438d4a4ce903a66b426365b"
FIG4_SCHEMATIC_SHA256 = "a0b85fd86a67b7e62c38e641ac3b4453c920213ef07c7762c9d16632b6c282ca"
ROWS = ("start", "beta", "gamma", "sd")
CLASS_COLOURS = ("#7D58BB", "#39B8A5", "#EBA600", "#D9D9D6")

# ---- the published layout, in mm (tree.tex, panels_right.py at 106107b; the layout of
# tree_unbalpha.tex at c891ab6, with the rows read from rows.tex)
W_MM, H_MM = PAGE_PT[0] / 72 * 25.4, PAGE_PT[1] / 72 * 25.4
#: TikZ y of the page's top edge: the highest node at 2.5 mm, standalone's 0.6 mm top border.
Y_TOP = 2.5 + 0.6
X_C = 58.0                      # column 2's scope shift
Y_ALPHA = 5.0                   # the alpha row's yshift
SNAP_W = 16.0                   # \sw
HEX = 15.0                      # panels_right.py HXA, the cell's axes box
PAD = 0.2                       # panels_right.py PAD; \hexb's yshift=0.2mm
BRANCH_TOP = {"beta": -32.0, "gamma": -56.5, "sd": -81.0}


def _load():
    spec = importlib.util.spec_from_file_location("figure_ed2_agi_es_latent",
                                                  FIGDIR / "draw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ED2 = _load()


@pytest.fixture(scope="module")
def drawn():
    """The page as draw() builds it (inside figure_style, then everything put back)."""
    sys.path.insert(0, str(FIGURES / "common"))
    import paperstyle as ps
    with ps.figure_style():
        fig = ED2.figure()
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


def _rect_mm(ax, original=False):
    """An axes' (left, top, width, height) in page mm, top in TikZ y."""
    p = ax.get_position(original=original)
    return (p.x0 * W_MM, p.y1 * H_MM - (H_MM - Y_TOP), p.width * W_MM, p.height * H_MM)


def test_committed_page_is_the_published_size(tmp_path):
    """One page at the published MediaBox, with this figure's schematic under it: the
    module box reads "EntroVAMP (MACE latent)", which Fig. 4's schematic does not."""
    from paperstyle import figures_extra   # figures/common/, on the path once a draw.py loads
    PdfReader = figures_extra("pypdf", "this test").PdfReader

    (pdf,) = ED2.draw(tmp_path)
    assert pdf.name == "ed2_agi_es_latent.pdf"
    reader = PdfReader(pdf)
    assert len(reader.pages) == 1
    box = reader.pages[0].mediabox
    assert (round(float(box.width), 2), round(float(box.height), 2)) == PAGE_PT
    text = reader.pages[0].extract_text()
    for words in ("(MACE latent)", "(superionic)", "(hexagonal)", "I sublattice", "unbiased"):
        assert words in text, words
    fig4_text = PdfReader(FIGURES / "fig4_agi_es" / "figdata" / "schematic.pdf").pages[0] \
        .extract_text()
    assert "EntroVAMP" in fig4_text and "MACE latent" not in fig4_text
    # panel a is this figure's schematic as committed, not Fig. 4's
    sha = hashlib.sha256((FIGDIR / "figdata" / "schematic.pdf").read_bytes()).hexdigest()
    assert sha == SCHEMATIC_SHA256 != FIG4_SCHEMATIC_SHA256
    fig4 = hashlib.sha256((FIGURES / "fig4_agi_es" / "figdata" / "schematic.pdf")
                          .read_bytes()).hexdigest()
    assert fig4 == FIG4_SCHEMATIC_SHA256


def test_committed_rows_are_halpha_s7_s18_s28(drawn, data):
    """The rows are the unbiased alpha start and the latent runs halpha_s7 (beta),
    halpha_s18 (gamma), halpha_s28 (sd), all biasing h_alpha, at the published times
    (43 / 670, 80 / 117, 110 / 180 ps); every snapshot, cell, box, the colour scale and the
    strips sit where tree.tex and panels_right.py put them (positions computed here from
    their numbers)."""
    assert list(data["rows"]) == list(ROWS)
    assert list(data["row_run"]) == ["agi380_alpha_s1", "esml380mlp64_agi_halpha_s7",
                                     "esml380mlp64_agi_halpha_s18",
                                     "esml380mlp64_agi_halpha_s28"]
    assert list(data["row_product"]) == ["alpha", "beta", "gamma", "sd"]
    assert [_times(data, r) for r in ROWS] == [[675.0], [43.0, 670.0], [80.0, 117.0],
                                              [110.0, 180.0]]
    win_w, win_h = (float(v) for v in data["snap_window_A"])
    snap_h = SNAP_W * win_h / win_w
    # (left, top) in TikZ mm of every snapshot and per-Ag cell
    want_snap = {("start", 0): (X_C + 37.0, -10.0 + Y_ALPHA)}
    want_hex = {("start", 0): (X_C + 54.0 + 9.0, -9.8 - PAD + Y_ALPHA)}  # 9 mm label margin
    for row, top in BRANCH_TOP.items():
        want_snap[row, 0] = (X_C + 46.0, top)
        want_snap[row, 1] = (X_C + 88.6, top)
        # \hexb: the cell's PDF placed 0.2 mm up (yshift), its axes PAD inside it
        want_hex[row, 0] = (X_C + 62.8 + PAD, top + 0.2 - PAD)
        want_hex[row, 1] = (X_C + 106.6 + PAD, top + 0.2 - PAD)
    for (row, k), (x, y) in want_snap.items():
        (discs,) = _by_gid(drawn, f"snap_{row}_{k}")
        assert _rect_mm(discs.axes) == pytest.approx((x, y, SNAP_W, snap_h), abs=1e-9), (row, k)
    for (row, k), (x, y) in want_hex.items():
        (hexes,) = _by_gid(drawn, f"hex_{row}_{k}")
        assert _rect_mm(hexes.axes) == pytest.approx((x, y, HEX, HEX), abs=1e-9), (row, k)
    # the colour scale: hex_cbar_v.pdf at (78.6, -8.5), its bar at 1.0 mm from the left and
    # 18.6 - 17.1 mm from the top of that 13.5 x 18.6 mm figure, 2.0 x 15.0 mm
    (cax,) = [a for a in drawn.axes if hasattr(a, "_colorbar")]
    assert _rect_mm(cax, original=True) == pytest.approx(
        (X_C + 78.6 + 1.0, -8.5 - (18.6 - 17.1) + Y_ALPHA, 2.0, 15.0), abs=1e-9)
    # the boxes: start at x = 0 of column 2, branches 3 mm right of the trunk (x = 4 mm),
    # 35.5 x 9 mm, centred 7.22 mm under each row top; top down in the row order
    boxes = sorted((p for p in drawn.findobj(matplotlib.patches.FancyBboxPatch)
                    if p.get_width() == pytest.approx(35.5)), key=lambda p: -p.get_y())
    mids = [-17.22 + Y_ALPHA] + [t - 7.22 for t in BRANCH_TOP.values()]
    xs = [X_C] + [X_C + 4.0 + 3.0] * 3
    assert len(boxes) == 4
    for p, x, ym in zip(boxes, xs, mids):
        assert (p.get_x(), p.get_y() + p.get_height() / 2 - (H_MM - Y_TOP),
                p.get_height()) == pytest.approx((x, ym, 9.0), abs=1e-9)
    # the strips: panel_strips.pdf (50.2 mm wide) with its top at -60.705 mm; rows of
    # 0.26 in, 0.19 in apart, 0.29 in bottom and 0.17 in top margins, 0.43 / 0.012 in sides
    h_st = 0.29 + 3 * 0.26 + 2 * 0.19 + 0.17
    for i, row in enumerate(("beta", "gamma", "sd")):
        (line,) = _by_gid(drawn, f"strip_{row}_bcc")
        bottom_in = 0.29 + (2 - i) * (0.26 + 0.19)
        top_mm = -60.705 - (h_st - bottom_in - 0.26) * 25.4
        assert _rect_mm(line.axes) == pytest.approx(
            (0.43 * 25.4, top_mm, 50.2 - (0.43 + 0.012) * 25.4, 0.26 * 25.4), abs=1e-9), row


def test_committed_each_panel_draws_the_figdata_arrays(drawn, data):
    """Each drawn mark is the committed array: the hexagons and their densities on the
    latent extent, the tracks up to each cell's time (from their first frame on), the
    basin anchors, the iodine discs (their class, diameter and outline), the stacking
    letters, and panel b's 100 x 3-point running mean."""
    xe, ye = data["hex_x_edges"], data["hex_y_edges"]
    sx, sy = xe[1] - xe[0], ye[1] - ye[0]
    centres = np.array([(x, y) for x in xe for y in ye]
                       + [(x + sx / 2, y + sy / 2) for x in xe[:-1] for y in ye[:-1]])
    win_w, win_h = (float(v) for v in data["snap_window_A"])
    # the discs: radius + outline / 2 = 1.3 + 0.07 A across, the 0.14 A outline in pt on a
    # 16 mm wide snapshot of the 34.832 A window
    assert (float(data["snap_disc_radius_A"]), float(data["snap_disc_edge_A"])) == (1.3, 0.14)
    assert (win_w, win_h) == (34.832, 31.416)
    disc_d = 2 * (1.3 + 0.14 / 2)
    edge_pt = 0.14 * (SNAP_W / 25.4 * 72) / 34.832
    for row in ROWS:
        for k, t in enumerate(_times(data, row)):
            (hexes,) = _by_gid(drawn, f"hex_{row}_{k}")
            dens = data[f"hex_{row}_{k}"]
            np.testing.assert_array_equal(hexes.get_array(), dens[dens > 0])
            np.testing.assert_allclose(hexes.get_offsets(), centres[dens > 0], rtol=0,
                                       atol=1e-12)
            assert (hexes.norm.vmin, hexes.norm.vmax) == (0.2, 50.0)
            ax = hexes.axes
            # the latent extent of axis_limits.json, not Fig. 4's (-0.15, 4.85, 0, 9.55)
            assert ax.get_xlim() == pytest.approx((-0.1, 4.6))
            assert ax.get_ylim() == pytest.approx((-0.25, 9.45))
            anchors = np.concatenate([c.get_offsets() for c in ax.collections
                                      if c is not hexes])
            np.testing.assert_array_equal(anchors, data["anchors"])
            if row == "start":
                assert not _all_gid(drawn, f"track_{row}_{k}")
            else:
                (line,) = _by_gid(drawn, f"track_{row}_{k}")
                tt = data[f"track_t_{row}"]
                xy = data[f"track_xy_{row}"]
                np.testing.assert_array_equal(line.get_xydata(), xy[tt <= t])
                # the start is kept: the line begins at the run's first frame
                np.testing.assert_array_equal(line.get_xydata()[0], xy[0])
                assert len(line.get_xydata()) == int(t) + 1
                (end,) = _by_gid(drawn, f"track_end_{row}_{k}")
                np.testing.assert_array_equal(end.get_xydata()[0], xy[tt <= t][-1])
            (discs,) = _by_gid(drawn, f"snap_{row}_{k}")
            n = len(data[f"snap_xy_{row}_{k}"])
            np.testing.assert_array_equal(discs.get_offsets(), data[f"snap_xy_{row}_{k}"])
            want = matplotlib.colors.to_rgba_array(
                [CLASS_COLOURS[c] for c in data[f"snap_class_{row}_{k}"]])
            np.testing.assert_array_equal(discs.get_facecolors(), want)
            np.testing.assert_allclose(discs.get_widths(), np.full(n, disc_d), rtol=0,
                                       atol=1e-12)
            np.testing.assert_allclose(discs.get_heights(), np.full(n, disc_d), rtol=0,
                                       atol=1e-12)
            np.testing.assert_allclose(discs.get_linewidths(), [edge_pt], rtol=1e-12)
            np.testing.assert_array_equal(discs.get_edgecolors(),
                                          matplotlib.colors.to_rgba_array(["#2B2B2B"]))
            assert discs.axes.get_xlim() == pytest.approx((-win_w / 2, win_w / 2))
            assert discs.axes.get_ylim() == pytest.approx((-win_h / 2, win_h / 2))
            letters = _all_gid(drawn, f"letters_{row}_{k}")
            assert "".join(x.get_text() for x in letters) == str(data[f"snap_layers_{row}_{k}"])
            if letters:
                ys = [x.get_position()[1] for x in letters]
                lay = data[f"snap_layer_y_{row}_{k}"]
                fit = np.polyfit(lay, ys, 1)
                assert fit[0] > 0
                np.testing.assert_allclose(ys, np.polyval(fit, lay), rtol=0,
                                           atol=0.3 / PAGE_PT[1])
            (label,) = _by_gid(drawn, f"label_{row}_{k}")
            assert label.get_text() == ("unbiased" if row == "start" else f"{t:g} ps")
    # panel b: drawn = 100 x the 3-point running mean (edge-padded) of the raw fractions
    for row in ROWS[1:]:
        t = data[f"strip_t_{row}"]
        raw = np.asarray(data[f"strip_frac_{row}"], float)
        pad = np.concatenate([raw[:1], raw, raw[-1:]])
        sm = 100 * (pad[:-2] + pad[1:-1] + pad[2:]) / 3
        cum = np.cumsum(sm, 1)
        for j, name in enumerate(("bcc", "hcp", "fcc")):
            (line,) = _by_gid(drawn, f"strip_{row}_{name}")
            np.testing.assert_array_equal(line.get_xdata(), t)
            np.testing.assert_allclose(line.get_ydata(),
                                       np.where(sm[:, j] < 3.0, np.nan, cum[:, j]),
                                       rtol=0, atol=1e-12)
        assert not np.allclose(sm[:, 0], 100 * raw[:, 0])


def test_committed_the_tracks_keep_their_start_and_drop_the_last_21_frames(data):
    """The latent figure's rule (panels_right.py ``[:-n]``, n = 21): the 21-frame running
    mean on the 1 ps grid, 0-1000 ps, keeps t = 0 and drops the last 21 frames; Fig. 4's
    committed tracks drop both ends (they start at 21 ps)."""
    for row in ROWS[1:]:
        np.testing.assert_array_equal(data[f"track_t_{row}"], np.arange(0.0, 980.0))
        assert data[f"track_xy_{row}"].shape == (980, 2)
    with np.load(FIGURES / "fig4_agi_es" / "figdata" / "fig4_agi_es.npz") as f4:
        assert float(f4["track_t_beta"][0]) == 21.0


def test_committed_no_basin_fraction_is_printed(drawn, data):
    """The published page prints none (``basin_frac_*`` has no research record): every
    text on the page other than tick labels is one of the published page's words, and the
    notebook's cell for this figure does not read ``basin_frac``."""
    tick_labels = set()
    for ax in drawn.axes:
        tick_labels |= set(ax.get_xticklabels()) | set(ax.get_yticklabels())
    texts = Counter(t.get_text() for t in drawn.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip() and t not in tick_labels)
    a, b, g = r"$\mathrm{\alpha}$", r"$\mathrm{\beta}$", r"$\mathrm{\gamma}$"
    want = Counter(["a", "b", "c", "I sublattice", "unbiased", "I atoms [%]", r"$t$ [ps]",
                    r"$h_{i{,}\mathrm{\alpha}}$ [nats]", r"$h_{i{,}\mathrm{\beta}}$ [nats]",
                    f"start: {a}-AgI", f"{b}-AgI", f"{g}-AgI", "stacking-disordered AgI",
                    f"{b}-AgI", f"{g}-AgI", "stacking-disordered AgI",
                    f"bcc I ({a})", f"hcp I ({b})", f"fcc I ({g})", "other",
                    f"{a} basin", f"{b} basin", f"{g} basin"])
    for row in ROWS[1:]:
        want.update(f"{t:g} ps" for t in _times(data, row))
        want.update(str(data[f"snap_layers_{row}_1"]))
    assert texts == want
    cells = json.loads((FIGURES / "paper_figures.ipynb").read_text())["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    (ed2,) = [c for c in code if 'draw("ed2_agi_es_latent")' in c]
    assert "basin_frac" not in ed2


def test_committed_no_font_below_7_pt(drawn):
    """Every text is at least 7 pt but the 6 pt stacking letters, as on the published page."""
    texts = [t for t in drawn.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip()]
    letters = [t for t in texts if str(t.get_gid()).startswith("letters_")]
    assert len(letters) == 24
    assert {t.get_fontsize() for t in letters} == {6.0}
    small = [(t.get_text(), t.get_fontsize()) for t in texts
             if t not in letters and t.get_fontsize() < 7.0]
    assert not small, small


def test_committed_arrows_and_box_labels_are_fig4s(drawn, monkeypatch):
    """The page's six arrows are Fig. 4's Stealth tips and lines, at the same places
    (Fig4_AgI.pdf and EDFig2_AgI_ES_latent.pdf have the same arrows); in DejaVu Sans, the
    fallback, no box label is wider than its box less the 1 mm inner xsep on each side."""
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path
    import paperstyle as ps

    def corners(fig, gid):
        return sorted(tuple(np.round(a.get_path().vertices.ravel(), 9))
                      if gid == "arrow_line" else tuple(np.round(a.get_xy().ravel(), 9))
                      for a in _by_gid(fig, gid))

    with ps.figure_style():
        fig4 = ED2.F4.figure()
        for gid in ("arrow_tip", "arrow_line"):
            assert len(_all_gid(drawn, gid)) == 6
            assert corners(drawn, gid) == corners(fig4, gid)
        plt.close(fig4)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    with ps.figure_style():
        fig = ED2.figure()
        for key in ROWS:
            (t,) = _by_gid(fig, f"box_{key}")
            w, _, _ = text_to_path.get_text_width_height_descent(
                t.get_text(), FontProperties(size=t.get_fontsize()), ismath="$" in t.get_text())
            assert w / 72 * 25.4 <= 35.5 - 2 * 1.0, key
        plt.close(fig)


def test_committed_without_pypdf_draw_says_which_extra(tmp_path, monkeypatch):
    """pypdf places panel a; without it draw() stops before drawing, in one line naming
    this figure and the extra that installs pypdf."""
    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(ImportError) as err:
        ED2.draw(tmp_path)
    msg = str(err.value)
    assert "\n" not in msg and msg.startswith("ed2_agi_es_latent needs pypdf (>= 3.7)")
    assert '".[figures]"' in msg
    assert list(tmp_path.iterdir()) == []


#: sha256 of the committed arrays. A legitimate change of the arrays updates the pin.
ARRAYS_SHA256 = {
    "ed2_agi_es_latent.npz": "371a0ce8df8f0b9b4840e363028d7a979c409f62f1c6aa3de9bf504ccdd182af",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte."""
    for name, sha in ARRAYS_SHA256.items():
        got = hashlib.sha256((FIGDIR / "figdata" / name).read_bytes()).hexdigest()
        assert got == sha, name
