"""figures/ed1_sd_gallery: the paper's Extended Data Fig. 1 (edfig:agi_sd_gallery_gnn), drawn from its committed arrays.

Bare clone only (``test_committed_*``): the page is the published one's size, holds eight
panels in two rows of four, one per distinct stacking unit of the stacking-disordered
products, and every drawn mark is the committed array it claims to be (each artist checked
against arithmetic done here, not by the drawing's own helpers); the committed arrays
still say what the research records say.
"""
import hashlib
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
FIGDIR = FIGURES / "ed1_sd_gallery"
NPZ = FIGDIR / "figdata" / "ed1_sd_gallery.npz"
#: The published EDFig1_AgI_sd_gallery_GNN.pdf's MediaBox, pt (pypdf: 507.401575 x 177.159685).
PAGE_PT = (507.40, 177.16)
CLASS_COLOURS = ("#7D58BB", "#39B8A5", "#EBA600", "#D9D9D6")
#: The leftmost non-white pixel column of each published panel (the research run tree's
#: sd_gallery_halpha/fig_cache/fig4_render/render/group*/*_layers.png, measured
#: 2026-11-16); the letters sit 35 px left of it.
PUBLISHED_INK_COLUMN = (21, 19, 31, 30, 21, 27, 20, 22)


def _load():
    spec = importlib.util.spec_from_file_location("figure_ed1_sd_gallery", FIGDIR / "draw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ED1 = _load()


@pytest.fixture(scope="module")
def drawn():
    """The page as draw() builds it (inside figure_style, then everything put back)."""
    sys.path.insert(0, str(FIGURES / "common"))
    import paperstyle as ps
    with ps.figure_style():
        fig = ED1.figure()
        fig.canvas.draw()
        yield fig
    matplotlib.pyplot.close(fig)


@pytest.fixture(scope="module")
def data():
    with np.load(NPZ) as z:
        return {k: z[k] for k in z.files}


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert found, f"nothing drawn with gid {gid!r}"
    return found


def test_committed_page_is_507_4_by_177_2_pt(tmp_path):
    """One page at the published MediaBox (179 x 62.5 mm), carrying the letters and the key."""
    from paperstyle import figures_extra   # figures/common/, on the path once a draw.py loads
    PdfReader = figures_extra("pypdf", "this test").PdfReader

    (pdf,) = ED1.draw(tmp_path)
    assert pdf.name == "ed1_sd_gallery.pdf"
    reader = PdfReader(pdf)
    assert len(reader.pages) == 1
    box = reader.pages[0].mediabox
    assert (round(float(box.width), 2), round(float(box.height), 2)) == PAGE_PT
    # 179 mm wide; two rows of 1.0 + 0.935 in + 3.0 mm and a 7 mm key
    assert 179 / 25.4 * 72 == pytest.approx(507.4016, abs=1e-4)
    assert (2 * (1.0 + 0.935 * 25.4 + 3.0) + 7.0) / 25.4 * 72 == pytest.approx(177.1597,
                                                                                abs=1e-4)
    text = reader.pages[0].extract_text()
    for words in ("hcp I", "fcc I"):
        assert words in text, words


def test_committed_eight_panels_one_per_unit(drawn, data):
    """Eight panels in two rows of four, in the gallery's order (h ascending, then the
    unit), one per distinct unit of the 18 sd runs, each with its run count."""
    units = [str(u) for u in data["panel_unit"]]
    assert len(units) == 8 == len(set(units))
    sd_units = [str(u) for u in data["sd_run_unit"]]
    assert len(data["sd_run"]) == 18
    assert set(units) == set(sd_units)
    count = Counter(sd_units)
    assert [int(n) for n in data["panel_n_runs"]] == [count[u] for u in units]
    assert sum(count.values()) == 18
    assert units == sorted(units, key=lambda u: (round(u.count("h") / len(u), 6), u))
    np.testing.assert_allclose(data["panel_h"], [u.count("h") / len(u) for u in units])
    # each panel's run is an sd run of that unit
    runs = [str(r) for r in data["sd_run"]]
    for run, unit in zip(data["panel_run"], units):
        assert sd_units[runs.index(str(run))] == unit
    # the axes: 8, on 4 columns and 2 rows, the first row on top, left to right
    axes = [_by_gid(drawn, f"panel_{i}")[0] for i in range(8)]
    pos = [ax.get_position() for ax in axes]
    assert len({round(p.x0, 9) for p in pos}) == 4 and len({round(p.y0, 9) for p in pos}) == 2
    for i, p in enumerate(pos):
        assert p.x0 == pytest.approx(pos[i % 4].x0) and p.y0 == pytest.approx(pos[4 * (i // 4)].y0)
    assert pos[0].x0 < pos[1].x0 < pos[2].x0 < pos[3].x0 and pos[0].y0 > pos[4].y0
    # 1.036 x 0.935 in each, on a 179 x 62.5 mm page
    w_in, h_in = drawn.get_size_inches()
    for p in pos:
        assert (p.width * w_in, p.height * h_in) == pytest.approx((1.036, 0.935), abs=1e-9)
    # column centres every 179 / 4 mm, the panels 1.5 mm right of them
    for c in range(4):
        centre = (pos[c].x0 + pos[c].width / 2) * w_in * 25.4
        assert centre == pytest.approx(179 / 4 * (c + 0.5) + 1.5, abs=1e-9)


def test_committed_each_panel_draws_the_figdata_arrays(drawn, data):
    """Each panel's discs are the committed iodine, coloured by class, in the committed
    window; its letters are the committed ones, each on its layer's row, their right edge
    35 px (1/600 in) left of the panel's leftmost inked column; the key lists the
    classes shown, hcp and fcc always."""
    win_w, win_h = (float(v) for v in data["snap_window_A"])
    reach = float(data["snap_disc_radius_A"]) + float(data["snap_disc_edge_A"])
    w_in, h_in = drawn.get_size_inches()
    shown = set()
    for i in range(8):
        (discs,) = _by_gid(drawn, f"snap_panel_{i}")
        np.testing.assert_array_equal(discs.get_offsets(), data[f"snap_xy_{i}"])
        want = matplotlib.colors.to_rgba_array(
            [CLASS_COLOURS[c] for c in data[f"snap_class_{i}"]])
        np.testing.assert_array_equal(discs.get_facecolors(), want)
        ax = discs.axes
        assert ax.get_xlim() == pytest.approx((-win_w / 2, win_w / 2))
        assert ax.get_ylim() == pytest.approx((-win_h / 2, win_h / 2))
        shown |= set(int(c) for c in data[f"snap_class_{i}"])
        # the letters, top down
        letters = _by_gid(drawn, f"letters_{i}")
        assert "".join(t.get_text() for t in letters) == str(data[f"snap_layers_{i}"])
        assert {t.get_fontsize() for t in letters} == {6.0}
        assert {(t.get_ha(), t.get_va()) for t in letters} == {("right", "center_baseline")}
        p = ax.get_position()
        ys = np.array([t.get_position()[1] for t in letters])
        lay = np.asarray(data[f"snap_layer_y_{i}"], float)
        np.testing.assert_allclose(ys, p.y0 + p.height / 2 + lay / win_h * p.height,
                                   rtol=0, atol=1e-12)
        # leftmost inked column: the leftmost disc's centre - radius - outline, in px of
        # 0.056 A (622 px across the window); that is the published panel's
        col = math.floor((data[f"snap_xy_{i}"][:, 0].min() + win_w / 2 - reach)
                         / (win_w / 622))
        assert col == PUBLISHED_INK_COLUMN[i]
        xs = {t.get_position()[0] for t in letters}
        assert len(xs) == 1
        assert xs.pop() * w_in == pytest.approx(p.x0 * w_in + (col - 35) / 600, abs=1e-12)
    # the key: the classes shown (here hcp and fcc only) plus hcp and fcc
    (key,) = _by_gid(drawn, "key")
    labels = [t.get_text() for t in key.get_texts()]
    names = ("bcc I (α)", "hcp I (β)", "fcc I (γ)", "other I")
    assert labels == [names[c] for c in range(4) if c in shown | {1, 2}]
    assert labels == ["hcp I (β)", "fcc I (γ)"]
    assert {t.get_fontsize() for t in key.get_texts()} == {9.0}


def test_committed_letters_read_as_each_unit(data):
    """The committed letters of every panel, read top down with Jagodzinski's rule (h
    where the layers either side share a letter), are a stretch of its unit read forward;
    the bottom layer is A; one panel (halpha_s4) is drawn with the camera turned."""
    for i in range(8):
        letters, hc = str(data[f"snap_layers_{i}"]), str(data[f"snap_hc_{i}"])
        unit = str(data["panel_unit"][i])
        assert len(letters) == len(hc) == 8 and letters[-1] == "A"
        inner = "".join("h" if letters[k - 1] == letters[k + 1] else "c" for k in range(1, 7))
        assert hc[1:-1] == inner
        assert hc in unit * 4, (i, hc, unit)
    assert [bool(f) for f in data["panel_flipped"]] == [r == "es380_agi_halpha_s4"
                                                       for r in data["panel_run"]]


#: sha256 of the committed arrays. A legitimate change of the arrays updates the pin.
ARRAYS_SHA256 = {
    "ed1_sd_gallery.npz": "16ffd5ce30289377fa5ca8ca13fcf653b3aa5d4a4b4b1b12c2782c72f1f773d1",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte."""
    for name, sha in ARRAYS_SHA256.items():
        got = hashlib.sha256((FIGDIR / "figdata" / name).read_bytes()).hexdigest()
        assert got == sha, name


def test_committed_the_figdata_numbers_are_the_records(data):
    """The panels are the panel log's (the gallery's record in the authors' research code)."""
    assert [str(r).removeprefix("es380_agi_") for r in data["panel_run"]] == [
        "halpha_s17", "halpha_s15", "halpha_s18", "halpha_s8", "halpha_s11", "halpha_s4",
        "halpha_s1", "halpha_s3"]
    assert data["panel_t_ps"].tolist() == [145, 79, 122, 56, 95, 115, 675, 153]
    assert [str(u) for u in data["panel_unit"]] == [
        "cccccchh", "cccchcch", "ccchchhh", "ccchhchh", "cchcchhh", "cchchchh", "cchh",
        "chhchhhh"]
    assert [str(data[f"snap_layers_{i}"]) for i in range(8)] == [
        "CBACBCBA", "ACABCABA", "BABCBCBA", "ABACACBA", "BACBCABA", "CABACABA", "CBACACBA",
        "ACACBCBA"]
    assert [len(data[f"snap_xy_{i}"]) for i in range(8)] == [61, 62, 60, 58, 60, 62, 61, 60]
