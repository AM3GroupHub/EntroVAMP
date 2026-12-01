"""figures/si/agi_msd: the mean squared displacement of Ag and I in AgI at 400 K (fig:Ag_msd), drawn from its committed arrays.

Bare clone only (``test_committed_*``): the arrays are what the caption states (the
window 0.6-2.0 ns, lags from 10 fs to 700 ps, Ag and I of the three phases) and what the
SI text says of them, as this repository reads it (the Ag curves of beta and gamma level
off near 0.9 ps and grow far more slowly than alpha's, which shows no plateau); every drawn line is the committed array it claims to
be; the page is the published size and draws without Arial; drawing leaves matplotlib as
it found it; the committed arrays are the pinned ones; no array carries a path.
"""
import hashlib
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
FIGDATA = FIGURES / "si" / "agi_msd" / "figdata"
sys.path.insert(0, str(FIGURES / "common"))
import paper  # noqa: E402
import paperstyle as ps  # noqa: E402

PHASES = ("alpha", "beta", "gamma")
SPECIES = ("Ag", "I")
#: the published file's MediaBox, pt (pdfinfo, figures/reference/SI/SI_AgI_msd_NVT.pdf):
#: 87 x 66 mm
PAGE_PT = (246.614, 187.087)


@pytest.fixture(scope="module")
def d():
    with np.load(FIGDATA / "si_agi_msd.npz") as z:
        return {k: z[k] for k in z.files}


def _slope(d, key):
    """d ln MSD / d ln tau between neighbouring drawn lags, at their geometric mean."""
    t, y = d["lag_ps"], d[key]
    return np.sqrt(t[1:] * t[:-1]), np.diff(np.log(y)) / np.diff(np.log(t))


# ------------------------------------------------------------------ the numbers
def test_committed_the_arrays_are_what_the_caption_states(d):
    """The caption of fig:Ag_msd (manuscript a06ac07): Ag and I in the three phases, "from
    the 2 ns NVT production runs over the window 0.6--2.0 ns", "for lag times from 10 fs to
    700 ps", both axes logarithmic: the window, and 374 lags from 10 fs to 700 ps on the
    10 fs grid, logarithmically spaced as the research script draws them."""
    assert set(d) == {"lag_ps", "window_ps"} | {f"msd_{p}_{s}" for p in PHASES for s in SPECIES}
    np.testing.assert_array_equal(d["window_ps"], [600.0, 2000.0])
    frames = np.unique(np.round(np.logspace(0, np.log10(70000), 500)).astype(int))
    assert frames.size == 374
    np.testing.assert_array_equal(d["lag_ps"], (np.arange(70001) * 0.01)[frames])
    assert d["lag_ps"][0] == 0.01 and d["lag_ps"][-1] == 700.0
    for p in PHASES:
        for s in SPECIES:
            y = d[f"msd_{p}_{s}"]
            assert y.dtype == np.float64 and y.shape == (374,), (p, s)
            # inside the drawn axis (5e-4 to 1000 A^2): no point clipped
            assert (y > 5e-4).all() and (y < 1000).all(), (p, s)
    # the ballistic start: at 10 fs every curve is v^2 tau^2 of its species, about
    # 9e-4 A^2 for Ag and 8e-4 for I (the research script's note on the axis limit)
    for p in PHASES:
        assert d[f"msd_{p}_Ag"][0] == pytest.approx(9.2e-4, rel=0.01)
        assert d[f"msd_{p}_I"][0] == pytest.approx(7.8e-4, rel=0.01)


def test_committed_the_curves_say_what_the_si_text_says(d):
    """The SI's sentences on these curves (manuscript a06ac07, the same at its later
    commits), each tested as this repository reads it; s is the local slope
    d ln MSD / d ln tau between neighbouring drawn lags, and each threshold is given with
    the measured value (2026-11-17):

    * "the Ag mean squared displacement of both phases [beta, gamma] levels off near
      0.9 ps": the smallest s of beta's and gamma's Ag curve between 0.8 and 1.6 ps is at
      most 0.1 (measured -0.05 and -0.54; gamma overshoots and falls back);
    * alpha's "shows no plateau": its s never falls below 0.5 after 0.5 ps (measured
      minimum 0.70, at 1.5 ps);
    * "in beta and gamma the Ag mean squared displacement grew far more slowly" than in
      alpha (and "grows only slowly through occasional Ag hops"): at 700 ps alpha's Ag
      MSD is more than five times beta's and gamma's (measured 17.6 and 16.0 times;
      "far more" read as a factor of five);
    * "pronounced Ag mobility relative to I in alpha-AgI": I stays below Ag from 0.9 ps
      on, tested in every phase, which is this repository's reading (smallest Ag / I
      ratio over the three phases measured 2.44).

    The level-off threshold sits 0.15 in slope above beta's measured value."""
    i09 = int(np.argmin(np.abs(d["lag_ps"] - 0.9)))
    for p in PHASES:
        tm, s = _slope(d, f"msd_{p}_Ag")
        if p == "alpha":
            assert s[tm >= 0.5].min() > 0.5
        else:
            assert s[(tm >= 0.8) & (tm <= 1.6)].min() <= 0.1, p
            assert d["msd_alpha_Ag"][-1] > 5 * d[f"msd_{p}_Ag"][-1], p
        assert (d[f"msd_{p}_I"][i09:] < d[f"msd_{p}_Ag"][i09:]).all(), p


# ------------------------------------------------------------------ the page
def _load():
    return paper.load("si/agi_msd")


def test_committed_the_page_is_the_published_size_and_draws_without_arial(tmp_path,
                                                                         monkeypatch):
    PdfReader = ps.figures_extra("pypdf", "this test").PdfReader
    monkeypatch.delenv(ps.FONT_DIR_VARIABLE, raising=False)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    mod = _load()
    (pdf,) = mod.draw(tmp_path)
    assert [pdf.name] == list(mod.REFERENCE) == ["si_agi_msd.pdf"]
    assert mod.REFERENCE[pdf.name] == "SI/SI_AgI_msd_NVT.pdf"
    (page,) = PdfReader(pdf).pages
    box = page.mediabox
    assert (round(float(box.width), 3), round(float(box.height), 3)) == PAGE_PT
    ref = PdfReader(FIGURES / "reference" / mod.REFERENCE[pdf.name]).pages[0].mediabox
    assert (round(float(ref.width), 3), round(float(ref.height), 3)) == PAGE_PT
    art = {a.label: a for a in paper.ARTIFACTS}["fig:Ag_msd"]
    assert art.directory == "si/agi_msd" and art.paper_file == mod.REFERENCE[pdf.name]


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_each_line_is_the_committed_array(d):
    """Six lines: per phase its colour, Ag solid and I dashed, each exactly the committed
    curve at the committed lags; log-log axes 0.01-700 ps and 5e-4-1000 A^2; the two
    legends name the phases and the species."""
    from matplotlib.colors import to_rgba
    colour = {"alpha": "#7D58BB", "beta": "#39B8A5", "gamma": "#EBA600"}
    with ps.figure_style():
        fig = _load().figure()
        for p in PHASES:
            for s in SPECIES:
                line = _by_gid(fig, f"msd_{p}_{s}")
                np.testing.assert_array_equal(line.get_xdata(), d["lag_ps"])
                np.testing.assert_array_equal(line.get_ydata(), d[f"msd_{p}_{s}"])
                assert to_rgba(line.get_color()) == to_rgba(colour[p])
                assert line.get_linewidth() == 0.6
                assert line.get_linestyle() == ("-" if s == "Ag" else "--"), (p, s)
        ax = _by_gid(fig, "axes")
        assert ax.get_xscale() == ax.get_yscale() == "log"
        assert ax.get_xlim() == (0.01, 700.0) and ax.get_ylim() == (5e-4, 1000.0)
        assert [len(a.get_lines()) for a in fig.axes] == [6]
        texts = [[t.get_text() for t in _by_gid(fig, g).get_texts()]
                 for g in ("legend_phase", "legend_species")]
        assert texts == [[r"$\alpha$-AgI", r"$\beta$-AgI", r"$\gamma$-AgI"], ["Ag", "I"]]
        matplotlib.pyplot.close(fig)


def _render_rgba(draw):
    with ps.figure_style():
        fig = draw()
        fig.set_dpi(60)
        fig.canvas.draw()
        px = np.asarray(fig.canvas.buffer_rgba()).copy()
    matplotlib.pyplot.close(fig)
    return px


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """The research script set rcParams and mathtext's SHRINK_FACTOR and left them set;
    here a figure drawn before and after this page renders to the same pixels, and the
    constants and rcParams are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def other():
        fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
        ax.plot([0.1, 1, 10], [1, 0.5, 0.2])
        ax.set_xlabel(r"$\lambda_k^{2}$ and $S_\mathrm{config}$")
        return fig

    before_px, before = _render_rgba(other), state()
    _load().draw(tmp_path)
    assert state() == before
    np.testing.assert_array_equal(_render_rgba(other), before_px)


# ------------------------------------------------------------------ arrays
#: sha256 of the committed arrays. A legitimate change of the arrays updates the pin.
ARRAYS_SHA256 = {
    "si_agi_msd.npz": "aab8eda0118f69e7a2539c03cf00fd0d7b52f835b88927a6e6b840e7a1fcd8da",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte, and nothing else in figdata/ but the note."""
    for name, sha in ARRAYS_SHA256.items():
        assert hashlib.sha256((FIGDATA / name).read_bytes()).hexdigest() == sha, name
    assert sorted(p.name for p in FIGDATA.iterdir()) == ["provenance.md", "si_agi_msd.npz"]


def test_committed_no_array_carries_a_path_or_a_name(d):
    for key, a in d.items():
        assert a.dtype.kind == "f", (key, a.dtype)
        assert "/" not in key and key.isascii()
