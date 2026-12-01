"""figures/si/lps_sitemap: the Li3PS4 SI figure on learned Li states and crystallographic Li sites, drawn from its committed arrays.

Bare clone only (``test_committed_*``): the arrays are, per phase at 350 and 450 K, one
row of site-family shares per learned state and each state's share of the Li time, each
summing to one; the number of states is the K of the number-of-states figure; the SI
text's statements on which state sits where are those of the arrays; the percents over
the bars are the manuscript's page's; every drawn mark is the committed array it claims
to be; the page is the published size and draws without Nimbus Sans or Arial, saying so
once; drawing leaves matplotlib as it found it; the committed arrays are the pinned ones;
no array carries a path.
"""
import hashlib
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
sys.path.insert(0, str(FIGURES / "common"))
import paper  # noqa: E402
import paperstyle as ps  # noqa: E402
import lps_states as ls  # noqa: E402
import lps_timescales_potential as lt  # noqa: E402  (the face rule lps_states uses)

DIR = "si/lps_sitemap"
FIGDATA = FIGURES / DIR / "figdata"
PHASES = ("gamma", "beta", "alpha")
TEMPS = [350, 450]
#: the manuscript's MediaBox, pt (pdfinfo): 164 mm x 3.75 in
PAGE_PT = (464.882, 270.0)
#: the percents over the bars of the manuscript's page (pdftotext), panel by panel
PRINTED = {("gamma", 350): ["67%", "33%"], ("beta", 350): ["67%", "33%"],
           ("alpha", 350): ["34%", "20%", "17%", "30%"],
           ("gamma", 450): ["67%", "33%"], ("beta", 450): ["66%", "33%", "0.7%"],
           ("alpha", 450): ["23%", "17%", "17%", "43%"]}


@pytest.fixture(scope="module")
def d():
    with np.load(FIGDATA / "si_lps_sitemap.npz") as z:
        return {k: z[k] for k in z.files}


def _col(p, key):
    return [k for k, _ in ls.SITES[p]].index(key)


# ------------------------------------------------------------------ the numbers
def test_committed_the_arrays_are_one_row_per_learned_state(d):
    want = {"temperatures_K"} | {f"{a}_{p}_{t}K" for a in ("on_site", "time_share")
                                 for p in PHASES for t in TEMPS}
    assert set(d) == want
    np.testing.assert_array_equal(d["temperatures_K"], TEMPS)
    with np.load(FIGURES / "si" / "lps_nstates" / "figdata" / "si_lps_nstates.npz") as z:
        k_li = {(p, int(t)): int(z[f"K_Li_{p}"][i]) for p in PHASES
                for i, t in enumerate(z["temperatures_K"])}
    for p in PHASES:
        for t in TEMPS:
            v, s = d[f"on_site_{p}_{t}K"], d[f"time_share_{p}_{t}K"]
            assert v.dtype == s.dtype == np.float64
            # one row per state of the model the number-of-states figure draws
            assert v.shape == (k_li[(p, t)], len(ls.SITES[p])) and s.shape == (k_li[(p, t)],)
            assert (v >= 0).all() and (s > 0).all()
            # 4-decimal shares: each state's row and the states' shares sum to one
            np.testing.assert_allclose(v.sum(axis=1), 1.0, atol=1.5e-4)
            np.testing.assert_allclose(s.sum(), 1.0, atol=1.5e-4)
    assert {k: len(d[f"time_share_{k[0]}_{k[1]}K"]) for k in PRINTED} == \
        {k: len(v) for k, v in PRINTED.items()}


def test_committed_the_si_text_on_states_and_sites_is_the_arrays(d):
    """Supplemental_Material.tex: "In gamma the two states are the 4b and 2a sites, and in
    beta the Li1 and Li2 sites (both 8d, with Li1 split into the Li1A and Li1B positions),
    with a third state on the Li3 (4c) site at 450 K, each for more than 80% of the time.
    In alpha, three of the four states lie mainly on the 16h, 8e and 4c sites, and the
    fourth spends its time on both 16h and 8e sites." """
    for t in TEMPS:
        g = d[f"on_site_gamma_{t}K"]
        assert g[0, _col("gamma", "4b")] > 0.8 and g[1, _col("gamma", "2a")] > 0.8
        b = d[f"on_site_beta_{t}K"]
        li1 = b[:, _col("beta", "Li1_8d")] + b[:, _col("beta", "Li4_8d")]
        assert li1[0] > 0.8 and b[1, _col("beta", "Li2_8d")] > 0.8
        if t == 450:
            assert b.shape[0] == 3 and b[2, _col("beta", "Li3_4c")] > 0.8
        else:
            assert b.shape[0] == 2
        a = d[f"on_site_alpha_{t}K"]
        main = [int(np.argmax(row)) for row in a[:3]]
        assert main == [0, 1, 2] and all(a[i, i] > 0.5 for i in range(3))
        assert a[3, _col("alpha", "16h")] > 0.25 and a[3, _col("alpha", "8e")] > 0.25
        assert a[3, _col("alpha", "4c")] < 0.02


def test_committed_the_percents_are_the_manuscripts(d):
    for (p, t), want in PRINTED.items():
        assert [ls._percent(s) for s in d[f"time_share_{p}_{t}K"]] == want, (p, t)


# ------------------------------------------------------------------ the page
def _load():
    return paper.load(DIR)


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_the_page_is_the_published_size_and_draws_without_its_fonts(
        tmp_path, monkeypatch, capsys):
    PdfReader = ps.figures_extra("pypdf", "this test").PdfReader
    monkeypatch.delenv(ps.FONT_DIR_VARIABLE, raising=False)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    monkeypatch.setattr(ps, "_SAID", set())
    monkeypatch.setattr(lt, "nimbus_available", lambda: False)
    mod = _load()
    (pdf,) = mod.draw(tmp_path)
    mod.draw(tmp_path / "again")
    assert [pdf.name] == list(mod.REFERENCE) == ["si_lps_sitemap.pdf"]
    assert mod.REFERENCE[pdf.name] == "SI/SI_LPS_sitemap.pdf"
    (page,) = PdfReader(pdf).pages
    assert (round(float(page.mediabox.width), 3), round(float(page.mediabox.height), 3)) \
        == PAGE_PT
    said = [ln for ln in capsys.readouterr().err.splitlines() if "not found" in ln]
    assert len(said) == 1 and "Nimbus Sans or Arial not found, drawing in DejaVu Sans" in said[0]


def test_committed_each_mark_is_the_committed_array(d):
    """Per panel one bar per state, stacked by site family in the family's shade (darkest
    first), heights the committed shares; the percents over the bars; sigma labels with
    upright digits; the family keys under the bottom row; 350 K above 450 K."""
    with ps.figure_style():
        fig = _load().figure()
        fig.canvas.draw()
        for p in PHASES:
            shades = ls.site_shades(p)
            sums = [sum(c) for c in shades]
            assert sums == sorted(sums), p                       # darkest first
            for t in TEMPS:
                v = d[f"on_site_{p}_{t}K"]
                n = v.shape[0]
                bottom = np.zeros(n)
                for i, (key, _label) in enumerate(ls.SITES[p]):
                    bars = [_by_gid(fig, f"bar_{p}_{t}K_{key}_{k + 1}") for k in range(n)]
                    # a Rectangle keeps its two corners: the height is their difference
                    np.testing.assert_allclose([r.get_height() for r in bars], v[:, i],
                                               rtol=0, atol=1e-12)
                    np.testing.assert_allclose([r.get_y() for r in bars], bottom)
                    assert [r.get_x() + r.get_width() / 2 for r in bars] == \
                        pytest.approx(list(range(n)))
                    assert all(r.get_facecolor()[:3] == pytest.approx(shades[i]) for r in bars)
                    bottom = bottom + v[:, i]
                assert [_by_gid(fig, f"share_{p}_{t}K_{k + 1}").get_text() for k in range(n)] \
                    == PRINTED[(p, t)]
                ax = _by_gid(fig, f"axes_{p}_{t}K")
                assert [x.get_text() for x in ax.get_xticklabels()] == \
                    [rf"$\sigma_{{\mathrm{{{k + 1}}}}}$" for k in range(n)]
                assert ax.get_ylim() == (0, 1.2) and ax.get_xlim() == (-0.6, max(n, 3) - 0.4)
            assert [x.get_text() for x in _by_gid(fig, f"legend_{p}").get_texts()] == \
                [label for _key, label in ls.SITES[p]]
            assert _by_gid(fig, f"title_{p}").get_text() == ls.GREEK[p]
        top, bottom_ax = _by_gid(fig, "axes_gamma_350K"), _by_gid(fig, "axes_gamma_450K")
        assert top.get_position().y0 > bottom_ax.get_position().y1
        assert top.get_ylabel() == "350 K\nShare of time"
        assert bottom_ax.get_ylabel() == "450 K\nShare of time"
        assert [round(v, 6) for v in fig.get_size_inches()] == [round(164 / 25.4, 6), 3.75]
    matplotlib.pyplot.close(fig)


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def render():
        with ps.figure_style():
            fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
            ax.bar([0, 1], [0.6, 0.4])
            ax.set_xlabel(r"$\sigma_1$ and $\sigma_2$")
            fig.set_dpi(60)
            fig.canvas.draw()
            px = np.asarray(fig.canvas.buffer_rgba()).copy()
        matplotlib.pyplot.close(fig)
        return px

    before_px, before = render(), state()
    _load().draw(tmp_path)
    assert state() == before
    np.testing.assert_array_equal(render(), before_px)


# ------------------------------------------------------------------ arrays
#: sha256 of the committed arrays. A legitimate change of the arrays updates the pin.
ARRAYS_SHA256 = {
    "si_lps_sitemap.npz": "b199c8c4ba8219a50b3b516d61326b5c5b804a576e8da6db9368474e216d3159",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte, and nothing else in figdata/ but the note."""
    for name, sha in ARRAYS_SHA256.items():
        assert hashlib.sha256((FIGDATA / name).read_bytes()).hexdigest() == sha, name
    assert sorted(p.name for p in FIGDATA.iterdir()) == ["provenance.md", "si_lps_sitemap.npz"]


def test_committed_no_array_carries_a_path_or_a_name(d):
    for key, a in d.items():
        assert a.dtype.kind in "if", (key, a.dtype)
        assert "/" not in key and key.isascii()
