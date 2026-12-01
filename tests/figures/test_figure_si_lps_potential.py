"""figures/si/lps_potential: the Li3PS4 SI figure on the fine-tuned potential against DFT, drawn from its committed arrays.

Bare clone only (``test_committed_*``): the arrays are the two held-out test sets (800 K: 500
frames of gamma, beta and alpha; 950 and 1000 K: 400 frames of beta and alpha; 64 atoms each)
and their force components; the four mean absolute errors the panels print are the committed
ones at the printed precision, as the SI text states them, and agree with the committed
points; every drawn mark is the committed array it claims to be, in the package's drawing
order; the page is the published size and draws without Nimbus Sans or Arial; drawing leaves
matplotlib as it found it; the committed arrays are the pinned ones; no array carries a
path.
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
import lps_timescales_potential as lt  # noqa: E402
#: the cap on every tracked file outside the released set, shared as tests/repo and tests/es
#: share tests/test_package_invariants.py's helpers: a plain import of the top-level test module
from test_released_set import TREE_FILE_CAP  # noqa: E402

DIR = "si/lps_potential"
FIGDATA = FIGURES / DIR / "figdata"
#: per test set, its phases in drawing order (gamma on top) and the frames of each
SETS = {"800K": {"alpha": 200, "beta": 200, "gamma": 100},
        "950_1000K": {"alpha": 200, "beta": 200}}
#: the published file's MediaBox, pt (pdfinfo, manuscript 2233421): 164 mm x 5.10 in
PAGE_PT = (464.882, 367.2)
#: Supplemental_Material.tex at 2233421, the fine-tuned potential: "On this held-out test set,
#: the mean absolute errors are 0.20 meV/atom for energies and 10.8 meV/A for forces
#: (Fig. a,c)"; "On this set [950 and 1000 K] the mean absolute errors are 0.30 meV/atom for
#: energies and 12.7 meV/A for forces (Fig. b,d)"; the panels print the same
MAE_PRINTED = {"800K": ("0.20", "10.8"), "950_1000K": ("0.30", "12.7")}
#: the committed MAEs, float64 (meV/atom, meV/A)
MAE_VALUES = {"800K": (0.2017502, 10.765576), "950_1000K": (0.2990505, 12.681898)}


@pytest.fixture(scope="module")
def d():
    with np.load(FIGDATA / "si_lps_potential.npz") as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ the numbers
def test_committed_the_arrays_are_the_two_test_sets_and_their_forces(d):
    want = set()
    for key, phases in SETS.items():
        want |= {f"mae_energy_meV_per_atom_{key}", f"mae_force_meV_per_A_{key}"}
        for p in phases:
            want |= {f"energy_dft_eV_per_atom_{key}_{p}", f"energy_model_eV_per_atom_{key}_{p}",
                     f"force_dft_eV_per_A_{key}_{p}", f"force_model_eV_per_A_{key}_{p}"}
    assert set(d) == want
    for key, phases in SETS.items():
        assert sum(phases.values()) == {"800K": 500, "950_1000K": 400}[key]
        for p, n in phases.items():
            for s in ("dft", "model"):
                e, f = d[f"energy_{s}_eV_per_atom_{key}_{p}"], d[f"force_{s}_eV_per_A_{key}_{p}"]
                assert e.dtype == np.float64 and e.shape == (n,)
                assert f.dtype == np.float32 and f.shape == (n * 64 * 3,)
                assert -6.9 < e.min() and e.max() < -6.75             # eV/atom
                assert np.abs(f).max() < 8                            # eV/A
        for k in (f"mae_energy_meV_per_atom_{key}", f"mae_force_meV_per_A_{key}"):
            assert d[k].dtype == np.float64 and d[k].shape == ()
    assert (FIGDATA / "si_lps_potential.npz").stat().st_size < TREE_FILE_CAP


def test_committed_the_printed_maes_are_the_si_texts(d):
    """Each set's panels print its committed MAEs as the package formats them (.2f, .1f), and
    they read as the SI text states them; the committed values are the means over the
    committed points of the set (energies exactly as float64; forces through float32, to
    1e-5 of the value)."""
    for key, phases in SETS.items():
        e_mae = float(d[f"mae_energy_meV_per_atom_{key}"])
        f_mae = float(d[f"mae_force_meV_per_A_{key}"])
        assert (f"{e_mae:.2f}", f"{f_mae:.1f}") == MAE_PRINTED[key], key
        assert e_mae == pytest.approx(MAE_VALUES[key][0], abs=1e-6)
        assert f_mae == pytest.approx(MAE_VALUES[key][1], abs=1e-5)
        de = np.concatenate([d[f"energy_model_eV_per_atom_{key}_{p}"]
                             - d[f"energy_dft_eV_per_atom_{key}_{p}"] for p in phases])
        assert np.abs(de * 1e3).mean() == pytest.approx(e_mae, rel=1e-12)
        df = np.concatenate([d[f"force_model_eV_per_A_{key}_{p}"].astype(np.float64)
                             - d[f"force_dft_eV_per_A_{key}_{p}"].astype(np.float64)
                             for p in phases])
        assert np.abs(df * 1e3).mean() == pytest.approx(f_mae, rel=1e-5)


# ------------------------------------------------------------------ the page
def _load():
    return paper.load(DIR)


def test_committed_the_page_is_the_published_size_and_draws_without_its_fonts(
        tmp_path, monkeypatch):
    """Without Nimbus Sans and without Arial the page is drawn in DejaVu Sans and keeps
    the published MediaBox and its one REFERENCE file."""
    PdfReader = ps.figures_extra("pypdf", "this test").PdfReader
    monkeypatch.delenv(ps.FONT_DIR_VARIABLE, raising=False)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    monkeypatch.setattr(lt, "nimbus_available", lambda: False)
    mod = _load()
    (pdf,) = mod.draw(tmp_path)
    assert [pdf.name] == list(mod.REFERENCE) == ["si_lps_potential.pdf"]
    assert mod.REFERENCE[pdf.name] == "SI/SI_LPS_potential.pdf"
    (page,) = PdfReader(pdf).pages
    assert (round(float(page.mediabox.width), 3), round(float(page.mediabox.height), 3)) \
        == PAGE_PT


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_each_mark_is_the_committed_array(d):
    """Per set and panel, the phases' points in the package's order (alpha, beta, then gamma
    on top), potential against DFT, rasterised, in the phase's marker and colour; the
    diagonal and the square limits cover every point with 4 % to spare; the MAE texts are
    the committed values; the titles name the sets; the legends are gamma, beta, alpha and
    beta, alpha; the letters a, b (energies) and c, d (forces)."""
    from matplotlib.colors import to_rgba
    with ps.figure_style():
        fig = _load().figure()
        fig.canvas.draw()
        for key, phases in SETS.items():
            for panel, ms, name in (("energy", 2.0, "energy_{}_eV_per_atom_{}_{}"),
                                    ("force", 0.7, "force_{}_eV_per_A_{}_{}")):
                gid = f"{panel}_{key}"
                ax = _by_gid(fig, f"axes_{gid}")
                lines = [ln for ln in ax.get_lines() if (ln.get_gid() or "").startswith(gid + "_")
                         and ln.get_gid() != f"{gid}_diagonal"]
                assert [ln.get_gid() for ln in lines] == [f"{gid}_{p}" for p in phases]
                for ln, p in zip(lines, phases):
                    np.testing.assert_array_equal(ln.get_xdata(), d[name.format("dft", key, p)])
                    np.testing.assert_array_equal(ln.get_ydata(), d[name.format("model", key, p)])
                    assert ln.get_marker() == lt.MK[p] and ln.get_linestyle() == "None"
                    assert to_rgba(ln.get_color()) == to_rgba(lt.COL[p])
                    assert ln.get_markersize() == ms and ln.get_alpha() == 0.55
                    assert ln.get_rasterized()
                allv = np.concatenate([d[name.format(s, key, p)].astype(np.float64)
                                       for s in ("dft", "model") for p in phases])
                lo, hi = allv.min(), allv.max()
                pad = 0.04 * (hi - lo)
                np.testing.assert_allclose(ax.get_xlim(), (lo - pad, hi + pad), rtol=1e-12)
                assert ax.get_ylim() == ax.get_xlim()
                diag = _by_gid(fig, f"{gid}_diagonal")
                np.testing.assert_allclose(diag.get_xdata(), ax.get_xlim(), rtol=1e-12)
            e_mae, f_mae = MAE_PRINTED[key]
            assert _by_gid(fig, f"energy_{key}_mae").get_text() == f"MAE {e_mae} meV/atom"
            assert _by_gid(fig, f"force_{key}_mae").get_text() == \
                f"MAE {f_mae} meV/" + r"$\mathrm{\AA}$"
        assert _by_gid(fig, "title_800K").get_text() == "Held-out test set, 800 K"
        assert _by_gid(fig, "title_950_1000K").get_text() == "Held-out test set, 950 and 1000 K"
        assert [t.get_text() for t in _by_gid(fig, "legend_800K").get_texts()] == \
            [lt.GREEK[p] for p in ("gamma", "beta", "alpha")]
        assert [t.get_text() for t in _by_gid(fig, "legend_950_1000K").get_texts()] == \
            [lt.GREEK[p] for p in ("beta", "alpha")]
        assert [_by_gid(fig, f"letter_{x}").get_text() for x in "abcd"] == list("abcd")
        # a, b on the energy row, c, d on the force row; a, c on the 800 K column
        pos = {x: _by_gid(fig, f"letter_{x}").get_position() for x in "abcd"}
        assert pos["a"][1] == pos["b"][1] > pos["c"][1] == pos["d"][1]
        assert pos["a"][0] < pos["b"][0] and pos["c"][0] < pos["d"][0]
        assert [round(v, 6) for v in fig.get_size_inches()] == [round(164 / 25.4, 6), 5.10]
        assert len(fig.axes) == 4
    matplotlib.pyplot.close(fig)


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """A figure drawn before and after the page renders to the same pixels, and the
    rcParams and mathtext constants are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def render():
        with ps.figure_style():
            fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
            ax.plot([0.1, 1, 10], [1, 0.5, 0.2], "o")
            ax.set_xlabel(r"DFT force [eV/$\mathrm{\AA}$]")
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
    "si_lps_potential.npz": "16832f0b7aea36cf7bc540a96041762eb1a66ca4988a71ff382c13e4ed57d08f",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte, and nothing else in figdata/ but the note."""
    for name, sha in ARRAYS_SHA256.items():
        assert hashlib.sha256((FIGDATA / name).read_bytes()).hexdigest() == sha, name
    assert sorted(p.name for p in FIGDATA.iterdir()) == ["provenance.md", "si_lps_potential.npz"]


def test_committed_no_array_carries_a_path_or_a_name(d):
    """Plain keys and numbers only: no frame name, no file name, no md5 of the source."""
    for key, a in d.items():
        assert a.dtype.kind in "if", (key, a.dtype)
        assert "/" not in key and key.isascii()
