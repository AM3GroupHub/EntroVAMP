"""figures/fig3_lps and figures/si/lps_directsum: Fig. 3 and the direct-sum SI figure, drawn from their committed arrays.

Bare clone only (``test_committed_*``): the numbers the paper prints from these figures are
the recorded ones at the paper's precision (manuscript ``2233421``: Fig. 3e's $595\\pm13$ K,
the inset's 875 K and 680 K, the reference-entropy table ``tab:si_lps_ref`` at
$T_0 = 350$ K, the direct sum's excesses, onsets and $\\gamma\\rightarrow\\beta$ crossing); every
drawn mark is the committed array it claims to be; the pages are the published size and draw
without Nimbus Sans or Arial; drawing leaves matplotlib as it found it; the committed arrays
are the pinned ones; no array carries a path and the renders carry no text chunk.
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

PH = ("gamma", "beta", "alpha")
FIG3, DS, T0SCAN = "fig3_lps", "si/lps_directsum", "si/lps_t0scan"
#: the published files' MediaBox, pt: 7.2 x 4.39 in and 164 mm x 3.40 in
PAGE_PT = {FIG3: ("518.4", "316.08"), DS: ("464.8818897638", "244.8")}
J_PER_MEV = 96.48533212


def _npz(directory, name):
    with np.load(FIGURES / directory / "figdata" / name) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def f3():
    return _npz(FIG3, "fig3_lps.npz")


@pytest.fixture(scope="module")
def ds():
    return _npz(DS, "si_lps_directsum.npz")


def _load(directory):
    return paper.load(directory)


def _zero(T, y):
    """Where y first changes sign, linearly interpolated."""
    i = int(np.flatnonzero(y[:-1] * y[1:] < 0)[0])
    return T[i] + (T[i + 1] - T[i]) * y[i] / (y[i] - y[i + 1])


# ------------------------------------------------------------------ the printed numbers
def test_committed_fig3e_prints_the_papers_transition_temperatures(f3):
    """main.tex at 2233421: "F_beta - F_gamma crosses zero at 595 +- 13 K"; the inset's
    difference "crosses zero at 875 K, with the lower edge of its 2 sigma uncertainty band
    reaching zero at 680 K" (caption and text)."""
    x, c2 = float(f3["cross_gamma_beta_K"]), float(f3["cross_gamma_beta_2sigma_K"])
    assert f"{x:.0f}" == "595" and c2 == 13.3 and f"{c2:.0f}" == "13"
    assert x == pytest.approx(_zero(f3["e_T_beta"], f3["e_dF_beta"]), abs=1e-9)
    x0 = float(f3["beta_alpha_zero_K"])
    assert f"{x0:.0f}" == "875"
    assert x0 == pytest.approx(_zero(f3["inset_T"], f3["inset_dF"]), abs=1e-9)
    lo = float(f3["lower2s_zero_K"])
    assert f"{lo:.0f}" == "680"
    # the drawn band's lower edge reaches zero there (searched from 400 K; the inset starts at 600 K)
    assert lo == pytest.approx(_zero(f3["inset_T"], f3["inset_dF"] - f3["inset_diff2s"]), abs=1e-9)
    assert f3["inset_T"][0] == 600 and f3["inset_T"][-1] == 1000
    # SI: F_alpha - F_beta at 800 K is 0.18 +- 0.65 meV/atom for T0 = 350 K
    d, e = float(f3["dF_alpha_beta_800K"]), float(f3["dF_alpha_beta_800K_2sigma"])
    assert (f"{d:.2f}", f"{e:.2f}") == ("0.18", "0.65")
    i = int(np.flatnonzero(f3["inset_T"] == 800)[0])
    assert f3["inset_dF"][i] == d and f3["inset_diff2s"][i] == e


def test_committed_the_reference_temperature_is_350_k(f3, ds):
    """T0 = 350 K: the triangle of panel e, the zero of the integral's entropy change in the
    direct-sum figure, and the axis label "Delta S from 350 K"."""
    assert float(f3["T0_K"]) == 350.0 == float(ds["T0_K"])
    for p in PH:
        i = int(np.flatnonzero(ds[f"a_T_{p}"] == 350)[0])
        for k in ("a_dS_TI", "a_dS_sum", "a_sum_minus_TI", "a_sum_minus_TI_2s"):
            assert ds[f"{k}_{p}"][i] == 0.0, (p, k)


def test_committed_without_sconfig_in_the_reference(f3):
    """main.tex: "Omitting S_config(T0) shifts the beta -> alpha crossing above 1000 K, whereas
    the gamma -> beta crossing shifts by less than 1 K" (S_config(T0) = 0 for every polymorph)."""
    assert np.isnan(float(f3["no_sconfig_T0_beta_alpha_zero_K"]))
    assert float(f3["no_sconfig_T0_dF_alpha_beta_1000K"]) > 0
    shift = abs(float(f3["no_sconfig_T0_cross_gamma_beta_K"]) - float(f3["cross_gamma_beta_K"]))
    assert 0 < shift < 1


def test_committed_the_sconfig_sigma_changes_no_printed_number(f3):
    """A stated discrepancy: the 2 sigma of S(T0) of gamma and
    beta carries the package's 0.0025 J/(K mol) for S_config, while the table's caption says
    S_config has no error estimate. Taken out of the committed bands (it enters sigma_F as
    T * 0.0025 in quadrature), the crossing's 2 sigma is 13.2 K (prints 13), the lower edge
    680.3 K (prints 680), and the table's 2 sigma still print 0.03 and 0.02."""
    sig_sconf, ev = 0.5 * 0.005, 96485.33212
    t0 = _npz(T0SCAN, "si_lps_t0scan.npz")

    def drop(two_sigma, T):
        return np.sqrt((two_sigma / 2) ** 2 - (T * sig_sconf / ev * 1000) ** 2)

    # gamma -> beta: sigma of the difference without the term in gamma and beta
    T, d = f3["e_T_beta"], f3["e_dF_beta"]
    sb, sd = f3["e_own2s_beta"] / 2, t0["a_2s_beta_350"] / 2
    sg = f3["e_own2s_gamma"][np.searchsorted(f3["e_T_gamma"], T)] / 2
    np.testing.assert_array_equal(t0["a_T_beta_350"], T)
    s_mlip2 = sd ** 2 - sb ** 2 - sg ** 2
    assert np.allclose(s_mlip2, 0.1034 ** 2, rtol=1e-9)
    s_new = np.sqrt(drop(2 * sb, T) ** 2 + drop(2 * sg, T) ** 2 + s_mlip2)
    x = float(f3["cross_gamma_beta_K"])
    i = int(np.searchsorted(T, x)) - 1
    c2 = round(float(2 * np.interp(x, T, s_new) / abs((d[i + 1] - d[i]) / (T[i + 1] - T[i]))), 1)
    assert c2 == 13.2 and f"{c2:.0f}" == f"{float(f3['cross_gamma_beta_2sigma_K']):.0f}" == "13"
    # alpha - beta: only beta's own sigma carries the term (alpha's is the spread of its runs)
    Ti, di = f3["inset_T"], f3["inset_dF"]
    lo = _zero(Ti, di - 2 * drop(f3["inset_diff2s"], Ti))
    assert f"{lo:.1f}" == "680.3" and f"{lo:.0f}" == f"{float(f3['lower2s_zero_K']):.0f}" == "680"
    for p, printed in (("gamma", "0.03"), ("beta", "0.02")):
        two = float(f3[f"S_T0_2sigma_{p}"])
        assert f"{2 * np.sqrt((two / 2) ** 2 - sig_sconf ** 2):.2f}" == printed == f"{two:.2f}", p


#: tab:si_lps_ref, Supplemental_Material.tex at manuscript 2233421 (lines 1195-1197), J/(K mol)
#: per atom: S_vib^cl, S_config, S(T0), its 2 sigma; tests/figures/test_figure_si_entropy_tables.py
#: holds the drawn table to it
TABLE_LPS_REF = {"gamma": ("25.45", "0.008", "25.46", "0.03"),
                 "beta": ("26.95", "0.010", "26.96", "0.02"),
                 "alpha": ("27.38", "0.228", "27.61", "0.12")}


def test_committed_the_reference_entropies_are_the_table(f3):
    for p, (svib, sconf, s0, two_sigma) in TABLE_LPS_REF.items():
        got = (f"{float(f3[f'S_vib_cl_T0_{p}']):.2f}", f"{float(f3[f'S_config_T0_{p}']):.3f}",
               f"{float(f3[f'S_T0_{p}']):.2f}", f"{float(f3[f'S_T0_2sigma_{p}']):.2f}")
        assert got == (svib, sconf, s0, two_sigma), p
        assert float(f3[f"S_T0_{p}"]) == pytest.approx(
            float(f3[f"S_vib_cl_T0_{p}"]) + float(f3[f"S_config_T0_{p}"]), abs=1e-12)
    # alpha: "the mean of five runs"; its S_config "spans 0.10 to 0.43 J/mol_atom/K across them"
    runs = f3["alpha_sconfig_T0_runs"]
    assert int(f3["alpha_runs_T0"]) == 5 == len(runs) == len(f3["alpha_S_T0_runs"])
    assert float(f3["S_config_T0_alpha"]) == pytest.approx(runs.mean(), abs=1e-12)
    assert float(f3["S_T0_alpha"]) == pytest.approx(f3["alpha_S_T0_runs"].mean(), abs=1e-12)
    se = f3["alpha_S_T0_runs"].std(ddof=1) / np.sqrt(5)
    assert float(f3["S_T0_2sigma_alpha"]) == pytest.approx(2 * se, abs=1e-12)
    assert (f"{runs.min():.2f}", f"{runs.max():.2f}") == ("0.10", "0.43")


def test_committed_panel_b_has_the_dense_points(f3):
    """Panel b at 300-400 K every 12.5 K, then every 25 K to 800 K, for each polymorph."""
    want = np.concatenate([np.arange(300, 400.1, 12.5), np.arange(425, 800.1, 25)])
    for p in PH:
        np.testing.assert_array_equal(f3[f"b_T_{p}"], want)
        assert np.all(f3[f"b_sconfig_Li_{p}"] >= 0)


def test_committed_the_si_direct_sum_numbers(ds):
    """SI, "The direct sum against the integral": at 800 K the excess is 0.0118 +- 0.0004
    meV/atom/K in beta and 0.0152 +- 0.0014 in alpha, "which is 9.5 +- 0.3 and 12.1 +- 1.1
    meV/atom of free energy"; gamma exceeds by 0.0015 +- 0.0007; the onsets are 375 K in alpha
    and 425 K in beta; gamma and beta cross at 535 +- 8 K. "alpha lies below beta from
    396 +- 3 K" is not what the arrays give and is not held."""
    at800 = {}
    for p in PH:
        i = int(np.flatnonzero(ds[f"a_T_{p}"] == 800)[0])
        at800[p] = (float(ds[f"a_sum_minus_TI_{p}"][i]), float(ds[f"a_sum_minus_TI_2s_{p}"][i]))
    printed = {p: (f"{v:.4f}", f"{e:.4f}") for p, (v, e) in at800.items()}
    assert printed == {"beta": ("0.0118", "0.0004"), "alpha": ("0.0152", "0.0014"),
                       "gamma": ("0.0015", "0.0007")}
    for p, want in (("beta", ("9.5", "0.3")), ("alpha", ("12.1", "1.1"))):
        v, e = at800[p]
        assert (f"{800 * v:.1f}", f"{800 * e:.1f}") == want, p
    assert float(ds["a_onset_K_alpha"]) == 375 and float(ds["a_onset_K_beta"]) == 425
    x, e = float(ds["sum_cross_gamma_beta_K"]), float(ds["sum_cross_gamma_beta_2sigma_K"])
    assert (f"{x:.0f}", f"{e:.0f}") == ("535", "8")
    assert x == pytest.approx(_zero(ds["b_Tsum_beta"], ds["b_dFsum_beta"]), abs=1e-9)
    # the recorded alpha - beta crossing of the direct sum, 394.7 +- 3.5 K (not the SI's 396 +- 3)
    xa, ea = float(ds["sum_cross_beta_alpha_K"]), float(ds["sum_cross_beta_alpha_2sigma_K"])
    assert (f"{xa:.1f}", ea) == ("394.7", 3.5)


def _excess(ds, p):
    return ds[f"a_T_{p}"], ds[f"a_sum_minus_TI_{p}"], ds[f"a_sum_minus_TI_2s_{p}"]


def test_committed_the_si_sentences_on_where_the_excess_appears(ds):
    """SI: "In alpha the sum exceeds the entropy from the energy from 375 K ... In beta the
    excess appears from 500 K" (the first temperature above T0 where the excess exceeds its
    own 2 sigma); "In gamma the sum stays 0.002--0.003 meV/atom/K below the entropy from the
    energy between 600 and 750 K"."""
    for p, first in (("alpha", 375), ("beta", 500)):
        T, e, s = _excess(ds, p)
        above = T > 350
        assert float(T[above][np.flatnonzero(e[above] > s[above])[0]]) == first, p
    T, e, _ = _excess(ds, "gamma")
    m = (T >= 600) & (T <= 750)
    assert m.sum() == 7 and all(f"{v:.3f}" in ("-0.002", "-0.003") for v in e[m]), e[m]


def test_committed_both_figures_draw_one_free_energy_model(f3, ds):
    """Fig. 3e and the direct-sum figure's panel b are the same computation: the same
    curves and bands, bit for bit; and the T0-scan's 350 K column is Fig. 3e."""
    assert np.array_equal(f3["e_T_gamma"], ds["b_T_gamma"])
    assert np.array_equal(f3["e_own2s_gamma"], ds["b_own2s_gamma"])
    for p in ("beta", "alpha"):
        for k3, kd in (("e_T", "b_T"), ("e_dF", "b_dF"), ("e_own2s", "b_own2s")):
            assert np.array_equal(f3[f"{k3}_{p}"], ds[f"{kd}_{p}"]), (p, k3)
    assert f3["e_T_gamma"][0] == 300 and f3["e_T_gamma"][-1] == 800
    t0 = _npz(T0SCAN, "si_lps_t0scan.npz")
    for p in ("beta", "alpha"):
        assert np.array_equal(f3[f"e_T_{p}"], t0[f"a_T_{p}_350"])
        assert np.array_equal(f3[f"e_dF_{p}"], t0[f"a_dF_{p}_350"])
    for k3, kt in (("inset_T", "b_T_350"), ("inset_dF", "b_dF_350"), ("inset_diff2s", "b_2s_350"),
                   ("beta_alpha_zero_K", "zero_K_350"), ("lower2s_zero_K", "lower_K_350"),
                   ("cross_gamma_beta_K", "cross_K_350"), ("cross_gamma_beta_2sigma_K", "cross_2sigma_K_350")):
        assert np.array_equal(f3[k3], t0[kt]), k3


# ------------------------------------------------------------------ the drawing
def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def _band(coll):
    """(x, y_low, y_high) of a fill_between of n points: its path, unpadded."""
    v = coll.get_paths()[0].vertices
    n = (len(v) - 3) // 2
    return v[1:n + 1, 0], v[1:n + 1, 1], v[n + 2:2 * n + 2, 1][::-1]


def test_committed_fig3_each_mark_is_the_committed_array(f3):
    from matplotlib.colors import to_rgba
    from PIL import Image
    import lps_fig3 as lf
    with ps.figure_style():
        fig = _load(FIG3).figure()
        for p in PH:
            line = _by_gid(fig, f"b_{p}")
            np.testing.assert_array_equal(line.get_xdata(), f3[f"b_T_{p}"])
            np.testing.assert_array_equal(line.get_ydata(), f3[f"b_sconfig_Li_{p}"])
            assert to_rgba(line.get_color()) == to_rgba(lf.COL[p])
            # c: lambda_2..lambda_K solid / dashed / dotted, the K + 1 model's extra dash-dot
            ev = f3[f"c_eig_{p}"]
            K = ev.shape[1] + 1
            for k in range(2, K + 1):
                ln = _by_gid(fig, f"c_{p}_lam{k}")
                np.testing.assert_array_equal(ln.get_xdata(), f3[f"c_lags_ps_{p}"])
                np.testing.assert_array_equal(ln.get_ydata(), ev[:, k - 2])
                assert ln.get_linestyle() == {2: "-", 3: "--", 4: ":"}[k]
            ln = _by_gid(fig, f"c_{p}_lam{K + 1}_kp1")
            np.testing.assert_array_equal(ln.get_ydata(), f3[f"c_eig_kp1_extra_{p}"][:, 0])
            assert ln.get_linestyle() == "-." and ln.get_linewidth() == 0.6
            for T in lf.TGRAD:
                for kind in ("life", "vib"):
                    ln = _by_gid(fig, f"d_{kind}_{p}_{T}K")
                    np.testing.assert_array_equal(ln.get_xdata(), f3["d_t_ps"])
                    np.testing.assert_array_equal(ln.get_ydata(), f3[f"d_{kind}_{p}_{T}K"])
            img = _by_gid(fig, f"a_{p}").get_images()[0]
            assert np.array_equal(np.asarray(img.get_array()), np.asarray(
                Image.open(FIGURES / FIG3 / "figdata" / f"structure_{p}.png").convert("RGBA")))
        # K at 450 K: gamma 2, beta 3, alpha 4, each with one K + 1 eigenvalue
        assert [f3[f"c_eig_{p}"].shape[1] + 1 for p in PH] == [2, 3, 4]
        assert [f3[f"c_eig_kp1_extra_{p}"].shape[1] for p in PH] == [1, 1, 1]
        for p in ("beta", "alpha"):
            ln = _by_gid(fig, f"e_{p}")
            np.testing.assert_array_equal(ln.get_xdata(), f3[f"e_T_{p}"])
            np.testing.assert_array_equal(ln.get_ydata(), f3[f"e_dF_{p}"])
            x, lo, hi = _band(_by_gid(fig, f"e_band_{p}"))
            np.testing.assert_array_equal(x, f3[f"e_T_{p}"])
            np.testing.assert_array_equal(lo, f3[f"e_dF_{p}"] - f3[f"e_own2s_{p}"])
            np.testing.assert_array_equal(hi, f3[f"e_dF_{p}"] + f3[f"e_own2s_{p}"])
        x, lo, hi = _band(_by_gid(fig, "inset_band"))
        np.testing.assert_array_equal(x, f3["inset_T"])
        np.testing.assert_array_equal(lo, f3["inset_dF"] - f3["inset_diff2s"])
        np.testing.assert_array_equal(hi, f3["inset_dF"] + f3["inset_diff2s"])
        np.testing.assert_array_equal(_by_gid(fig, "inset_alpha").get_ydata(), f3["inset_dF"])
        assert list(_by_gid(fig, "inset_zero").get_xdata()) == [float(f3["beta_alpha_zero_K"])]
        assert list(_by_gid(fig, "e_T0").get_xdata()) == [350.0]
        assert _by_gid(fig, "e_cross").get_text() == "595 $\\pm$ 13 K"
        assert _by_gid(fig, "inset_zero_label").get_text() == "875 K"
        assert _by_gid(fig, "e_T0_label").get_text() == r"$T_\mathrm{0}$"
        assert [_by_gid(fig, f"letter_{c}").get_text() for c in "abcde"] == list("abcde")
        matplotlib.pyplot.close(fig)


def test_committed_directsum_each_mark_is_the_committed_array(ds):
    with ps.figure_style():
        fig = _load(DS).figure()
        for p in PH:
            for gid, key in (("a_TI", "a_dS_TI"), ("a_sum", "a_dS_sum"), ("a_diff", "a_sum_minus_TI")):
                ln = _by_gid(fig, f"{gid}_{p}")
                np.testing.assert_array_equal(ln.get_xdata(), ds[f"a_T_{p}"])
                np.testing.assert_array_equal(ln.get_ydata(), ds[f"{key}_{p}"])
            x, lo, hi = _band(_by_gid(fig, f"a_diff_band_{p}"))
            np.testing.assert_array_equal(lo, ds[f"a_sum_minus_TI_{p}"] - ds[f"a_sum_minus_TI_2s_{p}"])
            assert _by_gid(fig, f"a_onset_label_{p}").get_text() == \
                f"{float(ds[f'a_onset_K_{p}']):.0f} K"
        for p in ("beta", "alpha"):
            for gid, t, y in (("b", "b_T", "b_dF"), ("b_sum", "b_Tsum", "b_dFsum")):
                ln = _by_gid(fig, f"{gid}_{p}")
                np.testing.assert_array_equal(ln.get_xdata(), ds[f"{t}_{p}"])
                np.testing.assert_array_equal(ln.get_ydata(), ds[f"{y}_{p}"])
        assert _by_gid(fig, "a_top_beta").yaxis.label.get_text() == r"$\Delta S$ from 350 K [meV/atom/K]"
        assert [_by_gid(fig, f"letter_{c}").get_text() for c in "ab"] == ["a", "b"]
        matplotlib.pyplot.close(fig)


@pytest.mark.parametrize("directory", [FIG3, DS])
def test_committed_the_page_is_the_published_size_and_draws_without_its_fonts(
        directory, tmp_path, monkeypatch):
    """Without Nimbus Sans and Arial the page is drawn in DejaVu Sans, at the published
    page size, with one line on stderr; the face chosen is Nimbus Sans, else Arial."""
    import lps_fig3 as lf
    from matplotlib import font_manager

    def no_font(name, fallback_to_default=True, **kw):
        raise ValueError(name)

    monkeypatch.setattr(font_manager, "findfont", no_font)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    assert lf.face() == "DejaVu Sans"
    monkeypatch.undo()
    (pdf,) = _load(directory).draw(tmp_path)
    w, h = PAGE_PT[directory]
    assert f"/MediaBox [ 0 0 {w} {h} ]".encode() in pdf.read_bytes()
    ref = paper.FIGURES / "reference" / _load(directory).REFERENCE[pdf.name]
    assert f"/MediaBox [ 0 0 {w} {h} ]".encode() in ref.read_bytes()


def _render_rgba(draw):
    with ps.figure_style():
        fig = draw()
        fig.set_dpi(60)
        fig.canvas.draw()
        px = np.asarray(fig.canvas.buffer_rgba()).copy()
    matplotlib.pyplot.close(fig)
    return px


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """A figure drawn before and after the three pages renders to the same pixels, and the
    rcParams and the mathtext constants are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def other():
        fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
        ax.plot([0.1, 1, 10], [1, 0.5, 0.2])
        ax.set_xlabel(r"$\lambda_k^{2}$ and $F_\alpha - F_\beta$")
        return fig

    before_px, before = _render_rgba(other), state()
    for d in (FIG3, DS, T0SCAN):
        _load(d).draw(tmp_path / d)
        assert state() == before, d
    np.testing.assert_array_equal(_render_rgba(other), before_px)


# ------------------------------------------------------------------ arrays
#: sha256 of each committed array. A legitimate change of a file updates its pin.
ARRAYS_SHA256 = {
    "fig3_lps/figdata/fig3_lps.npz":
        "046452b471432a5f7a9b8c2ee3b60b92deb60217bb7a35fdaa6d52b1224cfe66",
    "fig3_lps/figdata/structure_gamma.png":
        "e7a53deffc0b035d05741c8c5f0f9d7733eca33fd90ea9ead8ee095b49773bf8",
    "fig3_lps/figdata/structure_beta.png":
        "54925ce7e3d2fdaa668fdabdc25f2961f7f408af3a5be4ab93285d2e4242211d",
    "fig3_lps/figdata/structure_alpha.png":
        "e14c3d7fa9c6cd766d09541a65bf7f019c812864afa61a999ef8884580e3b654",
    "si/lps_directsum/figdata/si_lps_directsum.npz":
        "f40a74d57ec7eb7bbacb4cb02d8f6879d8147dd824c0a1dda928d92dad66e01e",
    "si/lps_t0scan/figdata/si_lps_t0scan.npz":
        "33010ebc1dbf1bdda5c82bb6beaf267185e217453cdfcb08bfac330b380b6c8a",
}


def test_committed_arrays_are_the_pinned_ones():
    for rel, sha in ARRAYS_SHA256.items():
        got = hashlib.sha256((FIGURES / rel).read_bytes()).hexdigest()
        assert got == sha, rel
    assert len(ARRAYS_SHA256) == 6


#: numbers of the earlier paper (T0 = 300 K) that no file of these folders may still print
STALE = ("591", "830 K", "983", "21.41", "22.89", "23.32", "23.36", "0.0113", "0.0150",
         "from 300 K", "Table S10", "Fig. S13")


@pytest.mark.parametrize("directory", [FIG3, DS, T0SCAN, "si/tab_lps_ref"])
def test_committed_no_stale_number_remains(directory):
    import re
    for f in sorted((FIGURES / directory).rglob("*")):
        if f.suffix in (".md", ".py"):
            text = re.sub(r"\b[0-9a-f]{64}\b", "", f.read_text())   # the pins' digests
            for old in STALE:
                assert old not in text, (f.relative_to(FIGURES), old)


def test_committed_no_array_carries_a_path_or_a_name():
    """Plain keys and numbers; the renders are RGBA PNGs with no text chunk."""
    from PIL import Image
    for d, npz in ((FIG3, "fig3_lps.npz"), (DS, "si_lps_directsum.npz"), (T0SCAN, "si_lps_t0scan.npz")):
        for key, a in _npz(d, npz).items():
            assert a.dtype.kind in "if", (d, key, a.dtype)
            assert "/" not in key and key.isascii()
    for p in PH:
        png = FIGURES / FIG3 / "figdata" / f"structure_{p}.png"
        im = Image.open(png)
        assert im.mode == "RGBA" and im.size == (427, 462) and not im.info and not im.text
        raw = png.read_bytes()
        for chunk in (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"):
            assert chunk not in raw, (p, chunk)
