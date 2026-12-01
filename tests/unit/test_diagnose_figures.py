"""``entrovamp diagnose`` writes the figures a model is judged by, beside its JSON.

What is pinned here, on small synthetic caches (no data root):

* the files: every figure is a valid, non-empty PNG of the expected name in the
  folder of ``diagnosis.json``, and the JSON lists them under ``figures.written``;
  ``diagnosis.log`` has a figures section naming them;
* the switches: ``figures: false`` (or ``--no-figures``) writes none, and a value that
  is not a boolean is refused before any cache is read;
* the skip reasons: a figure that cannot be drawn (no lag scan, own-motion check off,
  no lag for the CK test) is listed under ``figures.skipped`` with why, and so is a
  plotting error, which never fails the diagnosis;
* the quantities the figures read that the diagnosis did not hold before (the CK
  test, the populations against time, the per-atom label entropies) are in the JSON,
  and the CK computation is right on a chain whose transition matrix is known;
* redrawing from an existing ``diagnosis.json``: the figures that need only the JSON,
  and the per-atom figure when the encode cache it names is still there;
* nothing the diagnosis reported before changes when the figures are drawn.
"""
import json

import numpy as np
import pytest

from entrovamp.diagnose import format_diagnosis_log, run_diagnose
from entrovamp.states.transition import (chapman_kolmogorov, hard_transition_matrix,
                                         soft_transition_matrix)

PNG = b"\x89PNG\r\n\x1a\n"
T_TRUE = np.array([[0.90, 0.08, 0.02],
                   [0.05, 0.90, 0.05],
                   [0.02, 0.08, 0.90]])
SCAN = {"lag_scan": {"lag_min": 2, "lag_max": 40, "n": 8}, "dt_ps": 0.01}
JSON_ONLY = ("lag_scan_eigenvalues", "implied_timescales", "state_populations",
             "ck_test")


def _chain(T_mat, n_frames, n_atoms, seed=0):
    """``n_atoms`` independent realisations of the Markov chain ``T_mat``."""
    rng = np.random.default_rng(seed)
    K = T_mat.shape[0]
    cum = np.cumsum(T_mat, axis=1)
    lab = np.empty((n_frames, n_atoms), dtype=np.int64)
    lab[0] = rng.integers(0, K, n_atoms)
    for t in range(1, n_frames):
        u = rng.random(n_atoms)
        lab[t] = (u[:, None] > cum[lab[t - 1]]).sum(axis=1)
    return lab


def _soft(labels, K, seed=1, sharp=0.7):
    """Soft assignments whose argmax is ``labels``: ``sharp`` on the label plus a
    random share of the remaining weight spread over all K states."""
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(K), size=labels.shape) * (1.0 - sharp)
    np.put_along_axis(probs, labels[..., None],
                      np.take_along_axis(probs, labels[..., None], -1) + sharp, -1)
    return probs.astype(np.float32)


def _cache(tmp_path, probs, name="run", element="Ag"):
    run = tmp_path / name
    run.mkdir(parents=True, exist_ok=True)
    n_frames, n_atoms, _ = probs.shape
    np.savez(run / "probs.npz",
             **{f"probs__{element}": probs.astype(np.float32),
                "traj_lengths": np.array([n_frames]),
                "element_symbols": np.array([element]),
                "n_per_e_keys": np.array([element]),
                "n_per_e_values": np.array([n_atoms])})
    return {"run_dir": str(run), "element": element}


def _diagnosis(tmp_path, *, n_frames=600, n_atoms=6, out="diag/diagnosis.json",
               **extra):
    lab = _chain(T_TRUE, n_frames, n_atoms)
    cfg = {**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.3, "sieve_frames": 400,
           "diagnose_out": str(tmp_path / out), **SCAN, **extra}
    return run_diagnose(cfg), tmp_path / out


def _is_png(path):
    return path.is_file() and path.stat().st_size > 1000 and \
        path.read_bytes()[:8] == PNG


# ------------------------------------------------------------- the CK computation
def test_ck_on_a_known_chain_estimates_the_powers_of_its_matrix():
    """One-hot labels of a long chain: the soft estimate is the count matrix, the
    estimate at n lags tracks T^n, and the prediction is T(lag)^n exactly."""
    lab = _chain(T_TRUE, 4000, 50, seed=3)
    probs = np.eye(3)[lab]
    ck = chapman_kolmogorov(probs, lag=1, n_max=5)
    assert list(ck["ns"]) == [1, 2, 3, 4, 5]
    assert ck["estimated"].shape == ck["predicted"].shape == (5, 3, 3)
    base = soft_transition_matrix(probs, 1)
    np.testing.assert_allclose(ck["estimated"][0], base)
    np.testing.assert_allclose(ck["predicted"][0], base)
    for i, n in enumerate(ck["ns"]):
        np.testing.assert_allclose(ck["predicted"][i], np.linalg.matrix_power(base, n),
                                   atol=1e-12)
        np.testing.assert_allclose(ck["estimated"][i],
                                   hard_transition_matrix(lab, int(n), K=3), atol=1e-6)
        # a Markov chain passes its own CK test, to sampling error
        np.testing.assert_allclose(ck["estimated"][i], np.linalg.matrix_power(T_TRUE, n),
                                   atol=0.01)


def test_ck_on_a_chain_that_is_not_markov_at_the_lag_fails_the_prediction():
    """Labels that hold for exactly 3 frames then switch: T(1)^3 decays, the real
    three-lag matrix is the switch itself. The test is what shows the difference."""
    lab = (np.arange(600)[:, None] // 3 + np.arange(4)[None]) % 2
    ck = chapman_kolmogorov(np.eye(2)[lab], lag=1, n_max=3)
    assert abs(ck["estimated"][2][0, 0] - ck["predicted"][2][0, 0]) > 0.3


def test_ck_stops_at_the_multiples_that_fit_in_the_window():
    probs = np.eye(2)[_chain(np.array([[0.9, 0.1], [0.1, 0.9]]), 25, 3)]
    ck = chapman_kolmogorov(probs, lag=6, n_max=5)
    assert list(ck["ns"]) == [1, 2, 3, 4]              # 5 x 6 = 30 > 24
    ck = chapman_kolmogorov(probs, lag=30, n_max=5)
    assert len(ck["ns"]) == 0 and ck["estimated"].shape == (0, 2, 2)


# ------------------------------------------------------------------- the files
def test_every_figure_is_written_beside_the_json_and_listed(tmp_path):
    rep, out = _diagnosis(tmp_path)
    figs = rep["figures"]
    names = {f"{kind}_Ag.png" for kind in ("per_atom_states", *JSON_ONLY)}
    assert set(figs["written"]) == names
    for name in names:
        assert _is_png(out.parent / name), name
    # own motion is not switched on for this element: skipped, with why
    assert set(figs["skipped"]) == {"own_motion"}
    assert "own-motion check" in figs["skipped"]["own_motion"]
    written = json.loads(out.read_text())
    assert written["figures"] == figs
    log = out.with_suffix(".log").read_text()
    assert "  Plots  " in log
    for name in names:
        assert name in log


def test_the_quantities_the_figures_read_are_in_the_json(tmp_path):
    rep, out = _diagnosis(tmp_path)
    ck = rep["ck_test"]
    assert ck["lag_frames"] == 2 and ck["window"] == "report"
    assert ck["frames"] == [180, 600]
    assert len(ck["ns"]) == len(ck["estimated"]) == len(ck["predicted"]) == 5
    assert np.asarray(ck["estimated"]).shape == (5, 3, 3)
    pops = rep["populations_by_time"]
    hard, soft = np.asarray(pops["hard"]), np.asarray(pops["soft"])
    assert hard.shape == soft.shape and hard.shape[1] == 3
    np.testing.assert_allclose(hard.sum(axis=1), 1.0, atol=1e-5)    # rounded, 6 sig.
    np.testing.assert_allclose(soft.sum(axis=1), 1.0, atol=1e-5)
    assert pops["block_edges_frames"][0] == 0 and pops["block_edges_frames"][-1] == 600
    pa = rep["per_atom_states"]
    assert pa["n_locked"] + pa["n_partial"] + pa["n_full"] == 6
    assert pa["frames"] == [0, 600] and pa["stride"] >= 1
    assert json.loads(out.read_text())["ck_test"] == ck


def test_drawing_the_figures_changes_nothing_the_diagnosis_reported(tmp_path):
    on, _ = _diagnosis(tmp_path, out="on/diagnosis.json")
    off, _ = _diagnosis(tmp_path, out="off/diagnosis.json", figures=False)
    added = {"figures", "ck_test", "populations_by_time", "per_atom_states"}
    skip = {"written_to", "log_written_to", "run_dir", "probs_file", "run_folder",
            "provenance", "checkpoint"}
    assert set(on) - set(off) == added - {"figures"}
    for key in set(off) - skip - {"figures"}:
        assert on[key] == off[key], key


def test_the_per_atom_counts_tell_locked_atoms_from_flickering_ones(tmp_path):
    """Three atoms that never leave state 0, three that flicker between 1 and 2 at
    random: 3 locked, 3 partial (ln 2 is above 0.1 ln 3 and below 0.9 ln 3)."""
    rng = np.random.default_rng(0)
    lab = np.zeros((500, 6), dtype=np.int64)
    lab[:, 3:] = rng.integers(1, 3, size=(500, 3))
    cfg = {**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.0, "sieve_frames": 500,
           "diagnose_out": str(tmp_path / "d" / "diagnosis.json"), **SCAN}
    pa = run_diagnose(cfg)["per_atom_states"]
    assert (pa["n_locked"], pa["n_partial"], pa["n_full"]) == (3, 3, 0)
    assert pa["H_a_mean"] == pytest.approx(np.log(2) / 2, abs=0.01)


def test_a_long_trajectory_is_subsampled_and_the_stride_is_stated(tmp_path):
    from entrovamp import diagnose_figures as df
    rep, _ = _diagnosis(tmp_path, n_frames=3000, n_atoms=2)
    assert rep["per_atom_states"]["stride"] == max(1, 3000 // df.MAX_FRAMES_SHOWN)
    pa = df.per_atom_states(np.zeros((3000, 2), dtype=np.int64), 3, n_show=100)
    assert pa["stride"] == 30 and pa["raster"].shape == (2, 100)


def test_figures_false_writes_none(tmp_path):
    rep, out = _diagnosis(tmp_path, figures=False)
    assert rep["figures"] == {"off": True, "written": [], "skipped": {}}
    assert sorted(p.name for p in out.parent.iterdir()) == ["diagnosis.json",
                                                            "diagnosis.log"]
    assert "ck_test" not in rep


@pytest.mark.parametrize("value", ["no", 0, 1, [True]])
def test_a_figures_value_that_is_not_a_boolean_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="figures"):
        _diagnosis(tmp_path, figures=value)


def test_without_an_output_nothing_is_drawn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lab = _chain(T_TRUE, 300, 4)
    rep = run_diagnose({**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.3,
                        "sieve_frames": 200, **SCAN})
    assert "written_to" not in rep and "figures" not in rep
    assert not list(tmp_path.rglob("*.png"))


def test_another_json_name_prefixes_the_figures_with_its_stem(tmp_path):
    """Several diagnoses of one element share a folder when each is named after its
    config (diagnose/entropy_<phase>.json); the stem keeps their figures apart."""
    rep, out = _diagnosis(tmp_path, out="diagnose/entropy_hcp.json")
    assert "entropy_hcp_per_atom_states_Ag.png" in rep["figures"]["written"]
    assert _is_png(out.parent / "entropy_hcp_ck_test_Ag.png")


# ------------------------------------------------------------------ skip reasons
def test_without_a_lag_scan_the_scan_figures_are_skipped_with_why(tmp_path):
    lab = _chain(T_TRUE, 600, 4)
    cfg = {**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.3, "sieve_frames": 400,
           "diagnose_out": str(tmp_path / "d" / "diagnosis.json")}
    rep = run_diagnose(cfg)
    sk = rep["figures"]["skipped"]
    for kind in ("lag_scan_eigenvalues", "implied_timescales", "ck_test"):
        assert "lag_scan" in sk[kind], (kind, sk[kind])
    assert "per_atom_states_Ag.png" in rep["figures"]["written"]
    assert "state_populations_Ag.png" in rep["figures"]["written"]
    log = (tmp_path / "d" / "diagnosis.log").read_text()
    assert "skipped lag_scan_eigenvalues" in log


def test_without_a_lag_scan_the_ck_test_uses_the_training_lag(tmp_path):
    lab = _chain(T_TRUE, 600, 4)
    cfg = {**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.3, "sieve_frames": 400,
           "diagnose_out": str(tmp_path / "d" / "diagnosis.json")}
    (tmp_path / "run" / "training_config.yaml").write_text("data: {lag: 3}\n")
    rep = run_diagnose(cfg)
    assert rep["ck_test"]["lag_frames"] == 3
    assert "ck_test_Ag.png" in rep["figures"]["written"]


def test_a_plotting_error_leaves_the_diagnosis_intact(tmp_path, monkeypatch):
    from entrovamp import diagnose_figures as df

    def boom(*a, **k):
        raise RuntimeError("synthetic plotting failure")
    monkeypatch.setattr(df, "plot_ck_test", boom)
    rep, out = _diagnosis(tmp_path)
    assert "synthetic plotting failure" in rep["figures"]["skipped"]["ck_test"]
    assert "ck_test_Ag.png" not in rep["figures"]["written"]
    assert "per_atom_states_Ag.png" in rep["figures"]["written"]
    assert json.loads(out.read_text())["usable"] == rep["usable"]
    assert "synthetic plotting failure" in out.with_suffix(".log").read_text()


def test_a_failure_to_compute_figure_data_leaves_the_diagnosis_intact(tmp_path,
                                                                       monkeypatch):
    from entrovamp import diagnose_figures as df

    def boom(*a, **k):
        raise MemoryError("synthetic")
    monkeypatch.setattr(df, "per_atom_states", boom)
    rep, out = _diagnosis(tmp_path)
    assert "synthetic" in rep["figures"]["skipped"]["per_atom_states"]
    assert out.is_file() and "lag_scan_eigenvalues_Ag.png" in rep["figures"]["written"]


# ------------------------------------------------------------------- own motion
def test_the_own_motion_figure_is_drawn_where_the_check_ran(tmp_path):
    from test_own_motion_gate import SCAN as OM_SCAN
    from test_own_motion_gate import _spec, _write, split_family
    lab, pos, K = split_family()
    cfg = {**_write(tmp_path, lab, pos, K), **OM_SCAN,
           "diagnose_out": str(tmp_path / "d" / "diagnosis.json")}
    rep = run_diagnose(cfg, spec=_spec(), phase="p")
    assert rep["own_motion"]["status"] == "ran"
    assert "own_motion_S.png" in rep["figures"]["written"]
    assert _is_png(tmp_path / "d" / "own_motion_S.png")


# ---------------------------------------------------------------------- redraw
def test_redraw_from_the_json_alone(tmp_path):
    from entrovamp.diagnose_figures import redraw_figures
    rep, out = _diagnosis(tmp_path)
    for p in out.parent.glob("*.png"):
        p.unlink()
    (tmp_path / "run" / "probs.npz").unlink()           # the encode cache is gone
    res = redraw_figures(out)
    assert set(res["written"]) == {f"{k}_Ag.png" for k in JSON_ONLY}
    assert "encode cache" in res["skipped"]["per_atom_states"]
    for name in res["written"]:
        assert _is_png(out.parent / name)


def test_redraw_draws_the_per_atom_figure_when_the_cache_is_there(tmp_path):
    from entrovamp.diagnose_figures import redraw_figures
    rep, out = _diagnosis(tmp_path)
    (out.parent / "per_atom_states_Ag.png").unlink()
    res = redraw_figures(out)
    assert "per_atom_states_Ag.png" in res["written"]
    assert _is_png(out.parent / "per_atom_states_Ag.png")


def test_the_log_renders_a_report_written_before_figures_existed(tmp_path):
    rep, _ = _diagnosis(tmp_path, figures=False)
    old = {k: v for k, v in rep.items() if k != "figures"}
    assert "(this report has no figures record)" in format_diagnosis_log(old)


# ------------------------------------------------------------------------- CLI
def _cli_config(tmp_path, extra=""):
    import yaml
    lab = _chain(T_TRUE, 400, 4)
    cfg = {**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.3, "sieve_frames": 300,
           "diagnose_out": str(tmp_path / "d" / "diagnosis.json"), **SCAN}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_the_cli_no_figures_flag(tmp_path, capsys):
    from entrovamp.cli import main
    path = _cli_config(tmp_path)
    assert main(["diagnose", "-c", str(path), "--no-figures"]) == 0
    assert not list((tmp_path / "d").glob("*.png"))
    assert main(["diagnose", "-c", str(path)]) == 0
    text = capsys.readouterr().out
    assert "figures: 5 written" in text
    assert len(list((tmp_path / "d").glob("*.png"))) == 5


def test_the_cli_figures_only_redraws_from_the_json(tmp_path, capsys):
    from entrovamp.cli import main
    path = _cli_config(tmp_path)
    assert main(["diagnose", "-c", str(path)]) == 0
    for p in (tmp_path / "d").glob("*.png"):
        p.unlink()
    capsys.readouterr()
    assert main(["diagnose", "--figures-only", str(tmp_path / "d" / "diagnosis.json")]) == 0
    text = capsys.readouterr().out
    assert "ck_test_Ag.png" in text
    assert len(list((tmp_path / "d").glob("*.png"))) == 5


def test_the_cli_wants_a_config_or_a_json(tmp_path):
    from entrovamp.cli import main
    with pytest.raises(SystemExit):
        main(["diagnose"])


def test_the_ck_test_is_at_the_training_lag_when_it_is_known(tmp_path):
    """The research code ran the CK test at the training lag; lag_min is the fallback
    when the run folder names none."""
    lab = _chain(T_TRUE, 600, 4)
    cfg = {**_cache(tmp_path, _soft(lab, 3)), "start_frac": 0.3, "sieve_frames": 400,
           "diagnose_out": str(tmp_path / "d" / "diagnosis.json"), **SCAN}
    (tmp_path / "run" / "training_config.yaml").write_text("data: {lag: 3}\n")
    ck = run_diagnose(cfg)["ck_test"]
    assert ck["lag_frames"] == 3 and "training lag" in ck["lag_from"]
    (tmp_path / "run" / "training_config.yaml").unlink()
    ck = run_diagnose(cfg)["ck_test"]
    assert ck["lag_frames"] == 2 and ck["lag_from"] == "lag_scan.lag_min"


def test_log_false_writes_the_json_alone(tmp_path):
    rep, out = _diagnosis(tmp_path, log=False, figures=False)
    assert out.is_file() and not out.with_suffix(".log").exists()
    assert "log_written_to" not in rep
    with pytest.raises(ValueError, match="log must be true or false"):
        _diagnosis(tmp_path, log="no")


def test_the_cli_no_entropy_flag(tmp_path):
    from entrovamp.cli import main
    path = _cli_config(tmp_path)
    assert main(["diagnose", "-c", str(path), "--no-figures", "--no-entropy"]) == 0
    rep = json.loads((tmp_path / "d" / "diagnosis.json").read_text())
    assert rep["entropy"]["status"] == "not computed"
    assert "entropy: false" in rep["entropy"]["reason"]
    with pytest.raises(SystemExit):
        main(["diagnose", "-c", str(path), "--no-entropy", "--recompute-entropy"])


def test_figures_only_names_every_flag_it_refuses(tmp_path, capsys):
    from entrovamp.cli import main
    for flag in ("--no-figures", "--no-entropy", "--recompute-entropy"):
        with pytest.raises(SystemExit):
            main(["diagnose", "--figures-only", str(tmp_path / "x.json"), flag])
        err = capsys.readouterr().err
        for name in ("-c", "--set", "--no-figures", "--no-entropy",
                     "--recompute-entropy"):
            assert name in err, (flag, name, err)


def test_a_passed_spectral_gap_line_does_not_say_fails():
    """The gap line states the limit; the verdict is verdict_line's alone."""
    from entrovamp.diagnose import _gap_summary
    check = {"status": "passed", "gap_max": 200.0, "gap_index": 2,
             "eigenvalues": [1.0, 0.9, 0.8], "timescales_ps": [3.0, 2.0],
             "ratios": [1.5], "largest_ratio": 1.5}
    line = _gap_summary(check, 3, ".3g")
    assert "fails" not in line and "limit gap_max 200" in line


def test_with_no_lag_at_or_below_tmax_the_timescales_show_the_first_lag(tmp_path):
    """The spectral-gap check reads the scan's first lag whatever tmax is, so its
    figure draws that lag alone, and says so, rather than being skipped. The
    diagnosis refuses such a scan (the over-split rule would have nothing to read), so
    the report is edited after it: a JSON from elsewhere can hold one."""
    from entrovamp import diagnose_figures as df
    rep, out = _diagnosis(tmp_path)
    scan = rep["lag_scan"]
    scan["tmax_ps"] = scan["lags_ps"][0] / 2.0
    drawn = df.draw_figures(rep, out, kinds=("implied_timescales",))
    assert drawn["skipped"] == {} and len(drawn["written"]) == 1
    fig = df.plot_implied_timescales(rep, tmp_path / "ts.png")
    ax = fig.axes[0]
    title = ax.get_title(loc="left")
    n = len(scan["lags_ps"])
    assert f"only the first of the {n}" in title and "spectral-gap check reads" in title
    curves = [ln for ln in ax.get_lines() if ln.get_label().startswith("$t_")]
    assert curves and all(len(ln.get_xdata()) == 1 for ln in curves)
    assert all(ln.get_xdata()[0] == pytest.approx(scan["lags_ps"][0]) for ln in curves)
    lo, hi = ax.get_xlim()
    assert lo < scan["lags_ps"][0] < hi


def test_the_population_bars_state_the_report_windows_step(tmp_path):
    """The bars are the state table's numbers; with a stride they come from every
    step-th frame of the report window, and the figure says which."""
    from entrovamp import diagnose_figures as df
    rep, _ = _diagnosis(tmp_path, stride=2)
    rw = rep["windows"]["report"]
    assert rw["step"] == 2
    fig = df.plot_state_populations(rep, tmp_path / "p.png")
    span = f"report window [{rw['start']}, {rw['stop']}), every 2nd frame"
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles.count(span) == 2, titles
    assert span in fig._suptitle.get_text()
    rep1, _ = _diagnosis(tmp_path / "unstrided")
    fig = df.plot_state_populations(rep1, tmp_path / "p1.png")
    assert "every" not in " ".join(ax.get_title() for ax in fig.axes)


def test_a_bar_value_on_the_uniform_line_stays_legible(tmp_path):
    """Each bar value has an opaque white ground drawn above the dotted 1/K line, so
    where the line passes through a value (alpha AgI: 0.148, 0.139 at 1/K = 0.2) it is
    broken under the digits."""
    from matplotlib.colors import to_rgba
    from entrovamp import diagnose_figures as df
    rep, _ = _diagnosis(tmp_path)
    fig = df.plot_state_populations(rep, tmp_path / "p.png")
    bar_panels = [ax for ax in fig.axes if ax.get_title().startswith("report window")]
    assert len(bar_panels) == 2
    K = rep["K"]
    for bx in bar_panels:
        uniform = [ln for ln in bx.get_lines()
                   if list(ln.get_ydata()) == [1.0 / K, 1.0 / K]]
        assert len(uniform) == 1
        values = [t for t in bx.texts]
        assert len(values) == K
        for t in values:
            patch = t.get_bbox_patch()
            assert patch is not None and to_rgba(patch.get_facecolor()) == to_rgba("white")
            assert t.get_zorder() > uniform[0].get_zorder()


def test_a_report_without_windows_leaves_no_empty_title_line(tmp_path):
    from entrovamp import diagnose_figures as df
    rep, _ = _diagnosis(tmp_path)
    rep = dict(rep)
    rep.pop("windows")
    for kind in ("lag_scan_eigenvalues", "implied_timescales"):
        fig = getattr(df, f"plot_{kind}")(rep, tmp_path / f"{kind}.png")
        lines = fig.axes[0].get_title(loc="left").split("\n")
        assert all(ln.strip() for ln in lines), (kind, lines)
        assert "every cached frame" in lines[0]
        assert not any("windows are" in ln for ln in lines)


def test_a_sparse_states_line_is_drawn_alike_in_both_panels_and_the_legend(tmp_path):
    """State 0 is empty in some blocks of the hard panel only: it gets markers in
    both panels, and the one legend's handle matches them."""
    import copy
    from entrovamp import diagnose_figures as df
    rep, _ = _diagnosis(tmp_path)
    rep = copy.deepcopy(rep)
    hard = rep["populations_by_time"]["hard"]
    for b in (2, 5):
        hard[b][0] = 0.0
    assert all(row[0] > 0 for row in rep["populations_by_time"]["soft"])
    fig = df.plot_state_populations(rep, tmp_path / "p.png")
    panels = [ax for ax in fig.axes if ax.get_title(loc="left").endswith("window edges)")]
    assert len(panels) == 2
    leg = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    assert len(leg) == 1
    handles = {t.get_text(): h for t, h in zip(leg[0].get_texts(), leg[0].legend_handles)}
    for k in range(rep["K"]):
        lines = [ln for ax in panels for ln in ax.get_lines()
                 if ln.get_label().startswith(f"state {k}")]
        assert len(lines) == 2
        markers = {ln.get_marker() for ln in lines}
        assert len(markers) == 1, (k, markers)
        handle = next(h for name, h in handles.items() if name.startswith(f"state {k}"))
        assert handle.get_marker() == markers.pop()
    marked = [ln for ln in panels[1].get_lines() if ln.get_label() == "state 0"]
    assert marked[0].get_marker() == "o"
