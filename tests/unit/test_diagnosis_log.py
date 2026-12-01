"""diagnosis.log: the run folder's one log, in the form of the research ``run.log``.

It is rendered from the report dict by one formatter, ``format_diagnosis_log``, and
written beside the JSON by ``run_diagnose``, so the two cannot disagree. Checked here
on a constructed report (the research log's sections in order; every number in the log
comes from the dict; a failing gate reads as failing; an eigenvalue check that did not
run is never printed as passed; S_loc is reported at the GIVEN m, marked in the m-table,
and nothing is called a scan minimum) and end to end on the bundled ``data/tiny`` cache,
where ``diagnose`` computes the entropy itself (computed, reused, recomputed, skipped,
without geometry). Bare clone throughout.
"""
from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import pytest

from entrovamp.diagnose import format_diagnosis_log, run_diagnose
from entrovamp import runs

REPO = Path(__file__).resolve().parents[2]
TINY = REPO / "data" / "tiny" / "agi_hcp_400K"


def _report() -> dict:
    """A report with distinctive numbers, in the shape run_diagnose returns."""
    return {
        "run_folder": "/runs/gamma_600K_K2", "run_dir": "/runs/gamma_600K_K2",
        "element": "Li", "frozen_elements": [], "K": 2, "N": 192,
        "n_frames_cached": 833334, "report_window": [100000, 833334, 1],
        "n_frames_reported": 733334,
        "checkpoint": {"name": "best-epoch049-loss-1.9868.ckpt", "dir": "/runs/x/models",
                       "loss": -1.9868, "tied": ["best-epoch048-loss-1.9868.ckpt"],
                       "tie_rule": "2 checkpoints share the best loss -1.9868; pick_best "
                                   "takes the earliest epoch", "encoded_with": None,
                       "warning": None, "chosen_by": "pick_best", "note": "..."},
        "provenance": {"package": "entrovamp", "version": "0.1.0",
                       "git_commit": "abc123def456", "dirty": True, "date": "2026-11-14T20:00:00+08:00"},
        "trajectory": {"files": ["/d/traj_c1.npz", "/d/traj_c2.npz"],
                       "frames_per_file": [416667, 416667], "n_atoms": 512,
                       "n_frames": 833334, "dt_ps": 0.006, "traj_lengths": [833334],
                       "encoded_from": None, "cell_max_deviation_A": 0.421337,
                       "mic_radius_A": 7.754312},
        "model": {"elements": {"Li": {"N": 192, "K": 2}}, "encoded_with": None},
        "windows": {
            "report": {"start": 100000, "stop": 833334, "step": 1, "n_frames": 733334,
                       "ps": [600.0, 5000.004]},
            "decision": {"start": 0, "stop": 233333, "step": 1, "n_frames": 233333,
                         "is_report_window": False, "ps": [0.0, 1399.998]}},
        "states": {"counts": [488931, 244403], "occupancy": [0.66671, 0.33329],
                   "soft_weight": [0.66543, 0.33457], "min_occupancy": 0.33329,
                   "rare_threshold": 0.01, "rare_states": [], "rare_bound_J_per_K_mol": [],
                   "empty_states": []},
        "confidence": {"c_norm": 0.99976, "conf_med": 0.99988, "conf_thresh": 0.07,
                       "default": True, "passes": True, "n_mobile": 191, "n_locked": 1,
                       "locked_frac": 0.01, "window": "report", "reason": None},
        "sieve": {"frames": 233333, "S_pool_nats": 0.6365, "S_atom_nats": 0.1067,
                  "delta_nats": 0.5916, "delta_J_per_K_mol": 4.918507,
                  "ratio": 0.929395, "threshold": 0.003, "floor_J_per_K_mol": 0.01,
                  "thresholds_default": True, "ratio_over_threshold": 309.798,
                  "delta_over_floor": 491.8507, "binding_gate": "relative",
                  "regime": "non-exchangeable", "window": "separate"},
        "cn": {"cn_first_shell": 7, "spec_first_shell_cn": 8, "is_a_diagnostic": True},
        "lag_scan": {
            "lags_frames": [30, 300, 3000], "lags_ps": [0.18, 1.8, 18.0],
            "eig": [[1.0, 0.993306], [1.0, 0.934177], [1.0, 0.511382]],
            "min_eig": 0.934177, "min_eig_lag_ps": 1.8, "oversplit": False,
            "spectral_gaps": [1.006742], "thresh": -0.02, "tmax_ps": 10.0,
            "n_trajectories": 1, "dense_upto_frames": None,
            "dense_upto_frames_effective": None, "n_lags_upto_tmax": 2,
            "n_lags_below_thresh": 0},
        "markov_by_window": {
            "lag_frames": 30, "lag_ps": 0.18, "training_lag": 30, "warning": None,
            "stride_applied": False,
            "decision": {"frames": [0, 233333], "eig": [1.0, 0.993518],
                         "timescales_frames": [None, 4612.93], "timescales_ps": [None, 27.6776],
                         "vamp2": 1.987072},
            "after_decision": {"frames": [233333, 833334], "eig": [1.0, 0.993223],
                               "timescales_frames": [None, 4411.94],
                               "timescales_ps": [None, 26.4716], "vamp2": 1.986488},
            "report": {"frames": [100000, 833334], "eig": [1.0, 0.993258],
                       "timescales_frames": [None, 4434.81], "timescales_ps": [None, 26.6089],
                       "vamp2": 1.986557},
            "vampe": {"estimate": "decision", "score": "after_decision", "value": 1.986479}},
        "entropy": {"status": "computed", "reason": None, "m_given": 8,
                    "m_source": "spec",
                    "path": "/runs/gamma_600K_K2/entropy/entropy_Li.json",
                    "S_pool": 5.291986, "S_atom": 0.887118, "S_loc": 0.115043,
                    "S_config": 0.115043, "estimator": "S_loc", "m": 8,
                    "mm": 1.9748e-05, "gated_out": False,
                    "regime": "non-exchangeable", "sieve_ratio": 0.929395,
                    "sieve_thresh": 0.003, "sieve_floor_J": 0.01,
                    "sieve_window": "separate",
                    "sieve_frames": 233333, "window": [100000, 833334, 1], "T": 733334,
                    "units": "J/(K mol)",
                    "m_scan": [{"m": 2, "S_loc": 0.329071, "mm": 1e-7},
                               {"m": 8, "S_loc": 0.115043, "mm": 1.9748e-05},
                               {"m": 12, "S_loc": 0.860412, "mm": 4.1e-05}],
                    "r_scan_max": 9.360613, "r_mic_exact": 7.754312},
        "gate": {"passes": True, "failed": [], "checks": {
            "oversplit": {"status": "passed", "reason": "lambda_K stays >= ..."},
            "confidence": {"status": "passed", "reason": "c_norm 1.000 >= 0.07"}}},
        "usable": True,
        "written_to": "/runs/gamma_600K_K2/diagnose/diagnosis.json",
        "log_written_to": "/runs/gamma_600K_K2/diagnose/diagnosis.log",
    }


def _numbers(text: str) -> list[str]:
    return re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", text)


def _flat(text: str) -> str:
    return " ".join(text.split())


#: The research run.log's sections, in its order, as this log names them.
SECTIONS = ("ENTROVAMP DIAGNOSIS", "─── Encoding", "─── Windows", "ELEMENT: Li",
            "VAMP / Markov-quality statistics", "  Regime  (", "  Geometry  ",
            "  S_loc  (", "  Summary  (", "  Plots  ", "  Done  ")


def test_every_section_in_order():
    log = format_diagnosis_log(_report())
    pos = [log.index(h) for h in SECTIONS]
    assert pos == sorted(pos), pos
    assert log.rstrip().splitlines()[-3].startswith("VERDICT:")


def test_the_regime_section_is_the_gate_then_the_sieve_then_the_verdict():
    log = format_diagnosis_log(_report())
    regime = log[log.index("  Regime  ("):log.index("  Geometry  ")]
    order = ["state checks (each decisive)", "eigenvalue check (soft T(tau))",
             "occupancy on the report window", "confidence: c_norm",
             "exchangeability decision", "regime: NON-EXCHANGEABLE", "verdict: USABLE"]
    pos = [regime.index(h) for h in order]
    assert pos == sorted(pos), pos


def test_s_loc_is_at_the_given_m_and_nothing_is_a_scan_minimum():
    """The entropy report contract: the m-table is information, the GIVEN m is marked,
    and no line calls any value a scan minimum or primary by minimum; no S_cell,
    S_comb or S_emp."""
    rep = _report()
    log = format_diagnosis_log(rep)
    row = next(line for line in log.splitlines() if "<- reported (m given)" in line)
    assert re.match(r"^\s*│\s+8\s+│\s+0\.115043\s", row), row
    assert sum("<- reported" in line for line in log.splitlines()) == 1
    for bad in ("scan min", "scan-min", "scanmin", "PRIMARY", "S_cell", "S_comb",
                "S_emp", "Unit-cell"):
        assert bad not in log, bad
    flat = _flat(log)
    assert "m = 8 given by the system spec's first_shell_cn" in flat
    assert "reported: S_config = 0.115043 (S_loc at m = 8)" in flat


def test_the_summary_numbers_are_the_jsons():
    rep = _report()
    summary = format_diagnosis_log(rep).split("  Summary  (")[1].split("  Plots  ")[0]
    ent = rep["entropy"]
    for key in ("S_pool", "S_atom", "S_loc", "sieve_ratio"):
        assert f"{ent[key]:.6f}" in summary, key
    assert "1.97e-05" in summary and "threshold 0.003 -> non-exchangeable" in summary
    assert "reported: S_config = 0.115043 (S_loc at m = 8)" in summary


def test_the_summary_says_which_window_and_rule_each_count_uses():
    """Two "locked" counts with different rules and windows, and a sieve ratio from the
    decision window inside a box titled "report window": each line says which."""
    rep = _report()
    rep["per_atom_states"] = {"frames": 100, "stride": 1, "n_show": 100,
                              "H_a_mean": 0.155, "n_locked": 3, "n_partial": 5,
                              "n_full": 0, "classes": "H_a in nats per atom over every "
                              "frame: locked below 0.1 ln K, full at or above 0.9 ln K, "
                              "partial in between", "order": "dominant state, then H_a"}
    summary = format_diagnosis_log(rep).split("  Summary  (")[1].split("  Plots  ")[0]
    flat = _flat(summary.replace("│", " "))
    lf = rep["confidence"].get("locked_frac", 0.01)
    assert f"H_a < {lf:g} ln K on the report window" in flat
    assert "locked below 0.1 ln K, full at or above 0.9 ln K" in flat
    sv = rep["entropy"]
    assert (f"sieve on the decision window ({sv['sieve_frames']:,} frames): ratio"
            in flat), flat


def _with_ck(warning):
    rep = _report()
    rep["written_to"] = "/runs/gamma_600K_K2/diagnose/diagnosis.json"
    rep["figures"] = {"written": ["ck_test_Li.png"], "skipped": {}}
    rep["ck_test"] = {"status": "ran", "lag_frames": 30,
                      "lag_from": "the training lag (data.lag of training_config.yaml)",
                      "dt_ps": 0.006, "lag_ps": 0.18, "warning": warning,
                      "window": "report", "frames": [100000, 833334],
                      "ns": [1, 2, 3], "lags_frames": [30, 60, 90],
                      "max_abs_difference": 0.0123}
    plots = format_diagnosis_log(rep).split("  Plots  ")[1].split("  Done  ")[0]
    return _flat(plots)


def test_the_log_carries_the_ck_tests_warning_when_trajectories_are_pooled():
    """The CK test's own record says when several trajectories were read as one; the
    one log prints it where the CK figure is listed, as the JSON and the warning do."""
    msg = ("the encode cache holds 4 trajectories end to end; the CK test treats them "
           "as one, so lagged pairs that cross a trajectory boundary enter T(n tau) "
           "and T(tau)")
    plots = _with_ck(msg)
    assert "CK test: lag 30 frames (0.18 ps)" in plots, plots
    assert "max |estimated - predicted| = 0.0123" in plots
    assert f"WARNING: {msg}" in plots
    assert "WARNING" not in _with_ck(None)


def test_a_wrapped_summary_line_keeps_the_box_border():
    rep = _report()
    rep["entropy"] = {"status": "not computed", "path": None, "m_given": None,
                      "m_source": None, "reason": "no geometry: the encode cache holds "
                      "labels only, so name the trajectory the labels pair with "
                      "(traj_file:, with traj_start: when the encoding starts later) "
                      "to compute the entropy here"}
    summary = format_diagnosis_log(rep).split("  Summary  (")[1].split("  Plots  ")[0]
    body = summary.splitlines()[2:-1]
    assert len(body) > 4
    assert all(line.startswith(("│", "└")) for line in body if line.strip()), body


def test_an_exchangeable_element_reports_s_atom_and_no_s_loc():
    rep = _report()
    rep["entropy"].update(regime="exchangeable", estimator="S_atom", S_config=0.887118,
                          S_loc=None, m_scan=None)
    log = format_diagnosis_log(rep)
    assert "reported: S_config = 0.887118 (S_atom)" in _flat(log)
    assert "S_loc is not evaluated" in _flat(log)
    assert "<- reported" not in log


def test_the_numbers_come_from_the_report():
    rep = _report()
    log = _flat(format_diagnosis_log(rep))
    for want in ["/runs/gamma_600K_K2", "best-epoch049-loss-1.9868.ckpt", "-1.9868",
                 "best-epoch048-loss-1.9868.ckpt", "0.1.0", "abc123def456",
                 "2026-11-14T20:00:00+08:00", "/d/traj_c1.npz", "/d/traj_c2.npz",
                 "416667", "833334", "512", "0.006", "192",
                 "100000", "733334", "600.0", "5000.0", "233333", "1400.0",
                 "0.993306", "0.934177", "0.511382", "0.180", "1.800", "18.000",
                 "-0.02", "10", "0.993518", "0.993223", "0.993258",
                 "0.66671", "0.66543", "0.33329", "0.33457", "488931", "244403",
                 "0.99976", "0.99988", "0.07", "191", "0.929395", "4.918507",
                 "309.80", "491.85", "relative", "non-exchangeable", "7", "8",
                 "5.291986", "0.887118", "0.115043", "0.329071", "0.860412",
                 "/runs/gamma_600K_K2/entropy/entropy_Li.json",
                 "/runs/gamma_600K_K2/diagnose/diagnosis.json",
                 # the Markov-quality block at the training lag, by window
                 "1.987072", "1.986488", "1.986557", "1.986479", "4612.9", "27.678",
                 "4411.9", "26.472", "4434.8", "26.609",
                 # cell and neighbour-radius facts
                 "0.421", "7.754", "9.361",
                 "pick_best takes the earliest epoch", "uncommitted changes"]:
        assert want in log, want


def test_changing_a_report_value_changes_the_log():
    """The log re-reads nothing: a number moved in the dict moves in the text."""
    rep = _report()
    moved = copy.deepcopy(rep)
    moved["sieve"]["ratio"] = 0.271828
    moved["lag_scan"]["eig"][1][1] = 0.314159
    moved["entropy"]["S_loc"] = 0.577215
    log = format_diagnosis_log(moved)
    for want in ("0.271828", "0.314159", "0.577215"):
        assert want in log and want not in format_diagnosis_log(rep)


def test_every_scanned_lag_is_a_row_and_the_count_below_threshold_is_stated():
    rep = _report()
    log = format_diagnosis_log(rep)
    for lag, ps in zip(rep["lag_scan"]["lags_frames"], rep["lag_scan"]["lags_ps"]):
        assert re.search(rf"^\s*{lag}\s+{ps:.3f}\s", log, re.M), lag
    assert "3 lags scanned" in log and "2 at or below tmax_ps" in log
    assert "0 of them with lambda_K < -0.02" in log
    # the lag beyond tmax_ps is shown and marked as not read by the rule
    row = next(l for l in log.splitlines() if re.match(r"^\s*3000\s", l))
    assert "beyond tmax" in row


def test_a_failing_gate_reads_as_failing():
    rep = _report()
    rep["usable"] = False
    rep["lag_scan"]["oversplit"] = True
    rep["lag_scan"]["n_lags_below_thresh"] = 1
    rep["lag_scan"]["eig"][1][1] = -0.04
    rep["gate"] = {"passes": False, "failed": ["oversplit", "confidence"], "checks": {
        "oversplit": {"status": "failed", "reason": "lambda_K falls below -0.02"},
        "confidence": {"status": "failed", "reason": "c_norm 0.01 < conf_thresh 0.07"}}}
    log = format_diagnosis_log(rep)
    verdict = [l for l in log.splitlines() if l.startswith("VERDICT:")]
    assert verdict == ["VERDICT: NOT USABLE -- failed: oversplit, confidence"]
    assert re.search(r"oversplit\s+FAILED", log) and re.search(r"confidence\s+FAILED", log)
    assert "VERDICT: USABLE" not in log
    row = next(l for l in log.splitlines() if re.match(r"^\s*300\s", l))
    assert "BELOW" in row
    assert "1 of them with lambda_K < -0.02" in log


def test_without_a_lag_scan_the_eigenvalue_check_is_not_run_never_passed():
    rep = _report()
    rep.pop("lag_scan")
    rep.pop("markov_by_window")
    rep["gate"]["checks"]["oversplit"] = {"status": "not run", "reason": "no lag_scan"}
    log = format_diagnosis_log(rep)
    assert re.search(r"oversplit\s+NOT RUN", log)
    assert "lag_scan: {lag_min:" in log            # how to enable it
    assert not re.search(r"oversplit\s+PASSED", log)
    verdict = next(l for l in log.splitlines() if l.startswith("VERDICT:"))
    assert "not run: oversplit" in verdict


def test_without_an_entropy_the_section_and_the_summary_say_why():
    rep = _report()
    rep["entropy"] = {"status": "not computed", "path": None, "m_given": None,
                      "m_source": None, "reason": "no geometry: the encode cache holds "
                                                  "labels only. traj_file:"}
    log = _flat(format_diagnosis_log(rep))
    assert "NOT COMPUTED: no geometry" in log
    assert "entropy not computed: no geometry" in log      # the Summary box
    assert "reported: S_config" not in log


def test_box_drawing_only_fixed_width_and_short():
    """The research log's box-drawing rules are the only non-ASCII characters."""
    log = format_diagnosis_log(_report())
    assert "\x1b" not in log
    assert set(c for c in log if not c.isascii()) <= set("═─│┌└├┬┼┴┐┘┤")
    assert len(log.splitlines()) <= 140
    assert max(len(l) for l in log.splitlines()) <= 100


# ── end to end on data/tiny ──────────────────────────────────────────────────

def _tiny_run(tmp_path: Path) -> Path:
    run = tmp_path / "agi_tiny_run"
    (run / "encode_cache").mkdir(parents=True)
    shutil.copy(TINY / "probs.npz", run / "encode_cache" / "encode_tiny.npz")
    shutil.copy(TINY / "traj.npz", run / "traj.npz")
    runs.prepare(run)
    return run


def test_diagnose_writes_the_log_beside_the_json(tmp_path):
    run = _tiny_run(tmp_path)
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "dt_ps": 0.01, "lag_scan": {"lag_min": 2, "n": 6}})
    log = (run / "diagnose" / "diagnosis.log").read_text()
    assert rep["log_written_to"] == str(run / "diagnose" / "diagnosis.log")
    assert log == format_diagnosis_log(rep) + "\n"
    assert str(run / "traj.npz") in log and "182" in log
    assert len(log.splitlines()) <= 160


# ── diagnose gives the entropy itself ──────────────────────────────────────────

def _ent_diag(run, **extra):
    return run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                         "m": 12, "figures": False, **extra})


def test_diagnose_computes_the_entropy_with_run_entropy(tmp_path):
    """With the trajectory and a given m, the diagnosis's entropy IS run_entropy's on
    the same config, written to the run folder's entropy/, and the log carries it."""
    import json

    from entrovamp.entropy.pipeline import run_entropy
    run = _tiny_run(tmp_path / "a")
    rep = _ent_diag(run)
    ent = rep["entropy"]
    assert ent["status"] == "computed" and ent["m"] == 12 and ent["m_given"] == 12
    assert ent["m_source"] == "config"
    path = run / "entropy" / "entropy_Ag.json"
    assert ent["path"] == str(path)
    written = json.loads(path.read_text())
    assert written["probs_file"] == "encode_tiny.npz"
    ref = run_entropy({"run_dir": str(_tiny_run(tmp_path / "b")), "element": "Ag",
                       "sieve_frames": 100, "m": 12})
    for key in ("S_pool", "S_atom", "S_loc", "S_config", "regime", "m_scan", "window"):
        assert ent[key] == ref[key], key
    log = (run / "diagnose" / "diagnosis.log").read_text()
    assert f"{ent['S_loc']:.6f}" in log and "<- reported (m given)" in log
    assert f"computed -> {path}" in _flat(log)


_MARK = "_not_written_by_entrovamp"


def _mark(report):
    """Add to a JSON report a key the code never writes (a rewrite drops it)."""
    data = json.loads(report.read_text())
    report.write_text(json.dumps({**data, _MARK: True}))


def _marked(report) -> bool:
    return json.loads(report.read_text()).get(_MARK) is True


def test_a_matching_entropy_report_is_reused_and_recompute_forces_it(tmp_path):
    run = _tiny_run(tmp_path)
    first = _ent_diag(run)["entropy"]
    path = run / "entropy" / "entropy_Ag.json"
    # a mark the code never writes: still there = not rewritten, gone = rewritten (an
    # mtime cannot tell, at the 1 s granularity of some file systems)
    _mark(path)
    again = _ent_diag(run)["entropy"]
    assert again["status"] == "reused" and _marked(path)
    assert again["S_config"] == first["S_config"]
    assert "reused" in _flat_log(run)
    forced = _ent_diag(run, entropy="recompute")["entropy"]
    assert forced["status"] == "computed" and "recompute" in forced["reason"]
    assert not _marked(path)
    # another m is another report: not reused, and the log says why
    other = _ent_diag(run, m=8)["entropy"]
    assert other["status"] == "computed" and other["m"] == 8
    assert "not the given m = 8" in other["reason"]


def test_the_cli_recompute_flag(tmp_path):
    from entrovamp import cli
    run = _tiny_run(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"run_dir: {run}\nelement: Ag\nsieve_frames: 100\nm: 12\n"
                   f"figures: false\n")
    assert cli.main(["diagnose", "-c", str(cfg)]) == 0
    assert cli.main(["diagnose", "-c", str(cfg)]) == 0
    assert "reused" in _flat_log(run)
    assert cli.main(["diagnose", "-c", str(cfg), "--recompute-entropy"]) == 0
    assert "computed ->" in _flat_log(run) and "recomputed" in _flat_log(run)


def test_entropy_false_skips_it_and_says_how_to_get_it(tmp_path):
    run = _tiny_run(tmp_path)
    ent = _ent_diag(run, entropy=False)["entropy"]
    assert ent["status"] == "not computed" and "entropy: false" in ent["reason"]
    assert not (run / "entropy" / "entropy_Ag.json").exists()
    flat = _flat_log(run)
    assert "NOT COMPUTED: entropy: false in the config" in flat
    assert "entrovamp entropy -c" in flat


def test_without_geometry_the_state_checks_run_and_the_entropy_says_what_is_missing(
        tmp_path):
    run = _tiny_run(tmp_path)
    (run / "traj.npz").unlink()
    rep = _ent_diag(run)
    assert rep["gate"]["checks"]["confidence"]["status"] in ("passed", "failed")
    ent = rep["entropy"]
    assert ent["status"] == "not computed" and "no geometry" in ent["reason"]
    assert "traj_file" in ent["reason"]


def test_without_an_m_a_non_exchangeable_element_gets_none(tmp_path):
    """No m and no spec CN: there is no automatic m, so S_loc is not computed (and no
    scan minimum stands in for it); an exchangeable element needs none."""
    run = _tiny_run(tmp_path)
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "figures": False})
    if rep["sieve"]["regime"] == "non-exchangeable":
        assert rep["entropy"]["status"] == "not computed"
        assert "no m given" in rep["entropy"]["reason"]
    else:
        assert rep["entropy"]["status"] == "computed"
        assert rep["entropy"]["estimator"] == "S_atom"


def test_an_entropy_failure_is_reported_not_raised(tmp_path, monkeypatch):
    from entrovamp.entropy import pipeline
    run = _tiny_run(tmp_path)

    def boom(*a, **k):
        raise ValueError("synthetic entropy failure")
    monkeypatch.setattr(pipeline, "run_entropy", boom)
    rep = _ent_diag(run)
    assert rep["entropy"]["status"] == "failed"
    assert "synthetic entropy failure" in rep["entropy"]["reason"]
    assert (run / "diagnose" / "diagnosis.json").is_file()


@pytest.mark.parametrize("value", ["yes", 1, 0, ["recompute"]])
def test_an_entropy_value_that_is_not_one_of_three_is_refused(tmp_path, value):
    run = _tiny_run(tmp_path)
    with pytest.raises(ValueError, match="entropy must be"):
        _ent_diag(run, entropy=value)


def test_the_diagnosis_never_writes_the_configs_out(tmp_path, monkeypatch):
    """The config's out is a figure's input (the entropy step's report path): the
    entropy diagnose computes goes to the run folder's entropy/ only."""
    run = _tiny_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "figdata" / "entropy_hcp.json"
    out.parent.mkdir()
    out.write_text('{"S_config": 1.0}')
    rep = _ent_diag(run, out="figdata/entropy_hcp.json")
    assert out.read_text() == '{"S_config": 1.0}'
    assert rep["entropy"]["status"] == "computed"
    assert rep["entropy"]["path"] == str(run / "entropy" / "entropy_Ag.json")



def test_an_explicit_path_gets_its_log_beside_it(tmp_path):
    run = _tiny_run(tmp_path)
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "diagnose_out": str(tmp_path / "d" / "x.json")})
    assert (tmp_path / "d" / "x.log").read_text() == format_diagnosis_log(rep) + "\n"


def test_the_markov_block_lists_every_window_at_the_training_lag():
    log = format_diagnosis_log(_report())
    block = log[log.index("VAMP / Markov-quality statistics"):log.index("  Regime  (")]
    assert "Markov statistics at the training lag" in block
    for name in ("decision", "after decision", "report"):
        assert name in block
    assert "VAMP-E (estimated on the decision window, scored on the frames after it): " \
           "1.986479" in block
    assert "t_i frames" in block and "t_i ps" in block and "inf" in block


def test_a_breathing_cell_and_a_long_neighbour_scan_are_stated():
    log = _flat(format_diagnosis_log(_report()))
    assert "NPT: the cell varies over the frames (max dev 0.421 A)" in log
    assert re.search(r"WARNING: the m-scan reaches 9\.361 A, beyond", log)
    rep = _report()
    rep["trajectory"]["cell_max_deviation_A"] = 0.0
    rep["entropy"]["r_scan_max"] = 5.0
    log = format_diagnosis_log(rep)
    assert "cell fixed" in log and "WARNING: the m-scan" not in log


def test_a_checkpoint_that_did_not_encode_the_cache_is_a_warning():
    rep = _report()
    rep["checkpoint"]["encoded_with"] = "best-epoch048-loss-1.9868.ckpt"
    rep["checkpoint"]["warning"] = ("the cache was encoded with best-epoch048-loss-1.9868.ckpt, "
                                   "not best-epoch049-loss-1.9868.ckpt")
    log = format_diagnosis_log(rep)
    line = next(l for l in log.splitlines() if "WARNING" in l and "encoded with" in l)
    assert "best-epoch048" in log and "best-epoch049" in log and line


def test_labels_without_a_trajectory_are_not_called_geometry():
    rep = _report()
    rep["trajectory"].update(files=None, frames_per_file=None, n_atoms=None)
    log = format_diagnosis_log(rep)
    assert "labels and geometry" not in log and "labels only" in log


def test_the_report_computes_the_markov_block_as_the_package_functions_do(tmp_path):
    """VAMP-2 and VAMP-E come from covariances accumulated over frame chunks (a 733k
    frame window does not fit flattened in float64 comfortably); they must equal the
    package's compute_vamp2_score / compute_vampe_score on the same frames, and the
    eigenvalues lag_scan's."""
    import numpy as np

    from entrovamp.data import EncodeCache
    from entrovamp.models.vamp_scores import compute_vamp2_score, compute_vampe_score
    from entrovamp.states.transition import lag_scan
    run = _tiny_run(tmp_path)
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "start_frac": 0.2, "dt_ps": 0.01,
                        "lag_scan": {"lag_min": 3, "n": 4}})
    mk = rep["markov_by_window"]
    p = EncodeCache(run, element="Ag").probabilities.astype(np.float64)
    for name in ("decision", "after_decision", "report"):
        a, b = mk[name]["frames"]
        v2 = compute_vamp2_score({"Ag": p[a:b]}, [b - a], 3)["Ag"][0]
        assert mk[name]["vamp2"] == pytest.approx(v2, rel=1e-10)
        np.testing.assert_allclose(mk[name]["eig"], lag_scan(p[a:b], [3])[0], atol=1e-12)
        lam = mk[name]["eig"][1]
        assert mk[name]["timescales_frames"][1] == pytest.approx(-3 / np.log(abs(lam)))
        assert mk[name]["timescales_ps"][1] == pytest.approx(-3 / np.log(abs(lam)) * 0.01)
        assert mk[name]["timescales_frames"][0] is None      # lambda_1 = 1: infinite
    ve = compute_vampe_score({"Ag": p[0:100]}, [100], {"Ag": p[100:182]}, [82], 3)["Ag"]
    assert mk["vampe"]["value"] == pytest.approx(ve, rel=1e-10)
    assert rep["trajectory"]["cell_max_deviation_A"] >= 0.0
    assert rep["trajectory"]["mic_radius_A"] > 0.0


def _tied_run(tmp_path, recorded=None):
    import numpy as np
    run = _tiny_run(tmp_path)
    (run / "models").mkdir()
    for ep in ("049", "048"):
        (run / "models" / f"best-epoch{ep}-loss-1.9868.ckpt").touch()
    if recorded:
        cache = run / "encode_cache" / "encode_tiny.npz"
        with np.load(cache) as d:
            arrays = dict(d)
        np.savez(cache, **arrays, checkpoint=np.array(recorded))
    return run


def _flat_log(run):
    return " ".join((run / "diagnose" / "diagnosis.log").read_text().split())


def test_a_tie_and_a_foreign_encoding_are_reported_by_diagnose(tmp_path):
    run = _tied_run(tmp_path, recorded="best-epoch049-loss-1.9868.ckpt")
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100})
    ck = rep["checkpoint"]
    assert ck["name"] == "best-epoch048-loss-1.9868.ckpt" and ck["chosen_by"] == "pick_best"
    assert ck["tied"] == ["best-epoch049-loss-1.9868.ckpt"]
    assert "first name in sorted order" in ck["tie_rule"]
    assert ck["encoded_with"] == "best-epoch049-loss-1.9868.ckpt"
    assert "best-epoch048" in ck["warning"] and "best-epoch049" in ck["warning"]
    flat = _flat_log(run)
    assert "WARNING : the encode cache was encoded with best-epoch049-loss-1.9868.ckpt, " \
           "but the checkpoint diagnosed here is best-epoch048-loss-1.9868.ckpt" in flat
    assert "pick_best takes the first name in sorted order" in flat


def test_a_tie_with_an_unrecorded_encoding_is_a_warning(tmp_path):
    """An old cache records no checkpoint. With the best loss tied, no rule can tell
    which tied file encoded it, so the report says so and lists the candidates."""
    run = _tied_run(tmp_path)
    ck = run_diagnose({"run_dir": str(run), "element": "Ag",
                       "sieve_frames": 100})["checkpoint"]
    assert ck["encoded_with"] is None
    assert "does not record" in ck["warning"]
    assert "best-epoch048-loss-1.9868.ckpt" in ck["warning"]
    assert "best-epoch049-loss-1.9868.ckpt" in ck["warning"]
    assert ("WARNING : the encode cache does not record which checkpoint encoded it"
            in _flat_log(run))


def test_a_single_best_with_an_unrecorded_encoding_is_no_warning(tmp_path):
    run = _tiny_run(tmp_path)
    (run / "models").mkdir()
    (run / "models" / "best-epoch010-loss-1.0000.ckpt").touch()
    ck = run_diagnose({"run_dir": str(run), "element": "Ag",
                       "sieve_frames": 100})["checkpoint"]
    assert ck["warning"] is None and ck["tied"] == []


def test_an_explicit_checkpoint_wins_and_is_compared_with_the_record(tmp_path):
    run = _tied_run(tmp_path, recorded="best-epoch049-loss-1.9868.ckpt")
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "checkpoint": "best-epoch049-loss-1.9868.ckpt"})
    ck = rep["checkpoint"]
    assert ck["name"] == "best-epoch049-loss-1.9868.ckpt"
    assert ck["chosen_by"] == "config" and ck["warning"] is None
    assert "named by the config" in _flat_log(run)
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "checkpoint": str(run / "models" /
                                          "best-epoch048-loss-1.9868.ckpt")})
    assert rep["checkpoint"]["name"] == "best-epoch048-loss-1.9868.ckpt"
    assert "best-epoch049" in rep["checkpoint"]["warning"]
    with pytest.raises(FileNotFoundError, match="nope.ckpt"):
        run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                      "checkpoint": "nope.ckpt"})


def test_the_cli_takes_a_checkpoint_flag(tmp_path):
    import json

    from entrovamp import cli
    run = _tied_run(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"run_dir: {run}\nelement: Ag\nsieve_frames: 100\n")
    assert cli.main(["diagnose", "-c", str(cfg), "--checkpoint",
                     "best-epoch049-loss-1.9868.ckpt"]) == 0
    rep = json.loads((run / "diagnose" / "diagnosis.json").read_text())
    assert rep["checkpoint"]["name"] == "best-epoch049-loss-1.9868.ckpt"
    assert rep["checkpoint"]["chosen_by"] == "config"


# ── where a named checkpoint is looked for: never the working directory ───────────

def _named(run, named):
    from entrovamp.diagnose import _named_checkpoint
    return _named_checkpoint(named, run / "encode_cache")


def test_a_bare_checkpoint_name_is_looked_for_in_the_run_folder_not_the_cwd(
        tmp_path, monkeypatch):
    run = _tied_run(tmp_path / "data")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    (elsewhere / "best-epoch049-loss-1.9868.ckpt").touch()     # a decoy in the cwd
    monkeypatch.chdir(elsewhere)
    got = _named(run, "best-epoch049-loss-1.9868.ckpt")
    assert got == run / "models" / "best-epoch049-loss-1.9868.ckpt"
    (run / "beside.ckpt").touch()                              # then <run>/ itself
    assert _named(run, "beside.ckpt") == run / "beside.ckpt"


def test_a_relative_checkpoint_path_is_under_the_data_root(tmp_path, monkeypatch):
    """Like run_dir and every path a diagnose config reads as data (cli: ONE PATH RULE),
    not like the working directory."""
    data = tmp_path / "data"
    run = _tied_run(data)
    rel = f"{run.relative_to(data)}/models/best-epoch048-loss-1.9868.ckpt"
    decoy = tmp_path / "cwd" / rel
    decoy.parent.mkdir(parents=True)
    decoy.touch()
    monkeypatch.chdir(tmp_path / "cwd")
    monkeypatch.setenv("ENTROVAMP_DATA", str(data))
    assert _named(run, rel) == data / rel
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                        "checkpoint": rel})
    assert rep["checkpoint"]["dir"] == str(run / "models")


def test_dot_slash_and_models_slash_are_relative_paths_not_bare_names(tmp_path,
                                                                      monkeypatch):
    """`./x.ckpt` names a directory part (the current one), so it is a relative path:
    under the data root, never the cwd. `models/<name>` likewise; when that misses
    the data root but the run folder has it, the message says where it is."""
    data = tmp_path / "data"
    run = _tied_run(data)
    monkeypatch.setenv("ENTROVAMP_DATA", str(data))
    monkeypatch.chdir(run / "models")                 # the cwd holds the file
    with pytest.raises(FileNotFoundError) as dot:
        _named(run, "./best-epoch049-loss-1.9868.ckpt")
    assert str(data / "best-epoch049-loss-1.9868.ckpt") in str(dot.value)
    with pytest.raises(FileNotFoundError) as models:
        _named(run, "models/best-epoch049-loss-1.9868.ckpt")
    msg = str(models.value)
    assert str(data / "models" / "best-epoch049-loss-1.9868.ckpt") in msg
    assert f"exists under the run folder: {run / 'models'}" in msg


def test_an_absolute_checkpoint_path_is_taken_as_is(tmp_path):
    run = _tied_run(tmp_path)
    other = tmp_path / "other" / "x-loss-1.0000.ckpt"
    other.parent.mkdir()
    other.touch()
    assert _named(run, str(other)) == other


def test_a_checkpoint_not_found_names_every_place_looked(tmp_path, monkeypatch):
    run = _tied_run(tmp_path / "data")
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path / "data"))
    with pytest.raises(FileNotFoundError) as bare:
        _named(run, "nope.ckpt")
    assert str(run / "models" / "nope.ckpt") in str(bare.value)
    assert str(run / "nope.ckpt") in str(bare.value)
    with pytest.raises(FileNotFoundError) as rel:
        _named(run, "sub/nope.ckpt")
    assert str(tmp_path / "data" / "sub" / "nope.ckpt") in str(rel.value)


# ── the Markov block's lag, the windows it uses, the radii ──────────────────

def _scan(run, **extra):
    return run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
                         "dt_ps": 0.01, "lag_scan": {"lag_min": 3, "n": 4}, **extra})


def test_the_markov_block_names_the_training_lag_only_when_it_is_one(tmp_path):
    run = _tiny_run(tmp_path)
    rep = _scan(run)                                   # no training_config.yaml
    assert rep["markov_by_window"]["training_lag"] is None
    assert ("Markov statistics at lag_min = 3 frames = 0.03 ps (no training_config.yaml"
            in _flat_log(run))
    (run / "training_config.yaml").write_text("data:\n  lag: 3\n")
    rep = _scan(run)
    assert rep["markov_by_window"]["training_lag"] == 3
    assert "Markov statistics at the training lag (3 frames = 0.03 ps)" in _flat_log(run)
    (run / "training_config.yaml").write_text("data:\n  lag: 5\n")
    rep = _scan(run)
    flat = _flat_log(run)
    assert "Markov statistics at lag_min = 3 frames = 0.03 ps (training lag 5)" in flat
    assert "WARNING: lag_scan.lag_min = 3 is not the training lag 5" in flat
    assert "lag_min 3" in rep["markov_by_window"]["warning"]


@pytest.mark.parametrize("lag", ["thirty", "[30]", "30.5", "true", "0", "-3", "{a: 1}"])
def test_a_malformed_training_lag_is_unknown_with_a_warning(tmp_path, caplog, lag):
    """A data.lag that is not a positive integer is not a training lag: the block is
    reported as at lag_min with the training lag unknown, and a warning names the file
    and the value instead of a bare int() error."""
    import logging

    run = _tiny_run(tmp_path)
    (run / "training_config.yaml").write_text(f"data:\n  lag: {lag}\n")
    with caplog.at_level(logging.WARNING, logger="entrovamp.diagnose"):
        rep = _scan(run)
    mk = rep["markov_by_window"]
    assert mk["training_lag"] is None
    path = str(run / "training_config.yaml")
    assert path in mk["warning"] and "data.lag" in mk["warning"]
    assert any(path in r.getMessage() and "data.lag" in r.getMessage()
               for r in caplog.records)
    flat = _flat_log(run)
    assert "Markov statistics at lag_min = 3 frames = 0.03 ps (training lag unknown)" \
        in flat
    assert "WARNING: " in flat and "is not a positive integer" in flat


def test_the_per_state_table_gives_each_states_persistence_at_the_lag(tmp_path):
    """Persistence: of the atoms in state k (argmax) at frame t, the fraction still in
    k at t + lag_min (the training lag in every shipped config), over the report
    window's frames [start, stop) without its stride -- the diagonal of the hard
    transition matrix the lag scan's block already reads."""
    import numpy as np

    from entrovamp.data import EncodeCache
    from entrovamp.diagnose import format_diagnosis
    from entrovamp.states.transition import hard_transition_matrix
    run = _tiny_run(tmp_path)
    rep = _scan(run, stride=2)
    pers = rep["states"]["persistence"]
    a, b, _step = rep["report_window"]
    labels = EncodeCache(run, element="Ag").states[a:b]
    want = np.diag(hard_transition_matrix(labels, 3, K=rep["K"]))
    assert pers["lag_frames"] == 3 and pers["lag_ps"] == pytest.approx(0.03)
    assert pers["frames"] == [a, b]
    counts = np.bincount(labels[:-3].reshape(-1), minlength=rep["K"])
    for k in range(rep["K"]):
        if counts[k]:
            assert pers["values"][k] == pytest.approx(want[k], rel=1e-12)
        else:
            assert pers["values"][k] is None
    log = (run / "diagnose" / "diagnosis.log").read_text()
    assert "stay@lag" in log and "persistence at lag 3 frames" in " ".join(log.split())
    assert "stay@lag" in format_diagnosis(rep)
    # no lag scan, no lag to read it at: not computed, and the table says nothing
    plain = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100})
    assert "persistence" not in plain["states"]
    assert "stay@lag" not in format_diagnosis(plain)


def test_an_unreadable_training_config_is_an_unknown_lag_too(tmp_path):
    run = _tiny_run(tmp_path)
    (run / "training_config.yaml").write_text("data: [unclosed\n")
    mk = _scan(run)["markov_by_window"]
    assert mk["training_lag"] is None and "training_config.yaml" in mk["warning"]


def test_the_markov_block_says_it_uses_every_frame_of_each_window(tmp_path):
    """The gate's lag scan reads every cached frame; the Markov block likewise reads
    every frame of [start, stop): a stride would change what one lag in frames is."""
    run = _tiny_run(tmp_path)
    rep = _scan(run, stride=2)
    assert rep["report_window"][2] == 2
    assert rep["markov_by_window"]["stride_applied"] is False
    flat = _flat_log(run)
    assert "every frame of [start, stop)" in flat and "stride 2" in flat


def test_the_two_minimum_image_radii_name_their_windows():
    log = " ".join(format_diagnosis_log(_report()).split())
    assert ("exact minimum-image radius over all frames (min cell width / 2): 7.754 A"
            in log)
    assert "exact minimum-image radius 7.754 A over the report window" in log


def test_an_exchangeable_entropy_block_has_no_s_loc_whatever_the_report_holds():
    """The contract: S_loc is not evaluated for an exchangeable element, so the
    diagnosis's block carries S_loc, mm and m_scan as null even when the report on
    disk (an older run_entropy) wrote S_loc = S_atom there."""
    from entrovamp.diagnose import _entropy_fields
    data = {"regime": "exchangeable", "S_atom": 0.9, "S_loc": 0.9, "mm": 0.0,
            "m_scan": [], "S_config": 0.9, "estimator": "S_atom", "m": 0}
    got = _entropy_fields(data, "/x/entropy_Ag.json")
    assert got["S_loc"] is None and got["mm"] is None and got["m_scan"] is None
    assert got["S_config"] == 0.9 and got["S_atom"] == 0.9
    data["regime"] = "non-exchangeable"
    assert _entropy_fields(data, None)["S_loc"] == 0.9


# ── reuse of a report written by `entrovamp entropy` ─────────────────────────────

def _cfg_file(tmp_path, run, **extra):
    import yaml
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"run_dir": str(run), "element": "Ag",
                                    "sieve_frames": 100, "m": 12, "figures": False,
                                    **extra}))
    return path


def test_entropy_then_diagnose_reuses_the_report(tmp_path):
    """The common case: `entrovamp entropy` on a config that does not name its labels
    file, then `entrovamp diagnose` on the same config. run_entropy records the labels
    file, its key and the trajectory it read, so the diagnosis reuses the report."""
    import json

    from entrovamp import cli
    run = _tiny_run(tmp_path)
    path = _cfg_file(tmp_path, run)
    assert cli.main(["entropy", "-c", str(path)]) == 0
    report = run / "entropy" / "entropy_Ag.json"
    written = json.loads(report.read_text())
    assert written["probs_file"] == "encode_tiny.npz"
    assert written["trajectory"] == {"files": ["traj.npz"], "n_frames": 182}
    assert "cache_key" in written and written["traj_start"] == 0
    _mark(report)
    assert cli.main(["diagnose", "-c", str(path)]) == 0
    rep = json.loads((run / "diagnose" / "diagnosis.json").read_text())
    assert rep["entropy"]["status"] == "reused", rep["entropy"]["reason"]
    assert _marked(report)
    assert rep["entropy"]["S_config"] == written["S_config"]


@pytest.mark.parametrize("change, why", [
    ({"probs_file": "encode_other.npz"}, "computed from"),
    ({"start_frac": 0.2}, "window"),
    ({"m": 8}, "not the given m = 8"),
    ({"sieve_frames": 90}, "sieve_frames"),
    ({"sieve_thresh": 0.0, "sieve_floor_J": 0.0}, "sieve_thresh"),
])
def test_a_report_for_other_settings_is_not_reused(tmp_path, change, why):
    import shutil

    from entrovamp import cli
    run = _tiny_run(tmp_path)
    shutil.copy(run / "encode_cache" / "encode_tiny.npz",
                run / "encode_cache" / "encode_other.npz")
    assert cli.main(["entropy", "-c", str(_cfg_file(tmp_path, run,
                                                     probs_file="encode_tiny.npz"))]) == 0
    rep = _ent_diag(run, **{"probs_file": "encode_tiny.npz", **change})
    ent = rep["entropy"]
    assert ent["status"] == "computed", ent
    assert why in ent["reason"], ent["reason"]
    # the same settings again are reused: the mismatch above was the change alone
    assert _ent_diag(run, **{"probs_file": "encode_tiny.npz", **change})[
        "entropy"]["status"] == "reused"


def test_diagnose_hands_its_open_cache_to_run_entropy(tmp_path, monkeypatch):
    """The encode cache (probabilities, positions) is read once: run_entropy gets the
    diagnosis's own cache instead of opening another."""
    from entrovamp.entropy import pipeline
    run = _tiny_run(tmp_path)
    seen = {}
    real = pipeline.run_entropy

    def spy(config, spec=None, phase=None, cache=None):
        seen["cache"] = cache
        return real(config, spec=spec, phase=phase, cache=cache)
    monkeypatch.setattr(pipeline, "run_entropy", spy)
    opened = []
    real_open = pipeline.open_encode_cache
    monkeypatch.setattr(pipeline, "open_encode_cache",
                        lambda cfg: opened.append(cfg) or real_open(cfg))
    rep = _ent_diag(run)
    assert rep["entropy"]["status"] == "computed"
    assert seen["cache"] is not None and opened == []


def _tiny_spec():
    from entrovamp.spec import SystemSpec
    return SystemSpec.from_dict({"name": "tiny", "data_root": ".", "timestep_fs": 10,
                                 "type_map": {1: 47, 2: 53},
                                 "phases": {"hcp": {"files": ["x.dump"],
                                                    "first_shell_cn": {"Ag": 12}}}})


def test_the_report_on_disk_says_spec_when_the_m_came_from_the_spec(tmp_path):
    """diagnose does not hand run_entropy an m the spec supplies, so the FILE
    entropy/entropy_<El>.json records m_source "spec", as `entrovamp entropy` on the
    same config would; an m in the config is recorded as "config"."""
    import json
    run = _tiny_run(tmp_path)
    cfg = {"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
           "figures": False}
    rep = run_diagnose(cfg, spec=_tiny_spec(), phase="hcp")
    assert rep["entropy"]["status"] == "computed"
    on_disk = json.loads((run / "entropy" / "entropy_Ag.json").read_text())
    assert on_disk["m_source"] == "spec" and on_disk["m"] == 12
    assert rep["entropy"]["m_source"] == "spec"
    run_diagnose({**cfg, "m": 8}, spec=_tiny_spec(), phase="hcp")
    on_disk = json.loads((run / "entropy" / "entropy_Ag.json").read_text())
    assert on_disk["m_source"] == "config" and on_disk["m"] == 8


# ── what a report records: file names, never a machine path ────────────────────

def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def test_a_report_written_from_absolute_inputs_holds_no_absolute_path(tmp_path):
    """Reports are committed beside the paper's figures: a report computed from
    absolute run_dir, probs_file and traj_file names its inputs by file name only."""
    import json

    from entrovamp.entropy.pipeline import run_entropy
    run = _tiny_run(tmp_path)
    out = tmp_path / "fig" / "e.json"
    run_entropy({"run_dir": str(run.resolve()), "element": "Ag", "sieve_frames": 100,
                 "m": 12, "probs_file": str((run / "encode_cache" /
                                             "encode_tiny.npz").resolve()),
                 "traj_file": [str((run / "traj.npz").resolve())], "out": str(out)})
    written = json.loads(out.read_text())
    bad = [s for s in _strings(written) if s.startswith("/") or str(tmp_path) in s]
    assert not bad, bad
    assert written["probs_file"] == "encode_tiny.npz"
    assert written["trajectory"]["files"] == ["traj.npz"]


def _tamper(run, **change):
    """The run folder's entropy report with ``change`` applied (None: key removed)."""
    import json
    path = run / "entropy" / "entropy_Ag.json"
    data = json.loads(path.read_text())
    for key, value in change.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("change, why", [
    ({"probs_file": None}, "does not record which labels file"),
    ({"trajectory": None}, "does not record the trajectory"),
    ({"cache_key": "0123456789ab"}, "cache_key"),
    ({"traj_start": 5}, "traj_start"),
    ({"trajectory": {"files": ["other.npz"], "n_frames": 182}}, "trajectory is"),
    ({"trajectory": {"files": ["traj.npz"], "n_frames": 181}}, "181 frames"),
])
def test_a_report_that_does_not_match_the_open_cache_is_recomputed(tmp_path, change,
                                                                    why):
    """A report written before the inputs were recorded (no probs_file, no
    trajectory), or for another key, start or trajectory (other name, same length;
    same name, other length), is recomputed and overwritten, and the reason says
    which."""
    import json
    run = _tiny_run(tmp_path)
    assert _ent_diag(run)["entropy"]["status"] == "computed"
    _tamper(run, **change)
    ent = _ent_diag(run)["entropy"]
    assert ent["status"] == "computed" and why in ent["reason"], ent["reason"]
    on_disk = json.loads((run / "entropy" / "entropy_Ag.json").read_text())
    assert on_disk["probs_file"] == "encode_tiny.npz"
    assert on_disk["trajectory"] == {"files": ["traj.npz"], "n_frames": 182}
    assert _ent_diag(run)["entropy"]["status"] == "reused"


def test_m_null_takes_the_specs_m_as_run_entropy_does(tmp_path):
    """`m: null` in a config states no m of its own: run_entropy then applies the
    spec's first_shell_cn, and so does diagnose (the same m, the same source)."""
    import json

    from entrovamp.entropy.pipeline import run_entropy
    run = _tiny_run(tmp_path / "a")
    cfg = {"run_dir": str(run), "element": "Ag", "sieve_frames": 100, "m": None,
           "figures": False}
    rep = run_diagnose(cfg, spec=_tiny_spec(), phase="hcp")
    ent = rep["entropy"]
    assert ent["status"] == "computed" and ent["m_given"] == 12
    assert ent["m_source"] == "spec"
    on_disk = json.loads((run / "entropy" / "entropy_Ag.json").read_text())
    other = _tiny_run(tmp_path / "b")
    ref = run_entropy({"run_dir": str(other), "element": "Ag", "sieve_frames": 100,
                       "m": None}, spec=_tiny_spec(), phase="hcp")
    assert (on_disk["m"], on_disk["m_source"]) == (ref["m"], ref["m_source"]) == (12,
                                                                                  "spec")
    assert on_disk["S_config"] == ref["S_config"]
