"""The confidence half of the state-resolution gate: does the softmax commit to a state?

The eigenvalue rule (``states.transition.is_oversplit``) catches a K whose extra state
the chain flips across within a lag. It does not catch a model whose soft assignments
hover near 1/K: the states then overlap and nothing about them is resolved, whatever the
spectrum says. The check is the normalised confidence

    c_norm = (median over frames and MOBILE atoms of max_k p_k - 1/K) / (1 - 1/K),

already computed by ``entropy.core.estimators`` (``conf_norm``), with an atom MOBILE
when its label entropy is at least ``locked_frac * ln K``. A run fails when
``c_norm < conf_thresh``. What these tests pin:

* the default, 0.07 (the research code's value), is one named constant and every
  caller reads it from there, and the published models pass it;
* the boundary: c_norm EQUAL to the threshold passes, just below it fails, on
  probabilities whose c_norm is worked out by hand;
* ``conf_thresh = 0`` switches the check off and leaves every pre-existing field of a
  diagnosis, and its ``usable``, as they were;
* K = 1 passes at any threshold;
* the config sets it, ``--conf-thresh`` on the command line beats the config, and a
  value outside [0, 1) or not a number is refused before the cache is read;
* a LOCKED atom (one state throughout) does not enter the median;
* ``select_K`` excludes a candidate that fails confidence only when given the c_norm
  of each candidate; without it nothing changes.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from entrovamp.diagnose import format_diagnosis, run_diagnose
from entrovamp.entropy import core
from entrovamp.states import transition
from entrovamp.states.transition import CONF_THRESH, select_K

#: Every top-level key a diagnosis carried before the confidence check existed (no
#: lag_scan block, no output file).
PRE_EXISTING = {"run_dir", "element", "frozen_elements", "K", "N", "n_frames_cached",
                "report_window", "n_frames_reported", "checkpoint", "states", "sieve",
                "cn", "usable"}
#: Added with diagnosis.log (task 20): what the log prints beyond the gate -- where
#: the run and its trajectory are, the windows in ps, and the entropy ladder.
LOG_FIELDS = {"run_folder", "provenance", "trajectory", "model", "windows", "entropy"}
#: Added with the probs_file key: which encoding the diagnosis read (always recorded).
PROBS_FIELDS = {"probs_file"}


def _cache(tmp_path, probs, name="run"):
    """An encode cache in the layout `EncodeCache` reads (as tests/unit/test_diagnose.py)."""
    run = tmp_path / name
    run.mkdir(parents=True, exist_ok=True)
    n_frames, n_atoms, _ = probs.shape
    np.savez(run / "probs.npz",
             **{"probs__Ag": probs.astype(np.float32),
                "traj_lengths": np.array([n_frames]),
                "element_symbols": np.array(["Ag"]),
                "n_per_e_keys": np.array(["Ag"]),
                "n_per_e_values": np.array([n_atoms])})
    return {"run_dir": str(run), "element": "Ag", "start_frac": 0.0, "sieve_frames": 10}


def _rotating(n_frames, n_atoms, top, K):
    """Every atom cycles through the K states, one per frame, with max probability
    ``top`` on its current state and the rest shared evenly. Every atom is mobile (its
    labels visit all K states equally) and no state is dead, so c_norm is exactly
    ``(top - 1/K) / (1 - 1/K)`` -- the max probability is ``top`` on every frame."""
    rest = (1.0 - top) / (K - 1)
    probs = np.full((n_frames, n_atoms, K), rest)
    lab = (np.arange(n_frames)[:, None] + np.arange(n_atoms)[None, :]) % K
    np.put_along_axis(probs, lab[..., None], top, axis=-1)
    return probs


# ------------------------------------------------------------------ the default
def test_the_default_is_0_07_and_is_one_named_constant(tmp_path, monkeypatch):
    assert CONF_THRESH == 0.07
    cfg = _cache(tmp_path, _rotating(40, 4, 0.75, K=2))
    conf = run_diagnose(cfg)["confidence"]
    assert conf["conf_thresh"] == CONF_THRESH and conf["default"] is True

    # every caller reads the constant at call time, so moving it moves them all
    monkeypatch.setattr(transition, "CONF_THRESH", 0.9)
    moved = run_diagnose(cfg)["confidence"]
    assert moved["conf_thresh"] == 0.9 and moved["default"] is True
    assert moved["passes"] is False                       # c_norm 0.5 < 0.9
    clean = (np.array([1.0]), np.array([[1.0, 0.5, 0.3]]))
    two = (np.array([1.0]), np.array([[1.0, 0.5]]))
    assert select_K({2: two, 3: clean}, c_norm={2: 0.95, 3: 0.5}) == 2


# ------------------------------------------------------------------ the boundary
@pytest.mark.parametrize("K, top", [(2, 0.75), (4, 0.625)])
def test_c_norm_equal_to_the_threshold_passes_and_just_below_fails(tmp_path, K, top):
    """K = 2, max p = 0.75: (0.75 - 1/2) / (1 - 1/2) = 0.5. K = 4, max p = 0.625:
    (0.625 - 1/4) / (1 - 1/4) = 0.375 / 0.75 = 0.5. Both exact in float32 and float64,
    so the boundary is tested at the threshold itself, not near it."""
    cfg = _cache(tmp_path, _rotating(40, 4, top, K))
    at = run_diagnose({**cfg, "conf_thresh": 0.5})
    assert at["confidence"]["c_norm"] == 0.5
    assert at["confidence"]["passes"] is True and at["confidence"]["reason"] is None
    assert at["usable"] is True and at["gate"]["failed"] == []

    above = float(np.nextafter(0.5, 1.0))
    below = run_diagnose({**cfg, "conf_thresh": above})
    conf = below["confidence"]
    assert conf["c_norm"] == 0.5 and conf["conf_thresh"] == above
    assert conf["passes"] is False and conf["default"] is False
    assert below["usable"] is False and below["gate"]["failed"] == ["confidence"]
    assert "c_norm 0.500 <" in conf["reason"] and "smaller K" not in conf["reason"]
    assert "close to uniform" in conf["reason"] and "switches it off" not in conf["reason"]
    assert conf["conf_med"] == top                     # the raw value, beside c_norm
    # nothing else moved: the check reports, it does not touch the other fields
    assert below["states"] == at["states"] and below["sieve"] == at["sieve"]
    text = format_diagnosis(below)
    assert "LOW CONFIDENCE" in text and conf["reason"] in text
    assert f"raw median max-probability {top:.3f}" in text
    # what fixes it first, then how to switch the check off
    assert "  to fix: more frames or epochs, or a smaller K; to switch the check off: " \
           "conf_thresh: 0 in the config, or entrovamp diagnose --conf-thresh 0" in text
    assert "switch this check off" not in text
    # said once, in the advice line, not also in the reason above it
    assert text.count("switch") == 1, text


def test_c_norm_is_the_estimators_own_number(tmp_path):
    """One implementation: diagnose reads core.estimators' conf_norm on the report
    window, with the same locked_frac, and does not compute a second one."""
    rng = np.random.default_rng(4)
    probs = rng.dirichlet(np.ones(3) * 0.7, size=(300, 6))
    cfg = _cache(tmp_path, probs)
    rep = run_diagnose({**cfg, "start_frac": 0.3})
    from entrovamp.data import EncodeCache
    cache = EncodeCache(cfg["run_dir"], element="Ag")
    w = slice(*rep["report_window"])
    assert rep["report_window"][0] == 90
    est = core.estimators(cache.states[w], 3, probs=cache.probabilities[w])
    conf = rep["confidence"]
    assert conf["c_norm"] == est["conf_norm"] and conf["conf_med"] == est["conf_med"]
    assert conf["n_mobile"] == est["n_mobile"] and conf["n_locked"] == est["n_locked"]
    assert conf["locked_frac"] == core.LOCKED_FRAC == 0.01
    assert conf["window"] == "report"
    json.dumps(rep)


# ------------------------------------------------------------------ 0 switches it off
def test_conf_thresh_zero_leaves_every_pre_existing_field_and_usable_as_before(tmp_path):
    """max p = 0.52 at K = 2 is c_norm 0.04: it fails the default and no other check,
    so the default and 0 differ in `usable` and in nothing that existed before. At 0,
    without a lag scan, no check can fail (a rare state only warns), whatever c_norm
    is."""
    cfg = _cache(tmp_path, _rotating(60, 4, 0.52, K=2))
    off = run_diagnose({**cfg, "conf_thresh": 0})
    on = run_diagnose(cfg)
    assert set(off) == PRE_EXISTING | {"confidence", "gate"} | LOG_FIELDS | PROBS_FIELDS
    assert off["usable"] is True and off["gate"]["failed"] == []
    assert off["confidence"]["passes"] is True and off["confidence"]["reason"] is None
    assert on["usable"] is False and on["gate"]["failed"] == ["confidence"]
    assert on["confidence"]["c_norm"] == pytest.approx(0.04, abs=1e-6)
    for key in PRE_EXISTING - {"usable"}:
        assert off[key] == on[key], key
    # at 0 the confidence check is off, and nothing else can fail here
    assert set(off["gate"]["checks"]) == {"oversplit", "confidence", "spectral_gap",
                                          "own_motion"}
    assert off["gate"]["not_run"] == ["oversplit", "spectral_gap"]
    assert "check off" in format_diagnosis(off)
    # the verdict line names the check that was switched off, as it names not run
    assert ("usable, but over-splitting was NOT checked (not run: oversplit, "
            "spectral_gap; off: confidence)") in format_diagnosis(off)
    assert "(not run: oversplit, spectral_gap)" in format_diagnosis(on)


def test_conf_thresh_zero_passes_even_a_c_norm_below_zero(tmp_path):
    """A stored softmax that does not sum to one can put the max probability a hair
    under 1/K, and c_norm below 0. Zero means OFF, not "c_norm >= 0"."""
    probs = _rotating(40, 4, 0.50004, K=2) * 0.9999   # max p 0.49999, argmax rotates
    cfg = _cache(tmp_path, probs)
    off = run_diagnose({**cfg, "conf_thresh": 0.0})
    assert off["confidence"]["c_norm"] < 0
    assert off["confidence"]["passes"] is True and off["usable"] is True
    assert run_diagnose({**cfg, "conf_thresh": 1e-9})["confidence"]["passes"] is False


def test_an_empty_state_is_information_and_low_confidence_fails(tmp_path):
    """Atoms flip between states 0 and 1 at max p 0.36 (c_norm (0.36 - 1/3)/(2/3) =
    0.04); state 2 is never the argmax, so it is empty: a rare state in the table, not a
    check. The confidence alone fails."""
    probs = np.empty((100, 3, 3))
    flip = (np.arange(100)[:, None] + np.arange(3)[None, :]) % 2 == 0
    probs[flip] = [0.36, 0.34, 0.30]
    probs[~flip] = [0.34, 0.36, 0.30]
    rep = run_diagnose(_cache(tmp_path, probs))
    assert rep["confidence"]["c_norm"] == pytest.approx(0.04, abs=1e-6)
    assert rep["usable"] is False
    assert rep["gate"]["failed"] == ["confidence"]
    assert "warnings" not in rep["gate"]
    assert rep["states"]["rare_states"] == [2] and rep["states"]["empty_states"] == [2]


# ------------------------------------------------------------------ K = 1
@pytest.mark.parametrize("thresh", [0.0, 0.3, 0.999])
def test_one_state_passes_at_any_threshold(tmp_path, thresh):
    cfg = _cache(tmp_path, np.ones((30, 3, 1)))
    rep = run_diagnose({**cfg, "conf_thresh": thresh})
    assert rep["K"] == 1
    assert rep["confidence"]["c_norm"] == 1.0
    assert rep["confidence"]["passes"] is True and rep["usable"] is True


# ------------------------------------------------------------------ the mobile subset
def test_no_mobile_atom_gives_c_norm_one_and_passes(tmp_path):
    """Every atom locked in one state for the whole window: full commitment by
    definition, so c_norm = 1 and the check passes at any threshold, as in the source
    pipeline's state gate -- not the median of a soft maximum that may sit near 1/K.
    Here two atoms stay in state 0 and two in state 1 (so no state is empty), each at
    max p = 0.55, which over all atoms would be c_norm (0.55 - 0.5)/0.5 = 0.1."""
    probs = np.empty((60, 4, 2))
    probs[:, :2] = [0.55, 0.45]
    probs[:, 2:] = [0.45, 0.55]
    rep = run_diagnose({**_cache(tmp_path, probs), "conf_thresh": 0.99})
    conf = rep["confidence"]
    assert (conf["n_mobile"], conf["n_locked"]) == (0, 4)
    assert conf["c_norm"] == 1.0 and conf["conf_med"] == 1.0
    assert conf["passes"] is True
    assert rep["gate"]["checks"]["confidence"]["status"] == "passed"
    est = core.estimators(np.argmax(probs, -1), 2, probs=probs)
    assert est["conf_norm"] == 1.0 and est["n_mobile"] == 0


def test_a_locked_atom_does_not_enter_the_median(tmp_path):
    """One mobile atom at max p = 0.52 (c_norm (0.52 - 0.5)/0.5 = 0.04) and two atoms
    locked in state 0 at p = 1. Over all three atoms the median would be 1 and c_norm 1;
    over the mobile one it is 0.04, and the run fails the default 0.07. Locked atoms are
    confident by construction, and letting them in would hide a degenerate softmax."""
    mobile = _rotating(50, 1, 0.52, K=2)
    locked = np.zeros((50, 2, 2))
    locked[..., 0] = 1.0
    cfg = _cache(tmp_path, np.concatenate([mobile, locked], axis=1))
    conf = run_diagnose(cfg)["confidence"]
    assert (conf["n_mobile"], conf["n_locked"]) == (1, 2)
    assert conf["c_norm"] == pytest.approx(0.04, abs=1e-6)
    assert conf["passes"] is False
    assert "1 mobile" in conf["reason"]


# ------------------------------------------------------------------ config and CLI
def test_the_config_sets_the_threshold_and_null_means_the_default(tmp_path):
    cfg = _cache(tmp_path, _rotating(40, 4, 0.75, K=2))            # c_norm 0.5
    assert run_diagnose({**cfg, "conf_thresh": 0.6})["confidence"]["passes"] is False
    assert run_diagnose({**cfg, "conf_thresh": 0.4})["confidence"]["passes"] is True
    null = run_diagnose({**cfg, "conf_thresh": None})["confidence"]
    assert null["conf_thresh"] == CONF_THRESH and null["default"] is True


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5, float("nan"), "abc", "0.3", True, [0.3]])
def test_a_threshold_outside_0_1_or_not_a_number_is_refused_before_the_cache(bad):
    with pytest.raises(ValueError, match=r"conf_thresh.*\[0, 1\)"):
        run_diagnose({"run_dir": "no/such/cache", "conf_thresh": bad})


def _experiment(tmp_path, conf_thresh=None):
    exp = tmp_path / "experiments" / "demo"
    (exp / "configs").mkdir(parents=True)
    cfg = _cache(tmp_path, _rotating(40, 4, 0.75, K=2))            # c_norm 0.5
    cfg["diagnose_out"] = "diagnose/d.json"
    if conf_thresh is not None:
        cfg["conf_thresh"] = conf_thresh
    (exp / "configs" / "d.yaml").write_text(yaml.safe_dump(cfg))
    return exp


def test_the_cli_flag_beats_the_config(tmp_path, monkeypatch, capsys):
    from entrovamp.cli import main
    exp = _experiment(tmp_path, conf_thresh=0.6)
    monkeypatch.chdir(exp)

    assert main(["diagnose", "-c", "configs/d.yaml"]) == 0
    conf = json.loads((exp / "diagnose" / "d.json").read_text())["confidence"]
    assert conf["conf_thresh"] == 0.6 and conf["passes"] is False
    assert "LOW CONFIDENCE" in capsys.readouterr().out

    assert main(["diagnose", "-c", "configs/d.yaml", "--conf-thresh", "0.2"]) == 0
    conf = json.loads((exp / "diagnose" / "d.json").read_text())["confidence"]
    assert conf["conf_thresh"] == 0.2 and conf["passes"] is True
    # and it beats a --set of the same key
    assert main(["diagnose", "-c", "configs/d.yaml", "--set", "conf_thresh=0.9",
                 "--conf-thresh", "0"]) == 0
    conf = json.loads((exp / "diagnose" / "d.json").read_text())["confidence"]
    assert conf["conf_thresh"] == 0.0 and conf["passes"] is True


@pytest.mark.parametrize("bad", ["1.2", "-0.5", "abc", "nan"])
def test_the_cli_refuses_a_bad_threshold(tmp_path, monkeypatch, capsys, bad):
    from entrovamp.cli import main
    exp = _experiment(tmp_path)
    monkeypatch.chdir(exp)
    with pytest.raises(SystemExit) as exc:
        main(["diagnose", "-c", "configs/d.yaml", "--conf-thresh", bad])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--conf-thresh" in err and "[0, 1)" in err
    assert not (exp / "diagnose").exists()


def test_only_diagnose_takes_the_flag():
    from entrovamp.cli import main
    with pytest.raises(SystemExit):
        main(["entropy", "-c", "x.yaml", "--conf-thresh", "0.2"])


# ------------------------------------------------------------------ select_K
def _scan(K, lam_K):
    """A one-lag scan whose smallest eigenvalue is ``lam_K``."""
    return np.array([1.0]), np.array([[1.0] + [0.5] * (K - 2) + [lam_K]])


def test_select_K_without_c_norm_is_unchanged():
    cands = {2: _scan(2, 0.3), 3: _scan(3, 0.2), 4: _scan(4, -0.4)}
    assert select_K(cands) == 3
    assert select_K(cands, conf_thresh=0.99) == 3, "conf_thresh alone does nothing"


def test_select_K_skips_a_candidate_that_fails_confidence():
    cands = {2: _scan(2, 0.3), 3: _scan(3, 0.2), 4: _scan(4, 0.1)}
    c = {2: 0.9, 3: 0.4, 4: 0.069}
    assert select_K(cands) == 4
    assert select_K(cands, c_norm=c) == 3                     # 0.069 < 0.07
    assert select_K(cands, c_norm=c, conf_thresh=0.4) == 3    # equal passes
    assert select_K(cands, c_norm=c, conf_thresh=0.41) == 2
    assert select_K(cands, c_norm=c, conf_thresh=0) == 4      # off
    # over-split still excludes, whatever the confidence
    split = {**cands, 4: _scan(4, -0.4)}
    assert select_K(split, c_norm={2: 0.9, 3: 0.9, 4: 0.9}) == 3


def test_select_K_falls_back_to_the_smallest_K_when_nothing_is_selectable():
    cands = {3: _scan(3, 0.2), 4: _scan(4, 0.1)}
    assert select_K(cands, c_norm={3: 0.05, 4: 0.05}) == 3
    assert select_K({3: _scan(3, 0.2), 4: _scan(4, -0.3)},
                    c_norm={3: 0.05, 4: 0.9}) == 3


def test_select_K_lets_one_state_through_and_refuses_a_missing_or_bad_c_norm():
    one = (np.array([1.0]), np.array([[1.0]]))
    assert select_K({1: one, 2: _scan(2, 0.3)}, c_norm={1: 0.0, 2: 0.05}) == 1
    with pytest.raises(ValueError, match=r"c_norm.*K = 3"):
        select_K({2: _scan(2, 0.3), 3: _scan(3, 0.2)}, c_norm={2: 0.9})
    with pytest.raises(ValueError, match=r"conf_thresh.*\[0, 1\)"):
        select_K({2: _scan(2, 0.3)}, c_norm={2: 0.9}, conf_thresh=1.0)


def test_the_published_li3ps4_table_survives_the_confidence_check():
    """Every Li3PS4 run measured has c_norm >= 0.301 (alpha, Li, 300 K, on the report
    window; the research logs' 0.476 for the same run is the RAW median max-probability,
    conf_med), so at the default the K table is the eigenvalue rule's alone. Pinned on
    the golden scans with that floor, and with c_norm just under the default for every
    K: then nothing is selectable and every point falls back to its smallest trained K."""
    golden = json.loads((Path(__file__).parent.parent / "golden"
                         / "kselect_lps_mft.json").read_text())
    cands = {}
    for r in golden["runs"]:
        lags = np.array([r["min_eig_lag_ps"]])
        eig = np.array([[1.0] * (r["K"] - 1) + [r["min_eig_upto_10ps"]]])
        cands.setdefault((r["phase"], r["T"]), {})[r["K"]] = (lags, eig)
    # the golden rows (1, ..., 1, min) carry no eigenvalues at the training lag, so the
    # gap cannot be read from them: the sign rule (gap_max=None) with the confidence
    for (phase, T), c in cands.items():
        want = golden["selected_K"][phase][str(T)]
        assert select_K(c, c_norm={K: 0.301 for K in c}, gap_max=None) == want, (phase, T)
        assert select_K(c, c_norm={K: 0.069 for K in c}, gap_max=None) == min(c), (
            phase, T)


# ------------------------------------------------------------------ the measured runs
#: (run, K, c_norm) measured by `diagnose` on the archived encode caches (report
#: window, mobile atoms), 2026-11-14. The paper's models, and the next K of alpha-AgI.
PUBLISHED = [("alpha-AgI (paper)", 5, 0.117), ("hcp-AgI (paper)", 4, 0.914),
             ("cubic-AgI (paper)", 5, 0.852), ("alpha-Li3PS4 Li 300 K (paper)", 4, 0.301)]


@pytest.mark.parametrize("run, K, c_norm", PUBLISHED)
def test_the_published_models_pass_the_default(run, K, c_norm):
    """At the default every published model passes, each by at least 0.005, so this
    pins a margin rather than just the verdict."""
    from entrovamp.states.transition import confidence_passes
    assert confidence_passes(c_norm, K, CONF_THRESH), run
    assert c_norm - CONF_THRESH >= 0.005 - 1e-12, run


def test_alpha_agi_with_four_states_fails_the_default():
    """alpha-AgI K = 4 measures c_norm 0.066: below 0.07, so the default rejects it while
    passing the K = 5 the paper uses (0.117)."""
    from entrovamp.states.transition import confidence_passes
    assert not confidence_passes(0.066, 4, CONF_THRESH)


def test_the_default_through_diagnose_on_constructed_probabilities(tmp_path):
    """The same verdicts through run_diagnose: K = 4 rotating atoms at max p chosen so
    c_norm = 0.066 (max p = 0.25 + 0.75 * 0.066 = 0.2995) and K = 3 at c_norm 0.075
    (max p = 1/3 + 2/3 * 0.075 = 0.38333...)."""
    fail = run_diagnose(_cache(tmp_path, _rotating(40, 4, 0.2995, K=4), name="k4"))
    assert fail["confidence"]["c_norm"] == pytest.approx(0.066, abs=1e-6)
    assert fail["confidence"]["passes"] is False
    ok = run_diagnose(_cache(tmp_path, _rotating(60, 3, 1 / 3 + 0.05, K=3), name="k3"))
    assert ok["confidence"]["c_norm"] == pytest.approx(0.075, abs=1e-6)
    assert ok["confidence"]["passes"] is True and ok["usable"] is True
