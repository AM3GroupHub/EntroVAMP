"""A rarely occupied state is INFORMATION in the state table, never a gate check.

A state below ``rare_occupancy`` (argmax share on the report window, default 0.01) can
be a K chosen too large, but it is also what a real metastable state looks like in an
ordered phase: a hop or an interstitial excursion that atoms visit for picoseconds at a
time, 0.1 % to 1 % of the votes, with a positive smallest eigenvalue at every scanned
lag. The paper's K rule reads the transition-matrix eigenvalues (the over-split rule and
the spectral gap), never the occupancy alone. What these tests pin:

* a metastable rare state (share 0.005, every lambda_K positive) is USABLE with
  nothing in the verdict line; it is listed in ``states.rare_states`` with the plug-in
  bound ``-p ln p R`` in J/(K mol) (``states.rare_bound_J_per_K_mol``), marked ``<-
  rare`` in the table, and described by one neutral line (no WARNING, no "smaller K");
* the removed keys ``dead_states_fail``, ``dead_occupancy`` (and ``gap_warn``) are
  refused before the cache is read, with the message naming what replaced them, also
  through ``--set``;
* an over-split model (negative lambda_K) is not usable;
* an EMPTY state (no argmax vote at all, soft weight 0 too) breaks no estimator --
  S_pool, S_atom and S_loc are those of the K - 1 model, the lag scan and the Markov
  block stay finite -- and gets one neutral line, "state k is never the most probable
  state".
"""
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from entrovamp.constants import R_GAS
from entrovamp.diagnose import format_diagnosis, format_diagnosis_log, run_diagnose
from entrovamp.entropy import core
from entrovamp.entropy.conditional import s_loc_sitefree

#: A lag scan every model here can afford: lags 1..20 frames at 0.01 ps, all within
#: the default tmax_ps.
SCAN = {"dt_ps": 0.01, "lag_scan": {"lag_min": 1, "lag_max": 20, "n": 12}}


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
    return {"run_dir": str(run), "element": "Ag", "start_frac": 0.0,
            "sieve_frames": 1000}


def _labels(period, n_frames=2000, n_atoms=10, rare_dwell=100):
    """K = 3 labels: every atom alternates between states 0 and 1 in blocks of
    ``period // 2`` frames (atoms phase-shifted), and atom 0 sits in state 2 for
    ``rare_dwell`` consecutive frames in the middle of the run: a METASTABLE rare state,
    share ``rare_dwell / (n_frames * n_atoms)``. ``rare_dwell = 0`` leaves state 2
    empty."""
    t = np.arange(n_frames)[:, None] + 20 * np.arange(n_atoms)[None, :]
    lab = (t // (period // 2)) % 2
    mid = n_frames // 2
    lab[mid:mid + rare_dwell, 0] = 2
    return lab


def _soft(lab, K=3, top=0.97):
    """Probabilities ``top`` on the label and the rest spread evenly: a fixed linear
    map of the one-hot matrix, so the soft transition matrix has the one-hot one's
    eigenvalues, and the mean soft weight of a state is worked out by hand."""
    rest = (1.0 - top) / (K - 1)
    return np.eye(K)[lab] * (top - rest) + rest


# ------------------------------------------------------------------ a rare state
def test_a_metastable_rare_state_is_information_and_the_run_is_usable(tmp_path):
    lab = _labels(400)                         # lambda_2 = 1 - L/100 at L <= 200
    cfg = _cache(tmp_path, _soft(lab))
    rep = run_diagnose({**cfg, **SCAN})

    share = 100 / 20000
    soft = share * 0.97 + (1 - share) * 0.015
    st = rep["states"]
    assert st["rare_states"] == [2] and st["rare_threshold"] == 0.01
    assert st["occupancy"][2] == pytest.approx(share)
    assert st["soft_weight"][2] == pytest.approx(soft, abs=1e-6)   # float32 cache
    # -p ln p on the argmax share, in the units of S_pool in the entropy report
    assert st["rare_bound_J_per_K_mol"] == pytest.approx([-share * np.log(share) * R_GAS])
    assert st["rare_bound_J_per_K_mol"][0] == pytest.approx(0.2203, abs=1e-4)
    assert rep["lag_scan"]["oversplit"] is False and rep["lag_scan"]["min_eig"] > 0.5
    assert rep["usable"] is True
    gate = rep["gate"]
    assert gate["passes"] is True and gate["failed"] == [] and gate["not_run"] == []
    assert set(gate["checks"]) == {"oversplit", "confidence", "spectral_gap",
                                   "own_motion"}
    assert "warnings" not in gate
    assert gate["checks"]["spectral_gap"]["status"] == "passed"

    text = format_diagnosis(rep)
    line = next(l for l in text.splitlines() if "state 2 is rare" in l)
    assert line.strip() == ("state 2 is rare: argmax share 0.005, soft weight 0.0198, "
                            "plug-in bound -p ln p R = 0.22 J/(K mol) (below "
                            "rare_occupancy 0.01)")
    assert "WARNING" not in text and "smaller K" not in text and "dead" not in text
    assert text.splitlines()[-1].startswith("usable: every check that ran passed")
    assert "usable: every check that ran passed" in text and "(warning" not in text

    log = format_diagnosis_log(rep)
    row = next(line for line in log.splitlines()
               if line.strip().startswith("2 ") and "0.00500" in line)
    assert "<- rare" in row
    assert "state 2 is rare: argmax share 0.005" in log
    assert "information, not a check" in log
    assert "VERDICT: USABLE -- every check that ran passed" in log
    assert "WARNING" not in log and "dead" not in log and "(warning" not in log


def _verdict(log: str) -> str:
    return next(line for line in log.splitlines() if line.startswith("VERDICT:"))


def test_without_a_lag_scan_the_verdict_names_the_missing_checks(tmp_path):
    """The eigenvalue rule and the gap are then not run; ``usable`` is what the checks
    that ran decide, and no line that says "usable" leaves the missing checks out. The
    rare state is listed as without a scan."""
    rep = run_diagnose(_cache(tmp_path, _soft(_labels(400))))
    gate = rep["gate"]
    assert gate["checks"]["oversplit"]["status"] == "not run"
    assert gate["not_run"] == ["oversplit", "spectral_gap"]
    assert rep["usable"] is True and rep["states"]["rare_states"] == [2]

    text = format_diagnosis(rep)
    assert ("usable, but over-splitting was NOT checked "
            "(not run: oversplit, spectral_gap)") in text
    assert "to check over-splitting: add lag_scan: {lag_min:" in text
    for line in text.splitlines():
        if "usable" in line.lower() and "usable?" not in line:
            assert "NOT checked" in line, line

    log = format_diagnosis_log(rep)
    assert _verdict(log) == ("VERDICT: USABLE, over-splitting NOT CHECKED "
                             "(not run: oversplit, spectral_gap)")
    assert "to check over-splitting: add lag_scan: {lag_min:" in log


def test_a_failing_run_without_a_lag_scan_names_the_missing_checks_too(tmp_path):
    cfg = _cache(tmp_path, _soft(_labels(400)))
    rep = run_diagnose({**cfg, "conf_thresh": 0.99})
    assert rep["usable"] is False
    assert ("NOT USABLE: failed confidence, and over-splitting was NOT checked "
            "(not run: oversplit, spectral_gap)") in format_diagnosis(rep)
    assert _verdict(format_diagnosis_log(rep)) == (
        "VERDICT: NOT USABLE -- failed: confidence; over-splitting NOT CHECKED "
        "(not run: oversplit, spectral_gap)")


def test_no_rare_state_no_line(tmp_path):
    lab = _labels(400, rare_dwell=400)         # share 0.02, above the 0.01 default
    rep = run_diagnose({**_cache(tmp_path, _soft(lab)), **SCAN})
    assert rep["states"]["rare_states"] == [] and rep["states"]["rare_bound_J_per_K_mol"] == []
    text = format_diagnosis(rep)
    assert "is rare" not in text and "<-- rare" not in text
    assert "all 3 states occupied above 0.01" in text
    assert text.splitlines()[-1].startswith("usable: every check that ran passed")


# ------------------------------------------------------------------ removed keys
@pytest.mark.parametrize("key, value, words", [
    ("dead_states_fail", True, "dead_states_fail is no longer a diagnose key: removed"),
    ("dead_states_fail", False, "states.rare_states"),
    ("dead_occupancy", 0.02, "dead_occupancy is no longer a diagnose key: renamed "
                             "rare_occupancy"),
    ("gap_warn", 100, "gap_warn is no longer a diagnose key: renamed gap_max"),
])
def test_the_removed_keys_are_refused_with_a_pointer(tmp_path, key, value, words):
    """Refused before the cache is read: the run_dir here does not exist."""
    with pytest.raises(ValueError, match=re.escape(words)):
        run_diagnose({"run_dir": str(tmp_path / "nowhere"), key: value})


def test_the_removed_keys_are_refused_through_the_command_line(tmp_path, capsys):
    from entrovamp.cli import main

    cfg = _cache(tmp_path, _soft(_labels(400)))
    path = tmp_path / "diag.yaml"
    path.write_text(yaml.safe_dump({**cfg, "diagnose_out": str(tmp_path / "d.json")}))
    assert main(["diagnose", "-c", str(path)]) == 0
    capsys.readouterr()
    for key, value in (("dead_states_fail", "true"), ("dead_occupancy", "0.02")):
        # the command reports a refusal in one line; its cause is run_diagnose's
        # ValueError
        with pytest.raises(SystemExit,
                           match=f"entrovamp diagnose: {key} is no longer a diagnose "
                                 f"key") as exc:
            main(["diagnose", "-c", str(path), "--set", f"{key}={value}"])
        assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize("bad", ["0.01", True, -0.1, 1.0, float("nan")])
def test_rare_occupancy_must_be_a_share(tmp_path, bad):
    with pytest.raises(ValueError, match="rare_occupancy"):
        run_diagnose({"run_dir": str(tmp_path / "nowhere"), "rare_occupancy": bad})


# ------------------------------------------------------------------ over-split still fails
def test_an_oversplit_model_is_not_usable(tmp_path):
    """States 0 and 1 flipped with a period of 20 frames: lambda_K = 1 - L/5 reaches -1
    at L = 10. The rare state is there too, and is not a failure."""
    lab = _labels(20)
    rep = run_diagnose({**_cache(tmp_path, _soft(lab)), **SCAN})
    assert rep["lag_scan"]["oversplit"] is True and rep["lag_scan"]["min_eig"] < -0.5
    assert rep["usable"] is False
    assert rep["gate"]["failed"] == ["oversplit"]
    assert "a smaller K is indicated" in rep["gate"]["checks"]["oversplit"]["reason"]


# ------------------------------------------------------------------ an empty state
def test_an_empty_state_breaks_no_estimator_and_gets_one_neutral_line(tmp_path):
    """State 2 never wins an argmax vote and, one-hot, has soft weight 0 as well: the
    harshest form of empty. Every estimator downstream guards it -- the plug-in sums
    skip or clip zero counts, S_loc counts only the codes that occur, the soft
    transition matrix carries a ridge -- so the K = 3 numbers are the K = 2 ones and
    the state is reported, not failed."""
    lab = _labels(400, rare_dwell=0)
    assert not (lab == 2).any()
    one_hot = np.eye(3)[lab]
    rep = run_diagnose({**_cache(tmp_path, one_hot), **SCAN})

    st = rep["states"]
    assert st["empty_states"] == [2] and st["rare_states"] == [2]
    assert st["rare_bound_J_per_K_mol"] == [0.0] and st["soft_weight"][2] == 0.0
    assert rep["usable"] is True
    text = format_diagnosis(rep)
    assert "state 2 is never the most probable state" in text
    assert "state 2 is never the most probable state" in format_diagnosis_log(rep)

    # the diagnosis's own numbers stay finite
    assert np.isfinite(rep["sieve"]["S_pool_nats"]) and np.isfinite(rep["sieve"]["ratio"])
    assert np.all(np.isfinite(rep["lag_scan"]["eig"]))
    assert rep["markov_by_window"]["report"]["vamp2"] is not None
    assert np.isfinite(rep["markov_by_window"]["vampe"]["value"])

    # and the entropy ladder is the K - 1 model's, exactly
    three, two = core.estimators(lab, 3), core.estimators(lab, 2)
    assert three["Spool"] == pytest.approx(two["Spool"], rel=1e-12)
    assert three["Sa"] == pytest.approx(two["Sa"], rel=1e-12)
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 10.0, size=(200, lab.shape[1], 3))
    s3 = s_loc_sitefree(pos, lab[:200], np.full(3, 10.0), K=3, m=4)
    s2 = s_loc_sitefree(pos, lab[:200], np.full(3, 10.0), K=2, m=4)
    assert np.isfinite(s3["S_loc_nats"])
    assert s3["S_loc_nats"] == pytest.approx(s2["S_loc_nats"], rel=1e-12)
    assert s3["mm"] == pytest.approx(s2["mm"], rel=1e-12)


def test_several_rare_states_are_listed_state_by_state():
    """The hcp-AgI K = 4 occupancies (argmax | soft): two states below 0.01, one line
    each, with its own share, soft weight and bound."""
    from entrovamp.diagnose import _rare_lines

    occ = [0.0148, 2.8e-5, 0.9792, 0.0059]
    st = {"rare_states": [1, 3], "empty_states": [], "rare_threshold": 0.01,
          "occupancy": occ, "soft_weight": [0.0789, 0.0031, 0.9018, 0.0162],
          "rare_bound_J_per_K_mol": [-p * np.log(p) * R_GAS for p in (2.8e-5, 0.0059)]}
    lines = _rare_lines(st)
    assert lines[0].startswith("state 1 is rare: argmax share 2.8e-05, soft weight 0.0031")
    assert lines[1].startswith("state 3 is rare: argmax share 0.0059, soft weight 0.0162")
    assert len(lines) == 2


def test_a_state_with_no_argmax_vote_but_soft_weight_is_empty_and_carries_its_weight(
        tmp_path):
    """State 1 always holds 0.35 and state 2 0.25 of the softmax, and never the argmax:
    empty on the labels the estimators read (share 0, bound 0), with its soft weight
    reported beside it."""
    probs = np.tile(np.array([0.4, 0.35, 0.25]), (200, 3, 1))
    rep = run_diagnose({**_cache(tmp_path, probs), "sieve_frames": 50})
    st = rep["states"]
    assert st["rare_states"] == [1, 2] and st["empty_states"] == [1, 2]
    assert st["rare_bound_J_per_K_mol"] == [0.0, 0.0]
    assert st["soft_weight"][1:] == pytest.approx([0.35, 0.25], abs=1e-6)
    assert rep["usable"] is True
    text = format_diagnosis(rep)
    assert "state 1 is rare: argmax share 0, soft weight 0.35" in text
    assert "state 2 is never the most probable state" in text


# ------------------------------------------------------------------ the shipped configs
REPO = Path(__file__).resolve().parents[2]


def _diagnose_configs(exp: Path) -> list[Path]:
    """The configs ``run/04_diagnose.sh`` hands to ``entrovamp diagnose``, with a
    ``for ph in ...`` loop over ``configs/entropy_${ph}.yaml`` expanded, or, for a step
    that runs on your own data, ``own_diagnose`` over ``configs/train_*.yaml``."""
    script = (exp / "run" / "04_diagnose.sh").read_text()
    if 'own_diagnose "$name" "configs/entropy_$name.yaml"' in script:
        return [exp / "configs" / f"entropy_{p.stem[len('train_'):]}.yaml"
                for p in sorted((exp / "configs").glob("train_*.yaml"))]
    names = re.findall(r"diagnose -c \"?configs/([^\"\s]+\.yaml)", script)
    loop = re.search(r"for ph in ([a-z ]+);", script)
    out = []
    for name in names:
        if "${ph}" in name:
            out += [exp / "configs" / name.replace("${ph}", ph)
                    for ph in loop.group(1).split()]
        else:
            out.append(exp / "configs" / name)
    return out


@pytest.mark.parametrize("experiment", ["entropy_agi"])
def test_every_shipped_diagnose_config_runs_the_lag_scan_at_its_training_lag(
        experiment):
    """Without the block the paper's K rule never runs and a rare state stays
    unresolved, so each config the experiment's diagnose step reads carries one,
    starting at the lag its model was trained at (``data.lag`` of the matching train
    config)."""
    exp = REPO / "experiments" / experiment
    configs = _diagnose_configs(exp)
    assert configs, "04_diagnose.sh names no config"
    for path in configs:
        cfg = yaml.safe_load(path.read_text())
        block = cfg.get("lag_scan")
        assert isinstance(block, dict) and "lag_min" in block, f"{path.name}: no lag_scan"
        train = exp / "configs" / path.name.replace("entropy_", "train_")
        lag = yaml.safe_load(train.read_text())["data"]["lag"]
        assert block["lag_min"] == lag, (path.name, block["lag_min"], lag)


def test_entropy_ignores_the_keys_only_diagnose_reads(tmp_path):
    """``lag_scan``, ``rare_occupancy``, ``gap_max`` and ``conf_thresh`` sit in
    the configs ``entrovamp entropy`` also reads; the report it computes is the same
    with them or without them."""
    from entrovamp.entropy.pipeline import run_entropy

    tiny = REPO / "data" / "tiny" / "agi_hcp_400K"
    run = tmp_path / "run"
    run.mkdir()
    for name in ("probs.npz", "traj.npz"):
        shutil.copy(tiny / name, run / name)
    base = {"run_dir": str(run), "element": "Ag", "sieve_frames": 100, "m": 12}
    plain = run_entropy(base)
    extra = run_entropy({**base, "lag_scan": {"lag_min": 5}, "rare_occupancy": 0.5,
                         "gap_max": 3, "conf_thresh": 0.9, "dt_ps": 0.01})
    assert extra == plain


#: The keys of the shipped quickstart diagnose config that only `diagnose` reads.
_DIAGNOSE_ONLY = ("lag_scan",)


def test_entropy_through_the_cli_ignores_a_shipped_configs_diagnose_keys(tmp_path,
                                                                         capsys):
    """The same claim through the command line's config loader, on a SHIPPED config
    that carries a lag_scan block: `entrovamp entropy -c
    experiments/quickstart/configs/diagnose.yaml` (its system.yaml found beside
    configs/, as the CLI finds it) on the bundled tiny run gives the report of the same
    config with the diagnose-only keys removed."""
    import json

    import yaml

    from entrovamp import cli

    shipped = REPO / "experiments" / "quickstart" / "configs" / "diagnose.yaml"
    cfg = yaml.safe_load(shipped.read_text())
    assert set(_DIAGNOSE_ONLY) <= set(cfg) and cfg["lag_scan"]["lag_min"] == 5
    tiny = REPO / "data" / "tiny" / "agi_hcp_400K"
    run = tmp_path / "run"
    run.mkdir()
    for name in ("probs.npz", "traj.npz"):
        shutil.copy(tiny / name, run / name)
    at_run = ["--set", f"run_dir={run}", "--set", f"traj_file={run / 'traj.npz'}"]

    assert cli.main(["entropy", "-c", str(shipped), *at_run]) == 0
    with_keys = json.loads(capsys.readouterr().out)
    # the same config without them, beside the shipped one's system.yaml
    stripped = tmp_path / "configs" / "entropy.yaml"
    stripped.parent.mkdir()
    stripped.write_text(yaml.safe_dump(
        {**{k: v for k, v in cfg.items() if k not in _DIAGNOSE_ONLY},
         "system": str(shipped.parent.parent / "system.yaml")}))
    assert cli.main(["entropy", "-c", str(stripped), *at_run]) == 0
    without = json.loads(capsys.readouterr().out)
    assert with_keys == without
    assert with_keys["S_pool"] > 0
