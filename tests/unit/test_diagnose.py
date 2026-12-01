"""The ``diagnose`` driver: "are these states usable?", and nothing new numerically.

Every number it prints is read off an encode cache with the functions the entropy
pipeline itself uses, so what these tests check is the four questions it answers and
the traps each of them has:

* a RARE state is named by OCCUPANCY, with its share, as information in the state
  table (the verdict is the gate's four checks': oversplit, spectral_gap, confidence
  and, where an experiment switches it on, own_motion; tests/unit/test_rare_state_gate.py);
* the checkpoint's loss is read with its SIGN, so the most negative one is "best";
* the sieve's two gates are reported with their margins, not just with a verdict;
* the measured first-shell CN is labelled a diagnostic and never presented as the m.

Plus the one thing it must never do: write to the entropy report's `out` path.
"""
import json

import numpy as np
import pytest
import yaml

from entrovamp.diagnose import format_diagnosis, run_diagnose
from entrovamp.spec import SystemSpec


def _cache(tmp_path, probs, *, positions=None, box=10.0, name="run"):
    """An encode cache in the layout `EncodeCache` reads, optionally with geometry."""
    run = tmp_path / name
    run.mkdir(parents=True, exist_ok=True)
    n_frames, n_atoms, _ = probs.shape
    np.savez(run / "probs.npz",
             **{"probs__Ag": probs.astype(np.float32),
                "traj_lengths": np.array([n_frames]),
                "element_symbols": np.array(["Ag"]),
                "n_per_e_keys": np.array(["Ag"]),
                "n_per_e_values": np.array([n_atoms])})
    if positions is not None:
        cell = np.eye(3) * box
        np.savez(run / "traj.npz", positions=positions.astype(np.float32),
                 cells=np.broadcast_to(cell, (n_frames, 3, 3)).astype(np.float32),
                 atomic_numbers=np.full(n_atoms, 47))
    return {"run_dir": str(run), "element": "Ag"}


def _one_hot(labels, K):
    return np.eye(K, dtype=np.float32)[labels]


def _labels(n_frames, n_atoms, K, *, rare_state=None, seed=0):
    """Random labels, optionally with one state made almost unoccupied."""
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, K, size=(n_frames, n_atoms))
    if rare_state is not None:
        lab[lab == rare_state] = (rare_state + 1) % K
        lab[0, 0] = rare_state                  # exactly one visit
    return lab


def test_a_state_almost_nothing_occupies_is_reported_rare(tmp_path):
    """1 visit in 4000 is 0.00025 occupancy. It is named, with its share, beside every
    other state, as information: a real metastable state can be as rare
    (tests/unit/test_rare_state_gate.py)."""
    lab = _labels(1000, 4, K=4, rare_state=2)
    cfg = _cache(tmp_path, _one_hot(lab, 4))
    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 100})

    assert rep["K"] == 4 and rep["N"] == 4
    assert rep["states"]["rare_states"] == [2]
    assert rep["states"]["occupancy"][2] == pytest.approx(1 / 4000)
    assert rep["usable"] is True
    assert "rare_states" not in rep["gate"]["checks"]
    text = format_diagnosis(rep)
    assert "state 2 is rare: argmax share 0.00025" in text and "smaller K" not in text

    healthy = run_diagnose({**_cache(tmp_path, _one_hot(_labels(1000, 4, K=4), 4),
                                    name="ok"),
                            "start_frac": 0.0, "sieve_frames": 100})
    assert healthy["states"]["rare_states"] == [] and healthy["usable"] is True
    assert "is rare" not in format_diagnosis(healthy)


def test_the_soft_weight_is_reported_beside_the_argmax_occupancy(tmp_path):
    """They are not interchangeable, and the estimator runs on the argmax labels. A
    state can hold a third of the soft weight and win no argmax vote at all, which is
    what this cache is: state 1 is always the runner-up, never the winner."""
    probs = np.tile(np.array([0.4, 0.35, 0.25], dtype=np.float32), (200, 3, 1))
    cfg = _cache(tmp_path, probs)
    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 50})
    occ, soft = rep["states"]["occupancy"], rep["states"]["soft_weight"]
    assert occ == [1.0, 0.0, 0.0]
    assert soft == pytest.approx([0.4, 0.35, 0.25], abs=1e-5)  # float32 cache
    assert rep["states"]["empty_states"] == [1, 2]
    assert "0.35000" in format_diagnosis(rep), "the soft column must be printed"


def test_the_rare_threshold_is_a_reporting_choice_and_can_be_moved(tmp_path):
    lab = _labels(1000, 4, K=4, rare_state=2)
    cfg = _cache(tmp_path, _one_hot(lab, 4))
    loose = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 100,
                          "rare_occupancy": 1e-6})
    assert loose["states"]["rare_states"] == []
    assert loose["states"]["rare_threshold"] == 1e-6


def test_the_best_checkpoint_is_the_most_negative_loss_not_the_largest(tmp_path):
    """The filename's loss carries its sign and the VAMP-2 loss is negative, so
    reading it as "largest number wins" selects the WORST checkpoint in the directory.
    The run_dir of an analysis config is the encode cache, so the models/ directory is
    one level up -- which this also pins."""
    cfg = _cache(tmp_path / "train", _one_hot(_labels(200, 3, K=2), 2),
                 name="encode_cache")
    models = tmp_path / "train" / "models"
    models.mkdir()
    for name in ("best-epoch001-loss-0.9000.ckpt",
                 "best-epoch047-loss-1.5961.ckpt",
                 "last.ckpt"):
        (models / name).write_bytes(b"")

    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 50})
    assert rep["checkpoint"]["name"] == "best-epoch047-loss-1.5961.ckpt"
    assert rep["checkpoint"]["loss"] == -1.5961
    assert "best-epoch047" in format_diagnosis(rep)


def test_a_cache_with_no_checkpoint_says_so_instead_of_failing(tmp_path):
    """An encode cache can be fetched on its own -- that is what the published
    analysis does -- and a diagnosis of it must still produce every other field."""
    cfg = _cache(tmp_path, _one_hot(_labels(200, 3, K=2), 2))
    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 50})
    assert rep["checkpoint"]["name"] is None and rep["checkpoint"]["loss"] is None
    assert "no loss-tagged" in rep["checkpoint"]["note"]
    assert rep["K"] == 2


def test_the_sieve_is_reported_with_both_gates_and_which_one_binds(tmp_path):
    """A verdict alone hides how close it was, and one published phase sits at ratio
    0.0021 against a 0.003 threshold -- 0.7x, i.e. exchangeable by 30% of the gate.
    Both gates must pass for the conditioned estimator, so the SMALLER margin is the
    one holding the verdict, and that is what `binding_gate` names."""
    from entrovamp.entropy import core

    lab = _labels(500, 6, K=3, seed=3)
    cfg = _cache(tmp_path, _one_hot(lab, 3))
    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 200})
    sv = rep["sieve"]

    assert sv["frames"] == 200 and sv["window"] == "separate"
    assert sv["threshold"] == core.SIEVE_THRESH
    assert sv["floor_J_per_K_mol"] == core.SIEVE_FLOOR_J
    assert sv["ratio_over_threshold"] == pytest.approx(
        sv["ratio"] / core.SIEVE_THRESH)
    assert sv["delta_over_floor"] == pytest.approx(
        sv["delta_J_per_K_mol"] / core.SIEVE_FLOOR_J)
    assert sv["binding_gate"] in ("relative", "absolute")
    # the verdict itself is core.sieve_regime's, not a second implementation
    exchangeable, ratio = core.sieve_regime(sv["S_atom_nats"], sv["S_pool_nats"])
    assert sv["ratio"] == pytest.approx(ratio)
    assert sv["regime"] == ("exchangeable" if exchangeable else "non-exchangeable")
    # and the verdict must agree with the margins it prints
    both_pass = sv["ratio_over_threshold"] > 1 and sv["delta_over_floor"] > 1
    assert (sv["regime"] == "non-exchangeable") == both_pass


def test_a_verdict_made_on_the_report_window_announces_itself(tmp_path):
    """There is no method default for the decision window, because one campaign's
    training split applied to another can flip a phase's estimator. Diagnosing on the
    report window is better than not diagnosing -- but it is not the protocol, so it
    must say so rather than look like a verdict."""
    cfg = _cache(tmp_path, _one_hot(_labels(400, 4, K=2), 2))
    rep = run_diagnose({**cfg, "start_frac": 0.5})
    assert rep["sieve"]["window"] == "report"
    assert "not the published protocol" in rep["sieve"]["warning"]
    assert "WARNING" in format_diagnosis(rep)


def test_a_sieve_fraction_is_honoured_as_a_fraction(tmp_path):
    cfg = _cache(tmp_path, _one_hot(_labels(400, 4, K=2), 2))
    rep = run_diagnose({**cfg, "start_frac": 0.5, "sieve_frac": 0.25})
    assert rep["sieve"]["frames"] == 100 and rep["sieve"]["window"] == "separate"


def test_a_decision_window_longer_than_the_trajectory_is_refused(tmp_path):
    cfg = _cache(tmp_path, _one_hot(_labels(100, 4, K=2), 2))
    with pytest.raises(ValueError, match="sieve_frames"):
        run_diagnose({**cfg, "sieve_frames": 101})


def test_both_windows_come_from_the_spec_and_the_config_still_wins(tmp_path):
    """The same two per-system facts the estimator reads, read the same way: a
    diagnosis of a published run must describe the published run's own windows without
    the config repeating them."""
    cfg = _cache(tmp_path, _one_hot(_labels(1000, 4, K=2), 2))
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "sieve_frames": 300, "start_frac": 0.4,
        "phases": {"hcp": {"files": ["h.dump"], "first_shell_cn": {"Ag": 12}}}}))
    spec = SystemSpec.from_yaml(spec_path)

    rep = run_diagnose(dict(cfg), spec=spec, phase="hcp")
    assert rep["report_window"] == [400, 1000, 1]
    assert rep["n_frames_reported"] == 600
    assert rep["sieve"]["frames"] == 300
    assert rep["cn"]["spec_first_shell_cn"] == 12

    over = run_diagnose({**cfg, "skip_frames": 100, "sieve_frames": 50},
                        spec=spec, phase="hcp")
    assert over["report_window"] == [100, 1000, 1] and over["sieve"]["frames"] == 50
    # a config FRACTION must also beat the spec's absolute cut, and vice versa
    abs_spec = tmp_path / "abs.yaml"
    abs_spec.write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "sieve_frames": 300, "skip_frames": 900,
        "phases": {"hcp": {"files": ["h.dump"]}}}))
    frac = run_diagnose({**cfg, "start_frac": 0.1},
                        spec=SystemSpec.from_yaml(abs_spec), phase="hcp")
    assert frac["report_window"] == [100, 1000, 1]


def test_the_measured_cn_is_labelled_a_diagnostic_beside_the_specs_own(tmp_path):
    """The two disagree freely and are meant to: the spec's is the crystallographic
    convention the published S_loc is quoted at, this one is read off the window's own
    g(r). Printing one without the other is how the wrong one gets wired in."""
    rng = np.random.default_rng(0)
    n_frames, side = 40, 4
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1)
    base = grid.reshape(-1, 3) * 3.0
    pos = (base[None] + 0.05 * rng.standard_normal((n_frames, len(base), 3))
           ).reshape(n_frames, -1)
    cfg = _cache(tmp_path, _one_hot(_labels(n_frames, len(base), K=2), 2),
                 positions=pos, box=side * 3.0)
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({
        "name": "X", "data_root": ".",
        "phases": {"hcp": {"files": ["h.dump"], "first_shell_cn": {"Ag": 12}}}}))

    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 10,
                        "traj_npz": str(tmp_path / "run" / "traj.npz")},
                       spec=SystemSpec.from_yaml(spec_path), phase="hcp")
    cn = rep["cn"]
    assert cn["is_a_diagnostic"] is True and "NOT the m" in cn["note"]
    assert cn["spec_first_shell_cn"] == 12
    # 18, not the 12 the spec states and not the 6 nearest neighbours of a simple
    # cubic lattice either: at this jitter g(r)'s first minimum sits beyond the
    # face-diagonal shell, so the count runs 6 + 12. That is the whole point -- it is a
    # number measured off this window, and the estimator must never be handed it.
    assert cn["cn_first_shell"] == 18
    assert cn["cn_first_shell"] != cn["spec_first_shell_cn"]
    text = format_diagnosis(rep)
    assert "DIAGNOSTIC" in text and "spec says 12" in text


def test_without_geometry_the_cn_is_null_and_says_why(tmp_path):
    """An encode cache holds probabilities only, and this step deliberately does not
    spend a multi-GB dump parse to get geometry. Every other field must still be
    produced, and the missing one must explain itself in one line -- the parser's own
    message, which lists every path it tried, goes in a separate field."""
    cfg = _cache(tmp_path, _one_hot(_labels(200, 4, K=2), 2))
    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 50})
    assert rep["cn"]["cn_first_shell"] is None
    assert "traj_npz" in rep["cn"]["unavailable"]
    assert "\n" not in rep["cn"]["unavailable"]
    assert rep["cn"]["unavailable_detail"]
    assert rep["K"] == 2 and rep["sieve"]["frames"] == 50


def test_the_diagnosis_never_writes_where_the_entropy_report_lives(tmp_path, monkeypatch):
    """`out` is a figure's input. A diagnosis landing on it would overwrite a published
    panel's data with something that is not an entropy at all, and the config is shared
    with the entropy step precisely so that nothing drifts between them."""
    monkeypatch.chdir(tmp_path)
    cfg = _cache(tmp_path, _one_hot(_labels(200, 4, K=2), 2))
    out = tmp_path / "figdata" / "entropy_hcp.json"
    out.parent.mkdir()
    out.write_text('{"S_config": 1.0}')

    rep = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 50,
                        "out": "figdata/entropy_hcp.json"})
    assert json.loads(out.read_text()) == {"S_config": 1.0}, "clobbered a figure input"
    assert rep["written_to"] == "diagnose/entropy_hcp.json"
    written = json.loads((tmp_path / "diagnose" / "entropy_hcp.json").read_text())
    assert written["K"] == 2 and "states" in written

    explicit = run_diagnose({**cfg, "start_frac": 0.0, "sieve_frames": 50,
                             "out": "figdata/entropy_hcp.json",
                             "diagnose_out": "elsewhere/d.json"})
    assert explicit["written_to"] == "elsewhere/d.json"


def test_run_dir_is_required(tmp_path):
    with pytest.raises(KeyError, match="run_dir"):
        run_diagnose({"element": "Ag"})


def test_the_cli_prints_the_short_form_and_writes_the_json(tmp_path, monkeypatch, capsys):
    """`entrovamp diagnose -c <config>` on an experiment-shaped tree: the spec is found
    one level above configs/, so the config states neither window."""
    from entrovamp.cli import main

    exp = tmp_path / "experiments" / "demo"
    (exp / "configs").mkdir(parents=True)
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "sieve_frames": 200, "start_frac": 0.3,
        "phases": {"hcp": {"files": ["h.dump"], "first_shell_cn": {"Ag": 12}}}}))
    cfg = _cache(tmp_path, _one_hot(_labels(1000, 4, K=3, rare_state=1), 3))
    (exp / "configs" / "entropy_hcp.yaml").write_text(yaml.safe_dump(
        {**cfg, "phase": "hcp", "out": "figdata/entropy_hcp.json"}))

    monkeypatch.chdir(exp)
    assert main(["diagnose", "-c", "configs/entropy_hcp.yaml"]) == 0
    text = capsys.readouterr().out
    assert "K = 3" in text and "state 1 is rare" in text
    assert "vs threshold 0.003" in text
    written = json.loads((exp / "diagnose" / "entropy_hcp.json").read_text())
    assert written["report_window"] == [300, 1000, 1], "the spec's report window"
    assert written["sieve"]["frames"] == 200, "the spec's decision window"


def test_the_soft_weight_survives_a_production_sized_float32_cache():
    """A float32 cache of 733334 frames x 192 atoms holds 1.4e8 soft weights per
    state. Summed in float32 the running total stops growing near 2**24, so the mean
    soft weight came out 0.119 for BOTH states of a K = 2 model (sum 0.24, not 1),
    beside argmax occupancies of 0.667 and 0.333. 2**24 / 2 + 1e6 rows is enough to
    show it, so the size here is the smallest that does."""
    from entrovamp.diagnose import _occupancy
    rows = 2 ** 23 + 1_000_000
    probs = np.empty((rows, 1, 2), dtype=np.float32)
    probs[:, 0, 0], probs[:, 0, 1] = 0.75, 0.25
    states = np.zeros((rows, 1), dtype=np.int64)
    occ = _occupancy(states, probs, 2, 0.01)
    assert occ["soft_weight"] == pytest.approx([0.75, 0.25], abs=1e-6)
    assert sum(occ["soft_weight"]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("lengths, warned", [([60, 60], True), ([120], False),
                                             (None, False)])
def test_the_ck_test_says_when_it_pools_pairs_across_trajectories(tmp_path, lengths,
                                                                  warned):
    """Several trajectories end to end: the lag scan warns that lagged pairs cross the
    boundary, and the CK test, which pools them the same way, says so too."""
    from types import SimpleNamespace

    from entrovamp.diagnose import _ck_test
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([1.0, 1.0], size=(120, 4)).astype(np.float32)
    cache = SimpleNamespace(probabilities=probs, traj_lengths=lengths, run_dir=tmp_path)
    report = {"lag_scan": {"lags_frames": [2]}, "trajectory": {"dt_ps": 0.01},
              "windows": {"report": {"start": 0, "stop": 120}}}
    if warned:
        with pytest.warns(UserWarning, match="2 trajectories end to end"):
            ck = _ck_test(report, cache)
        assert "cross a trajectory boundary" in ck["warning"]
    else:
        ck = _ck_test(report, cache)
        assert ck["warning"] is None
    assert ck["status"] == "ran"
