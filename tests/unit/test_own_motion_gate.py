"""The own-motion check of the diagnose gate: decisive, and on only where switched on.

An over-split model of a SLOW framework sublattice can pass every eigenvalue check: one
family of sites cut into two halves that every atom of the family visits relaxes like a
real process (positive eigenvalue, no spectral gap), yet no atom moves when its label
flips. The own-motion test (:mod:`entrovamp.states.own_motion`) reads that from the
trajectory: theta = P(an atom's displacement over the window at a state change > over a
stay), 0.5 when the label flips without the atom relocating. Two states merge when a
well-sampled pair has theta below the cut, unless both are Wyckoff sites (states with
committed owners). What these tests pin, on synthetic trajectories:

* a state split with no own motion FAILS (``usable`` False, the reason in the research
  log's wording, the verdict names ``own_motion``);
* two Wyckoff-site states with theta below the cut PASS, the reason naming the pair the
  guard kept;
* states that are relocations (own motion) PASS;
* switched on but no trajectory: ``not run``, in ``gate.not_run``, and the verdict says
  own motion was not checked;
* off (no window for the element, or the config's 0 / null): ``passed`` with ``off``;
* the JSON block and the diagnosis.log block;
* the spec key, the config keys, the displacement in atom blocks, and ``select_K``
  skipping a candidate whose record carries a failed own-motion result.
"""
import json

import numpy as np
import pytest

from entrovamp.diagnose import (format_diagnosis, format_diagnosis_log,
                                own_motion_report, run_diagnose, verdict_line)
from entrovamp.spec import SystemSpec
from entrovamp.states.own_motion import (own_motion_from_displacement, own_motion_test,
                                         window_displacement)
from entrovamp.states.transition import select_K

#: Frame spacing 0.01 ps; the window 0.2 ps = 20 frames.
DT_PS, WINDOW_PS, W = 0.01, 0.2, 20
BOX = 20.0
#: The lag scan, so that the over-split check runs beside this one. The spectral-gap
#: check is off: a state no atom leaves has eigenvalue 1 and these toy chains would
#: fail it for that alone, which is not what is tested here.
SCAN = {"lag_scan": {"lag_min": 1, "lag_max": 20, "n": 6}, "gap_max": 0}


def _spec(window=WINDOW_PS, phase_window=None):
    phase = {"files": ["x.dump"]}
    if phase_window is not None:
        phase["own_motion_window_ps"] = phase_window
    data = {"name": "Synthetic", "data_root": ".", "timestep_fs": 10,
            "type_map": {1: 16, 2: 3}, "phases": {"p": phase}}
    if window is not None:
        data["own_motion_window_ps"] = {"S": window}
    return SystemSpec.from_dict(data)


def _write(tmp_path, labels, pos, K, traj=True, name="run"):
    """An encode cache of one-hot S labels and, with ``traj``, its trajectory npz."""
    run = tmp_path / name
    run.mkdir(parents=True, exist_ok=True)
    T, N = labels.shape
    np.savez(run / "probs.npz",
             **{"probs__S": np.eye(K, dtype=np.float32)[labels],
                "traj_lengths": np.array([T]), "element_symbols": np.array(["S"]),
                "n_per_e_keys": np.array(["S"]), "n_per_e_values": np.array([N])})
    cfg = {"run_dir": str(run), "element": "S", "start_frac": 0.0, "sieve_frames": T}
    if traj:
        np.savez(run / "traj.npz", positions=pos.reshape(T, -1).astype(np.float32),
                 cells=np.tile(np.eye(3) * BOX, (T, 1, 1)).astype(np.float32),
                 atomic_numbers=np.full(N, 16))
        cfg["traj_file"] = str(run / "traj.npz")
    return cfg


def _sites(N, rng):
    return rng.uniform(2.0, BOX - 2.0, size=(N, 3))


def _vibrate(base, T, rng, amp=0.1):
    return base[None] + amp * rng.normal(size=(T,) + base.shape)


def split_family(T=2000, N=40, seed=0):
    """K = 3: half the atoms flip between states 0 and 1 with no displacement (one
    family cut in two halves every atom visits), the other half sit in state 2."""
    rng = np.random.default_rng(seed)
    pos = _vibrate(_sites(N, rng), T, rng)
    lab = np.full((T, N), 2)
    half = N // 2
    flips = rng.random((T, half)) < 0.05
    lab[:, :half] = np.cumsum(flips, axis=0) % 2
    return lab, pos, 3


def guarded_sites(T=2000, N=60, seed=1):
    """K = 3: three groups of atoms committed to states 0, 1, 2; groups 0 and 1 are
    mis-labelled into each other's state for single frames 2 % of the time (boundary
    flicker, no displacement): theta(0,1) ~ 0.5 but both are Wyckoff sites."""
    rng = np.random.default_rng(seed)
    pos = _vibrate(_sites(N, rng), T, rng)
    g = N // 3
    lab = np.repeat(np.array([0] * g + [1] * g + [2] * (N - 2 * g))[None], T, axis=0)
    flick = rng.random((T, 2 * g)) < 0.02
    lab[:, :2 * g] = np.where(flick, 1 - lab[:, :2 * g], lab[:, :2 * g])
    return lab, pos, 3


def hopping(T=2000, N=40, seed=2):
    """K = 2: each atom hops between two sites 3 A apart and its state is the site it
    is on: every state change is a relocation."""
    rng = np.random.default_rng(seed)
    base = _sites(N, rng)
    lab = (np.cumsum(rng.random((T, N)) < 0.01, axis=0) % 2)
    shift = np.array([3.0, 0.0, 0.0])
    pos = _vibrate(base, T, rng) + lab[..., None] * shift
    return lab, pos, 2


def _diag(tmp_path, case, spec=None, **extra):
    lab, pos, K = case
    cfg = {**_write(tmp_path, lab, pos, K, traj=extra.pop("traj", True)), **SCAN,
           **extra}
    return run_diagnose(cfg, spec=_spec() if spec is None else spec, phase="p")


# ------------------------------------------------------------------ the gate check
def test_a_split_with_no_own_motion_fails(tmp_path):
    rep = _diag(tmp_path, split_family())
    check = rep["gate"]["checks"]["own_motion"]
    assert check["status"] == "failed"
    assert rep["usable"] is False and rep["gate"]["failed"] == ["own_motion"]
    om = rep["own_motion"]
    assert om["status"] == "ran" and om["window_frames"] == W and om["window_ps"] == 0.2
    assert abs(om["theta"][0][1] - 0.5) < 0.05 and om["n_events"][0][1] >= 300
    assert om["wyckoff_ids"] == [2] and om["components"] == [[0, 1], [2]]
    t = om["theta"][0][1]
    assert check["reason"] == (f"over-split: K=3 -> 2 states {{0,1}}, {{2}} (merged "
                               f"theta<0.55: 0-1 (theta={t:.4f})); try K=2")
    # the pair that decides, and how far below the cut it is
    assert check["deciding_pair"][:2] == [0, 1] and om["deciding_pair"][2] == t
    assert check["deciding_margin"] == pytest.approx(t - 0.55)
    # (SCAN switches the gap off, and the verdict names it)
    assert verdict_line(rep) == "NOT USABLE: failed own_motion (off: spectral_gap)"
    assert verdict_line(rep, short=False) == ("NOT USABLE -- failed: own_motion (off: "
                                              "spectral_gap)")


def test_two_wyckoff_sites_below_the_cut_pass_and_the_guard_is_named(tmp_path):
    rep = _diag(tmp_path, guarded_sites())
    check = rep["gate"]["checks"]["own_motion"]
    om = rep["own_motion"]
    assert om["theta"][0][1] < 0.55 and om["n_events"][0][1] >= 300
    assert om["is_wyckoff"] == [True, True, True] and om["merge_pairs"] == []
    assert om["guard_pairs"] == [[0, 1, om["theta"][0][1]]]
    assert check["status"] == "passed" and rep["usable"] is True
    assert "kept by the Wyckoff guard" in check["reason"]
    assert f"0-1 (theta={om['theta'][0][1]:.4f})" in check["reason"]
    # 0-1 is guarded, 0-2 and 1-2 never cross: no pair decides
    assert om["deciding_pair"] is None and check["deciding_margin"] is None


def test_states_that_are_relocations_pass(tmp_path):
    rep = _diag(tmp_path, hopping())
    check = rep["gate"]["checks"]["own_motion"]
    assert rep["own_motion"]["theta"][0][1] > 0.9
    assert check["status"] == "passed" and check["guard_pairs"] == []
    t, n = rep["own_motion"]["theta"][0][1], rep["own_motion"]["n_events"][0][1]
    assert check["deciding_pair"] == [0, 1, t, n]
    assert check["deciding_margin"] == pytest.approx(t - 0.55)
    assert check["reason"] == (f"K=2: 2 distinct states, no over-split (theta>=0.55 on "
                               f"every pair with a theta); closest deciding pair 0-1 "
                               f"(theta={t:.4f}, {t - 0.55:.4f} above the cut, {n} "
                               f"crossings)")
    log = " ".join(format_diagnosis_log(rep).split())        # undo the wrapping
    assert f"closest deciding pair (neither both Wyckoff nor under n_min crossings): " \
        f"0-1, theta {t:.4f}" in log
    assert rep["usable"] is True


def test_without_a_trajectory_it_is_not_run_and_the_verdict_says_so(tmp_path):
    rep = _diag(tmp_path, split_family(), traj=False)
    check = rep["gate"]["checks"]["own_motion"]
    assert check["status"] == "not run" and "no trajectory" in check["reason"]
    assert "own_motion" in rep["gate"]["not_run"]
    assert rep["usable"] is True                  # nothing that ran failed
    assert verdict_line(rep) == ("usable, but own motion was NOT checked (not run: "
                                 "own_motion; off: spectral_gap)")
    assert verdict_line(rep, short=False) == ("USABLE, own motion NOT CHECKED (not run: "
                                              "own_motion; off: spectral_gap)")


@pytest.mark.parametrize("spec, extra, switched_off", [
    (_spec(window=None), {}, False),                       # nothing names S
    (_spec(), {"own_motion_window_ps": 0}, True),          # the config switches it off
    (_spec(), {"own_motion_window_ps": None}, True),
    (_spec(window=WINDOW_PS, phase_window={"S": 0}), {}, True),   # the phase's 0 wins
])
def test_off_is_passed_with_off_and_runs_nothing(tmp_path, spec, extra, switched_off):
    rep = _diag(tmp_path, split_family(), spec=spec, **extra)
    check = rep["gate"]["checks"]["own_motion"]
    assert check["status"] == "passed" and check["off"] is True
    assert check["switched_off"] is switched_off
    assert check["reason"].startswith("check off: ")
    # nothing ran, and the report has no own_motion block: its fields are as before
    assert "own_motion" not in rep and rep["usable"] is True
    assert "own_motion" not in rep["gate"]["not_run"]
    # the verdict names it off where someone switched it off, and is silent for an
    # element it was never switched on for (SCAN switches the gap off: named too)
    off = "spectral_gap, own_motion" if switched_off else "spectral_gap"
    assert verdict_line(rep) == f"usable: every check that ran passed (off: {off})"


def test_the_config_window_wins_over_the_spec(tmp_path):
    rep = _diag(tmp_path, split_family(), spec=_spec(window=None),
                own_motion_window_ps=WINDOW_PS)
    assert rep["own_motion"]["window_from"] == "the config"
    assert rep["gate"]["checks"]["own_motion"]["status"] == "failed"


def test_the_cut_and_the_wyckoff_share_are_config_keys(tmp_path):
    # a cut below every theta: nothing merges
    rep = _diag(tmp_path, split_family(), own_motion_cut=0.3)
    assert rep["gate"]["checks"]["own_motion"]["status"] == "passed"
    assert rep["own_motion"]["theta_cut"] == 0.3
    # a Wyckoff share no state reaches: the guarded pair merges
    rep = _diag(tmp_path, guarded_sites(), own_motion_wyckoff_frac=0.9)
    assert rep["own_motion"]["wyckoff_ids"] == []
    assert rep["gate"]["checks"]["own_motion"]["status"] == "failed"


@pytest.mark.parametrize("key, value", [("own_motion_window_ps", -1),
                                        ("own_motion_window_ps", "300"),
                                        ("own_motion_cut", 1.5),
                                        ("own_motion_wyckoff_frac", 0)])
def test_malformed_keys_are_refused(tmp_path, key, value):
    with pytest.raises(ValueError, match=key):
        _diag(tmp_path, split_family(), **{key: value})


def test_k_1_is_not_applicable_before_any_position_is_read(tmp_path):
    """No trajectory at all: K = 1 is decided from the labels, not 'not run'."""
    lab, pos, _ = split_family()
    rep = _diag(tmp_path, (np.zeros_like(lab), pos, 1), traj=False)
    check = rep["gate"]["checks"]["own_motion"]
    assert check["status"] == "not applicable" and rep["own_motion"]["K"] == 1
    assert "own_motion" not in rep["gate"]["not_run"]


def test_a_window_under_two_frames_is_an_error_naming_it(tmp_path):
    with pytest.raises(ValueError, match=r"0\.01 ps is 1 frame\(s\) at a frame spacing "
                                         r"of 0\.01 ps"):
        _diag(tmp_path, split_family(), own_motion_window_ps=0.01)


def test_the_verdict_agrees_with_one_or_two_unchecked_items(tmp_path):
    lab, pos, K = split_family()
    cfg = {**_write(tmp_path, lab, pos, K, traj=False), "gap_max": 0}
    rep = run_diagnose(cfg, spec=_spec(), phase="p")      # no lag scan, no trajectory
    assert verdict_line(rep).startswith(
        "usable, but over-splitting and own motion were NOT checked (not run: ")
    assert verdict_line(rep, short=False).startswith(
        "USABLE, over-splitting and own motion NOT CHECKED (not run: ")
    rep = _diag(tmp_path, split_family(), traj=False)     # lag scan: one item
    assert verdict_line(rep).startswith("usable, but own motion was NOT checked")


def test_the_window_needs_the_frame_spacing(tmp_path):
    spec = SystemSpec.from_dict({"name": "X", "data_root": ".", "type_map": {1: 16},
                                 "own_motion_window_ps": {"S": 0.2},
                                 "phases": {"p": {"files": ["x.dump"]}}})
    with pytest.raises(ValueError, match="frame spacing"):
        _diag(tmp_path, split_family(), spec=spec)


def test_the_json_and_the_log_carry_the_block(tmp_path):
    out = tmp_path / "diag" / "diagnosis.json"
    rep = _diag(tmp_path, split_family(), diagnose_out=str(out))
    saved = json.loads(out.read_text())
    om = saved["own_motion"]
    for key in ("theta", "n_events", "window_frames", "window_ps", "theta_cut",
                "wyckoff_frac", "n_min", "owners", "is_wyckoff", "wyckoff_ids",
                "merge_pairs", "guard_pairs", "components", "M", "frames",
                "traj_start", "displacement", "status"):
        assert key in om, key
    assert om["frames"] == [0, 2000] and om["M"] == 2
    assert saved["gate"]["checks"]["own_motion"]["status"] == "failed"
    log = out.with_suffix(".log").read_text()
    # the research run.log's box-drawing rules are the only non-ASCII characters
    assert set(c for c in log if not c.isascii()) <= set("═─│┌└├┬┼┴┐┘┤")
    assert "own-motion check [S]: K=3, window W = 20 frames = 0.2 ps" in log
    assert "over-split: K=3 -> 2 states {0,1}, {2}" in log
    assert "Wyckoff states" in log and "n_events" in log
    assert "VERDICT: NOT USABLE -- failed: own_motion" in log
    short = format_diagnosis(rep)
    assert "own motion" in short and "NOT USABLE: failed own_motion" in short
    assert format_diagnosis_log(rep) + "\n" == log


def test_own_motion_report_is_the_gate_check_alone(tmp_path):
    lab, pos, K = split_family()
    cfg = _write(tmp_path, lab, pos, K)
    alone = own_motion_report(cfg, spec=_spec(), phase="p")
    full = run_diagnose(cfg, spec=_spec(), phase="p")
    assert alone["check"] == full["gate"]["checks"]["own_motion"]
    a = {k: v for k, v in alone["own_motion"].items() if k != "wall_s"}
    b = {k: v for k, v in full["own_motion"].items() if k != "wall_s"}
    assert a == b


# ------------------------------------------------------------------ the pieces
def test_the_displacement_does_not_depend_on_the_atom_block():
    lab, pos, _ = hopping(T=300, N=10)
    cells = np.tile(np.eye(3) * BOX, (300, 1, 1))
    whole = window_displacement(pos, cells, W)
    for block in (1, 3, 7, 10, 64):
        np.testing.assert_array_equal(window_displacement(pos, cells, W, block), whole)
    np.testing.assert_array_equal(
        window_displacement(pos.astype(np.float32), cells, W),
        window_displacement(pos.astype(np.float32).astype(np.float64), cells, W))


def test_the_displacement_unwraps_across_the_box():
    """An atom drifting through the periodic boundary: the minimum-image steps sum to
    the true path, not the wrapped jump."""
    T = 50
    x = (np.arange(T) * 0.5 + 18.0) % BOX
    pos = np.zeros((T, 1, 3))
    pos[:, 0, 0] = x
    D = window_displacement(pos, np.tile(np.eye(3) * BOX, (T, 1, 1)), 10)
    np.testing.assert_allclose(D, 5.0)


def test_own_motion_test_is_the_two_pieces():
    lab, pos, _ = split_family(T=600, N=20)
    cells = np.tile(np.eye(3) * BOX, (600, 1, 1))
    a = own_motion_test(lab, pos, cells, lag=1, window=W)
    b = own_motion_from_displacement(lab, window_displacement(pos, cells, W), W)
    np.testing.assert_array_equal(a["theta"], b["theta"])
    assert a["blocks"] == b["blocks"] and a["owners"] == b["owners"]


def test_the_spec_key_is_per_element_and_checked():
    spec = _spec(window=300, phase_window={"S": 100})
    assert spec.own_motion_window_ps_for("p", "S") == 100.0
    assert spec.own_motion_window_ps_for(None, "S") == 300.0
    assert spec.own_motion_window_ps_for("p", "Li") is None
    base = {"name": "X", "data_root": ".", "type_map": {1: 16},
            "phases": {"p": {"files": ["x.dump"]}}}
    with pytest.raises(ValueError, match="own_motion_window_ps"):
        SystemSpec.from_dict({**base, "own_motion_window_ps": 300})
    with pytest.raises(ValueError, match="not in the system's type_map"):
        SystemSpec.from_dict({**base, "own_motion_window_ps": {"s": 300}})


# ------------------------------------------------------------------ select_K
def _scan(K, lam_K=0.5):
    lags = np.array([0.18, 1.0, 5.0])
    row = [1.0] + [0.99 - 0.01 * k for k in range(K - 2)] + [lam_K]
    return lags, np.array([row] * 3)


def test_select_K_skips_a_candidate_that_fails_own_motion():
    cands = {2: _scan(2), 3: (*_scan(3), {"status": "failed"})}
    assert select_K(cands, gap_max=None) == 2
    cands[3] = (*_scan(3), {"status": "passed"})
    assert select_K(cands, gap_max=None) == 3


def test_select_K_judges_a_candidate_without_an_own_motion_result_on_the_rest():
    assert select_K({2: _scan(2), 3: _scan(3)}, gap_max=None) == 3
    assert select_K({2: _scan(2), 3: (*_scan(3), None)}, gap_max=None) == 3
    # the raw test result works too: fewer distinct states than K is a failure
    raw = {"K": 3, "M": 2, "overspilt": True}
    assert select_K({2: _scan(2), 3: (*_scan(3), raw)}, gap_max=None) == 2
