"""The sieve's two thresholds are configuration, with the paper's values as defaults.

The paper's rule (Methods, Eq. ``sieve_gap``) reports ``S_loc`` when
``Delta / S_pool > 0.003`` AND ``R * Delta > 0.01`` J/(K mol), ``S_atom`` otherwise.
It also keeps Li in Li3PS4 on ``S_loc`` at every temperature, including the points
where that rule would switch to ``S_atom`` (alpha 700 K sits just under the relative
gate). The source expresses that by passing ``--sieve_thresh 0 --sieve_floor 0`` to
its driver; here it is the pair of keys ``sieve_thresh`` / ``sieve_floor_J``, in a
config or per (phase, element) in ``system.yaml``.

The labels below are built from EXACT per-atom counts (only their order is random),
so the one-body marginals, and with them the sieve ratio, are fixed by construction
rather than by a seed: each atom's occupancy is a common distribution pushed by
``+-eps`` between two states, which puts ``Delta / S_pool`` a little under 0.003.
"""
import json

import numpy as np
import pytest
import yaml

from entrovamp.constants import R_GAS
from entrovamp.entropy import core
from entrovamp.entropy.pipeline import entropy_report, run_entropy, spec_defaults
from entrovamp.spec import SystemSpec

N_ATOMS, N_FRAMES, FORCED_M = 6, 3000, 2


def _near_threshold_labels(p, eps, seed=0):
    """(T, N) labels whose per-atom counts are exactly ``round(T * (p +- eps))``."""
    rng = np.random.default_rng(seed)
    K = len(p)
    out = np.empty((N_FRAMES, N_ATOMS), dtype=np.int64)
    for i in range(N_ATOMS):
        q = np.array(p, dtype=float)
        shift = eps if i % 2 == 0 else -eps
        q[0] += shift
        q[1] -= shift
        counts = np.round(q * N_FRAMES).astype(int)
        counts[-1] = N_FRAMES - counts[:-1].sum()
        out[:, i] = rng.permutation(np.repeat(np.arange(K), counts))
    return out, K


def _li_like():
    """Ratio under 0.003, gap ABOVE the 0.01 J/(K mol) floor -- the archived Li rows'
    shape: alpha 700 K's encode cache, on the 233333-frame decision window, gives ratio
    0.00291 (the paper's 0.0029) with R * Delta = 0.0327 J/(K mol), so only the
    relative gate holds it on S_atom."""
    return _near_threshold_labels((0.25, 0.25, 0.25, 0.25), 0.025)


def _floor_bound():
    """Ratio under 0.003 AND gap under the floor: a skewed two-state field whose
    S_pool is small, so the same relative size is a vanishing absolute one."""
    return _near_threshold_labels((0.93, 0.07), 0.0075)


def _geometry(n_frames=N_FRAMES, seed=0):
    """A jittered lattice, enough for the S_loc scan to run on."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(N_ATOMS ** (1.0 / 3.0)))
    lattice = np.array([[x, y, z] for x in range(side + 1) for y in range(side + 1)
                        for z in range(side + 1)], dtype=float)[:N_ATOMS] * 4.0
    cell = np.diag([4.0 * (side + 1)] * 3)
    pos = lattice[None].repeat(n_frames, 0) + rng.normal(0, 0.12, (n_frames, N_ATOMS, 3))
    return pos, cell


def _gaps(states, K):
    est = core.estimators(states, K)
    delta = est["Spool"] - est["Sa"]
    return delta / est["Spool"], delta * R_GAS


def _report(states, K, **kw):
    pos, cell = _geometry()
    return entropy_report(states, pos, cell, K, m=FORCED_M, **kw)


def _cache(tmp_path, states, K, name="run"):
    """An encode cache plus positions npz, in the layout `EncodeCache` reads."""
    pos, cell = _geometry(len(states))
    run = tmp_path / name
    run.mkdir()
    np.savez(run / "probs.npz",
             **{"probs__Li": np.eye(K, dtype=np.float32)[states],
                "traj_lengths": np.array([len(states)]),
                "element_symbols": np.array(["Li"]),
                "n_per_e_keys": np.array(["Li"]),
                "n_per_e_values": np.array([states.shape[1]])})
    np.savez(run / "traj.npz", positions=pos.astype(np.float32),
             cells=np.broadcast_to(cell, (len(pos), 3, 3)).astype(np.float32),
             atomic_numbers=np.full(states.shape[1], 3))
    # The decision window is the whole cache and so is the report window, so the
    # verdict is made on exactly the labels `_gaps` measured.
    return {"run_dir": str(run), "traj_file": str(run / "traj.npz"), "element": "Li",
            "sieve_frames": len(states), "start_frac": 0.0, "m": FORCED_M}


def _spec(tmp_path, alpha):
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump({"name": "T", "data_root": "d",
                                    "phases": {"alpha": {"files": ["a.dump"], **alpha}}}))
    return SystemSpec.from_yaml(path)


def test_defaults_are_the_paper_values():
    assert core.SIEVE_THRESH == 0.003
    assert core.SIEVE_FLOOR_J == 0.01
    states, K = _li_like()
    rep = _report(states, K)
    assert rep["sieve_thresh"] == 0.003
    assert rep["sieve_floor_J"] == 0.01
    assert rep["sieve_thresholds_default"] is True


def test_a_ratio_just_under_the_threshold_reports_S_atom_by_default():
    states, K = _li_like()
    ratio, gap_J = _gaps(states, K)
    assert 0.001 < ratio < 0.003
    assert gap_J > core.SIEVE_FLOOR_J, "only the relative gate holds this one"

    rep = _report(states, K)
    assert rep["sieve_ratio"] == pytest.approx(ratio)
    assert rep["regime"] == "exchangeable"
    assert rep["estimator"] == "S_atom"
    assert rep["S_config"] == rep["S_atom"]


def test_threshold_zero_keeps_S_loc_on_the_same_labels():
    """Both keys at zero is what the source passes for Li in Li3PS4, and it is what
    the paper's "S_loc at every temperature" needs in general: with only the relative
    gate at zero, the 0.01 J/(K mol) floor still decides any point whose gap is under
    it. Measured on the archived encode caches' decision windows (233333 frames), the
    three Li points the default sieve sends to S_atom have R * Delta above the floor --
    alpha 700 K 0.0327, alpha 800 K 0.0174, beta 800 K 0.0271 J/(K mol) -- so
    ``sieve_thresh: 0`` alone would already flip them; the faithful setting, the
    source's, is still both, and it is the only one that holds on every point."""
    states, K = _li_like()
    both = _report(states, K, sieve_thresh=0.0, sieve_floor_J=0.0)
    assert both["regime"] == "non-exchangeable"
    assert both["estimator"] == "S_loc"
    assert both["m"] == FORCED_M and both["m_source"] == "argument"
    assert both["S_config"] == both["S_loc"], "the assembly honours the keys too"
    assert both["sieve_thresh"] == 0.0 and both["sieve_floor_J"] == 0.0
    assert both["sieve_thresholds_default"] is False

    # the relative gate alone: enough here, because this gap is above the floor ...
    alone = _report(states, K, sieve_thresh=0.0)
    assert alone["estimator"] == "S_loc"
    assert alone["sieve_floor_J"] == core.SIEVE_FLOOR_J
    assert alone["sieve_thresholds_default"] is False

    # ... and not enough where the gap is under it: the floor still holds S_atom
    weak, K2 = _floor_bound()
    ratio, gap_J = _gaps(weak, K2)
    assert 0.001 < ratio < 0.003 and gap_J < core.SIEVE_FLOOR_J
    assert _report(weak, K2, sieve_thresh=0.0)["estimator"] == "S_atom"
    assert _report(weak, K2, sieve_thresh=0.0, sieve_floor_J=0.0)["estimator"] == "S_loc"


def test_spec_delivers_a_per_element_threshold_and_a_config_overrides_it(tmp_path):
    spec = _spec(tmp_path, {"first_shell_cn": {"Li": 6},
                            "sieve_thresh": {"Li": 0.0}, "sieve_floor_J": {"Li": 0.0}})
    assert spec.sieve_thresholds_for("alpha", "Li") == {"sieve_thresh": 0.0,
                                                        "sieve_floor_J": 0.0}
    assert spec.sieve_thresholds_for("alpha", "S") == {}
    d = spec_defaults(spec, "alpha", "Li")
    assert d["sieve_thresh"] == 0.0 and d["sieve_floor_J"] == 0.0 and d["m"] == 6
    assert "sieve_thresh" not in spec_defaults(spec, "alpha", "S")

    states, K = _li_like()
    cfg = _cache(tmp_path, states, K)
    from_spec = run_entropy(cfg, spec=spec, phase="alpha")
    assert from_spec["estimator"] == "S_loc"
    assert from_spec["sieve_thresholds_default"] is False

    # a config key wins over the spec, by key presence: an explicit null asks for
    # the package default
    back = run_entropy({**cfg, "sieve_thresh": 0.003, "sieve_floor_J": None},
                       spec=spec, phase="alpha")
    assert back["estimator"] == "S_atom"
    assert back["sieve_thresh"] == 0.003 and back["sieve_floor_J"] == 0.01
    assert back["sieve_thresholds_default"] is True

    # one key overridden, the other still the spec's
    mixed = run_entropy({**cfg, "sieve_thresh": 0.003}, spec=spec, phase="alpha")
    assert mixed["sieve_thresh"] == 0.003 and mixed["sieve_floor_J"] == 0.0

    # no spec and no key: the package defaults, the paper's verdict
    plain = run_entropy(cfg)
    assert plain["estimator"] == "S_atom" and plain["sieve_thresholds_default"] is True


@pytest.mark.parametrize("bad", [-0.001, float("nan"), "loose"])
def test_a_negative_threshold_is_refused(tmp_path, bad):
    states, K = _li_like()
    with pytest.raises(ValueError, match="sieve_thresh"):
        _report(states, K, sieve_thresh=bad)
    with pytest.raises(ValueError, match="sieve_floor_J"):
        _report(states, K, sieve_floor_J=bad)
    with pytest.raises(ValueError, match="sieve_thresh"):
        run_entropy({"run_dir": str(tmp_path / "never-read"), "sieve_thresh": bad})
    with pytest.raises(ValueError, match="sieve_floor_J"):
        _spec(tmp_path, {"sieve_floor_J": {"Li": bad}})


def test_diagnose_uses_the_same_thresholds_as_entropy(tmp_path):
    from entrovamp.diagnose import format_diagnosis, run_diagnose

    states, K = _li_like()
    cfg = _cache(tmp_path, states, K)
    spec = _spec(tmp_path, {"sieve_thresh": {"Li": 0.0}, "sieve_floor_J": {"Li": 0.0}})

    for kw in ({}, {"spec": spec, "phase": "alpha"}):
        ent = run_entropy(cfg, **kw)
        sv = run_diagnose(cfg, **kw)["sieve"]
        assert sv["regime"] == ent["regime"]
        assert sv["threshold"] == ent["sieve_thresh"]
        assert sv["floor_J_per_K_mol"] == ent["sieve_floor_J"]
        assert sv["thresholds_default"] is ent["sieve_thresholds_default"]

    # a gate at zero has no margin to divide by: reported as null, not a crash or
    # a bare Infinity in the JSON, and the printed form says why
    rep = run_diagnose({**cfg, "sieve_thresh": 0.0, "sieve_floor_J": 0.0})
    sv = rep["sieve"]
    assert sv["regime"] == "non-exchangeable"
    assert sv["ratio_over_threshold"] is None and sv["delta_over_floor"] is None
    text = format_diagnosis(rep)
    assert "gate at 0" in text and "not the package defaults" in text
    # with both gates at zero neither holds the verdict, and nothing says one does
    assert sv["binding_gate"] is None
    assert "neither gate is binding" in text and "one is binding here" not in text
    assert json.loads(json.dumps(rep))["sieve"]["binding_gate"] is None
    # with only the relative gate at zero the floor is the binding one
    sv = run_diagnose({**cfg, "sieve_thresh": 0.0})["sieve"]
    assert sv["ratio_over_threshold"] is None and sv["binding_gate"] == "absolute"

    with pytest.raises(ValueError, match="sieve_floor_J"):
        run_diagnose({**cfg, "sieve_floor_J": -1.0})
    # refused before the cache is read, as run_entropy does
    with pytest.raises(ValueError, match="sieve_thresh"):
        run_diagnose({"run_dir": str(tmp_path / "never-read"), "sieve_thresh": -1.0})


@pytest.mark.parametrize("key", ["sieve_thresh", "sieve_floor_J"])
@pytest.mark.parametrize("value", [0.0, [0.0], "0"])
def test_spec_rejects_a_non_mapping_sieve_thresh(tmp_path, key, value):
    with pytest.raises(ValueError, match=f"{key} must map an element symbol"):
        _spec(tmp_path, {key: value})


def _system_spec(tmp_path, system=None, phases=None):
    """A two-phase Li/S spec with the sieve keys at whichever level a test puts them."""
    data = {"name": "T", "data_root": "d", "type_map": {1: 3, 2: 16},
            "phases": {"alpha": {"files": ["a.dump"]}, "beta": {"files": ["b.dump"]}}}
    data.update(system or {})
    for pname, extra in (phases or {}).items():
        data["phases"][pname].update(extra)
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump(data))
    return SystemSpec.from_yaml(path)


def test_a_system_level_threshold_reaches_every_phase(tmp_path):
    """Like ``sieve_frames``, the sieve's thresholds may be stated once for the whole
    system; a key there used to land in ``extras`` and be read by nothing."""
    spec = _system_spec(tmp_path, system={"sieve_thresh": {"Li": 0.0},
                                          "sieve_floor_J": {"Li": 0.0}})
    for phase in ("alpha", "beta"):
        assert spec.sieve_thresholds_for(phase, "Li") == {"sieve_thresh": 0.0,
                                                          "sieve_floor_J": 0.0}
        assert spec.sieve_thresholds_for(phase, "S") == {}
        assert spec_defaults(spec, phase, "Li")["sieve_thresh"] == 0.0
    assert "sieve_thresh" not in spec.extras and "sieve_floor_J" not in spec.extras


def test_a_phase_threshold_overrides_the_systems_per_element_and_per_key(tmp_path):
    spec = _system_spec(
        tmp_path,
        system={"sieve_thresh": {"Li": 0.0, "S": 0.002}, "sieve_floor_J": {"Li": 0.0}},
        phases={"beta": {"sieve_thresh": {"Li": 0.001}}})
    # beta's own sieve_thresh wins for Li; its floor is still the system's
    assert spec.sieve_thresholds_for("beta", "Li") == {"sieve_thresh": 0.001,
                                                       "sieve_floor_J": 0.0}
    # an element the phase does not name keeps the system's value
    assert spec.sieve_thresholds_for("beta", "S") == {"sieve_thresh": 0.002}
    assert spec.sieve_thresholds_for("alpha", "Li") == {"sieve_thresh": 0.0,
                                                        "sieve_floor_J": 0.0}


@pytest.mark.parametrize("key", ["sieve_thresh", "sieve_floor_J"])
def test_a_system_level_threshold_is_validated_like_a_phase_one(tmp_path, key):
    with pytest.raises(ValueError, match=f"{key} must map an element symbol"):
        _system_spec(tmp_path, system={key: 0.0})
    with pytest.raises(ValueError, match=key):
        _system_spec(tmp_path, system={key: {"Li": -1.0}})


@pytest.mark.parametrize("key", ["sieve_thresh", "sieve_floor_J"])
@pytest.mark.parametrize("level", ["system", "phase"])
def test_an_element_the_type_map_does_not_hold_is_refused(tmp_path, key, level):
    """``{li: 0}`` would otherwise be kept and never matched by the cache's "Li",
    leaving the paper's thresholds in force with no sign the line was ignored."""
    where = ({"system": {key: {"li": 0.0}}} if level == "system"
             else {"phases": {"alpha": {key: {"li": 0.0}}}})
    with pytest.raises(ValueError, match=r"'li'.*\['Li', 'S'\]"):
        _system_spec(tmp_path, **where)
