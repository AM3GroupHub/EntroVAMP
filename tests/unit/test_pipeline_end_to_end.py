"""train -> encode -> entropy, on a synthetic trajectory.

This is the chain a reader follows in the quickstart, so it is worth one test
that runs all of it: a checkpoint is produced, encoded into the cache layout the
estimators read, and turned into an S_config report.
"""
import numpy as np
import pytest
import yaml

from entrovamp.constants import R_GAS
from entrovamp.spec import SystemSpec


def _write_dump(path, n_frames=60, n_side=2, box=8.0, scale=0.15, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([(x, y, z) for x in range(n_side) for y in range(n_side)
                     for z in range(n_side)], dtype=float) * (box / n_side)
    lines = []
    for i in range(n_frames):
        pos = (base + rng.normal(scale=scale, size=base.shape)) % box
        lines += ["ITEM: TIMESTEP", str(10 * i),
                  "ITEM: NUMBER OF ATOMS", str(len(base)),
                  "ITEM: BOX BOUNDS pp pp pp", f"0 {box}", f"0 {box}", f"0 {box}",
                  "ITEM: ATOMS id type xu yu zu"]
        for a, p in enumerate(pos):
            lines.append(f"{a + 1} 1 {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def trained(tmp_path):
    from entrovamp.train import run_training

    _write_dump(tmp_path / "toy.dump")
    (tmp_path / "system.yaml").write_text(yaml.safe_dump({
        "name": "Toy", "data_root": str(tmp_path), "timestep_fs": 10,
        "type_map": {1: 13},
        "phases": {"solid": {"files": ["toy.dump"], "temperature_K": 300}},
    }))
    spec = SystemSpec.from_yaml(tmp_path / "system.yaml")
    cfg = {
        "data": {"lag": 1, "train_ratio": 0.6, "val_ratio": 0.2},
        "model": {"num_states_per_element": {"Al": 2}, "use_pbc": True,
                  "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                          "num_rbf": 8, "max_radius": 5.0}},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 1,
                     "accelerator": "cpu", "devices": 1, "task_name": "toy",
                     "enable_progress_bar": False},
    }
    best = run_training(cfg, checkpoint_dir=tmp_path / "ckpts", spec=spec, phase="solid")
    return tmp_path, spec, best


def test_encode_writes_the_cache_layout_the_estimators_read(trained):
    from entrovamp.data import EncodeCache
    from entrovamp.encode import run_encode

    tmp_path, spec, best = trained
    out = run_encode({
        "checkpoint": str(best),
        "data": {"data_root": str(tmp_path), "xyz_files": ["toy.dump"],
                 "type_map": {1: 13}},
        "out_dir": str(tmp_path / "cache"),
    })
    assert out.is_file() and out.name.startswith("encode_")

    with np.load(out, allow_pickle=True) as z:
        assert "probs__Al" in z
        assert z["probs__Al"].shape[1:] == (8, 2)          # (T, N_e, K)
        assert list(z["element_symbols"]) == ["Al"]

    cache = EncodeCache(tmp_path / "cache", traj_file=None)
    assert cache.element == "Al" and cache.K == 2
    assert cache.states.shape == (cache.n_frames, 8)
    assert cache.states.min() >= 0 and cache.states.max() < 2


def test_cache_key_changes_with_the_checkpoint(trained, tmp_path):
    """And carries nothing from the model block -- see cache_key's docstring."""
    from entrovamp.encode import cache_key

    _tmp, _spec, best = trained
    a = cache_key(best, [], None)
    b = cache_key(str(best) + "-other", [], None)
    assert a != b and len(a) == 12


def test_entropy_report_runs_the_whole_ladder(trained, caplog):
    """No sieve_frac/sieve_frames here, so this also pins the fallback branch.

    There is deliberately no default decision window -- one system's training split
    applied to another flips the estimator for a phase near SIEVE_THRESH -- so a
    config that names neither falls back to deciding on the REPORT window. That is
    not the published protocol, so the report must SAY so and the run must warn.
    """
    import logging

    from entrovamp.encode import run_encode
    from entrovamp.entropy.pipeline import run_entropy

    tmp_path, _spec, best = trained
    run_encode({
        "checkpoint": str(best),
        "data": {"data_root": str(tmp_path), "xyz_files": ["toy.dump"],
                 "type_map": {1: 13}},
        "out_dir": str(tmp_path / "cache2"),
    })
    with caplog.at_level(logging.WARNING, logger="entrovamp.entropy.pipeline"):
        report = run_entropy({
            "run_dir": str(tmp_path / "cache2"),
            "traj_file": str(tmp_path / ".cache_toy.npz"),
            "m": 4,
            "out": str(tmp_path / "entropy.json"),
        })

    assert report["units"] == "J/(K mol)"
    assert report["element"] == "Al" and report["K"] == 2
    assert report["regime"] in {"exchangeable", "non-exchangeable"}
    # Jensen, and the ladder's own bound
    assert report["S_pool"] >= report["S_atom"] - 1e-9
    # the given m is recorded on either branch; S_loc is evaluated at it only where
    # the sieve calls the field non-exchangeable
    assert report["m"] == 4 and report["m_source"] == "config"
    if report["regime"] == "exchangeable":
        assert report["S_loc"] is None and report["m_scan"] is None
        assert report["S_config"] == report["S_atom"]
    else:
        assert report["S_loc"] <= report["S_atom"] + 1e-9
        assert 4 in [row["m"] for row in report["m_scan"]]
    # neither sieve_frac nor sieve_frames was given: the verdict was made on the
    # report window, the report names that window, and the fallback was warned about
    assert report["sieve_window"] == "report"
    assert any("not the published protocol" in r.getMessage()
               for r in caplog.records if r.levelno >= logging.WARNING), caplog.text
    # and the frame count is the window it actually decided on, not a 0 that reads
    # as "no sieve ran"
    assert report["sieve_frames"] == report["T"] > 0
    assert 0.0 <= report["S_atom"] <= np.log(2) * R_GAS + 1e-9
    assert report["estimator"] in {"S_atom", "S_loc"}
    assert (tmp_path / "entropy.json").is_file()


def test_entropy_requires_a_run_dir():
    from entrovamp.entropy.pipeline import run_entropy
    with pytest.raises(KeyError, match="run_dir"):
        run_entropy({})
