"""``init_from``: a warm start may resize a per-element head, nothing else.

A K -> K + 1 warm start (one more state for one element) must reuse the encoder
and every other head, and start the resized head fresh. A shape change anywhere
else (a different encoder width, a different system) must still raise, rather than
quietly turning the warm start into a cold one.
"""
import logging

import pytest
import torch
import yaml

from test_train_runner import _spec, _write_dump

from entrovamp.models import PerSiteVAMPNetModule
from entrovamp.spec import SystemSpec
from entrovamp.train import build_datamodule, resolve_data_config, run_training
from entrovamp.train.runner import load_warm_start

HEAD = "model.head.heads."


def _module(k_al=2, k_cu=3, dim=16, seed=0):
    torch.manual_seed(seed)
    return PerSiteVAMPNetModule({
        "atomic_numbers": torch.tensor([13, 13, 29, 29]),
        "num_states_per_element": {"Al": k_al, "Cu": k_cu},
        "use_pbc": True, "lag": 1,
        "get": {"dim": dim, "num_heads": 2, "n_layers": 1, "num_rbf": 8, "max_radius": 5.0},
        "loss": {}, "training": {},
    })


def _clone(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_same_shape_warm_start_loads_every_tensor():
    sd = _clone(_module(seed=0))
    target = _module(seed=1)
    assert not torch.equal(target.state_dict()[HEAD + "Al.weight"], sd[HEAD + "Al.weight"])
    report = load_warm_start(target, sd)
    assert report["resized"] == []
    assert report["missing"] == [] and report["unexpected"] == []
    for k, v in target.state_dict().items():
        assert torch.equal(v, sd[k]), k


def test_k_to_k_plus_one_reuses_the_encoder_and_reinitialises_the_head():
    sd = _clone(_module(k_al=2, seed=0))
    target = _module(k_al=3, seed=1)
    fresh = _clone(target)
    report = load_warm_start(target, sd)

    assert sorted(report["resized"]) == [HEAD + "Al.bias", HEAD + "Al.weight"]
    assert report["missing"] == [HEAD + "Al.weight", HEAD + "Al.bias"]
    for k, v in target.state_dict().items():
        if k.startswith(HEAD + "Al."):
            assert torch.equal(v, fresh[k]), k          # the resized head keeps its fresh init
        else:
            assert torch.equal(v, sd[k]), k             # the encoder and the Cu head are reused
    # the two inits differ, so the equalities above are not vacuous
    for k in ("model.encoder.first_attn.qkv_proj.weight", HEAD + "Cu.weight"):
        assert not torch.equal(fresh[k], sd[k]), k


def test_a_shape_mismatch_outside_the_heads_raises():
    sd = _clone(_module(dim=16, seed=0))
    target = _module(dim=8, seed=1)
    before = _clone(target)
    with pytest.raises(RuntimeError, match="outside the heads"):
        load_warm_start(target, sd)
    for k, v in target.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_loaded_count_is_reported():
    sd = _clone(_module(k_al=2, seed=0))
    sd["model.extra.weight"] = torch.zeros(3)           # a key the target lacks
    report = load_warm_start(_module(k_al=3, seed=1), sd)
    assert report["unexpected"] == ["model.extra.weight"]
    assert len(report["resized"]) == 2
    assert report["loaded"] == len(sd) - len(report["resized"]) - len(report["unexpected"])


def test_an_explicit_contiguous_false_beats_the_spec(tmp_path):
    _write_dump(tmp_path / "toy.dump", n_frames=8, n_side=2)
    (tmp_path / "system.yaml").write_text(yaml.safe_dump({
        "name": "Toy", "data_root": str(tmp_path), "type_map": {1: 13},
        "contiguous": True,
        "phases": {"solid": {"files": ["toy.dump"]}},
    }))
    spec = SystemSpec.from_yaml(tmp_path / "system.yaml")
    cfg = {"data": {"lag": 1, "contiguous": False},
           "model": {"num_states_per_element": {"Al": 2}}, "training": {"num_workers": 0}}
    resolve_data_config(cfg, spec=spec, phase="solid")
    assert build_datamodule(cfg).contiguous is False


def test_run_training_warm_starts_k_plus_one_from_a_k_checkpoint(tmp_path, caplog):
    """The runner's init_from path goes through load_warm_start: a K = 2 checkpoint
    seeds a K = 3 run instead of raising on the resized head."""
    _write_dump(tmp_path / "toy.dump", n_frames=40, n_side=2)
    spec = _spec(tmp_path)

    def cfg(k):
        return {
            "data": {"lag": 1, "train_ratio": 0.6, "val_ratio": 0.2},
            "model": {"num_states_per_element": {"Al": k}, "use_pbc": True,
                      "get": {"dim": 16, "num_heads": 2, "n_layers": 1,
                              "num_rbf": 8, "max_radius": 5.0}},
            "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 1,
                         "accelerator": "cpu", "devices": 1, "task_name": "toy",
                         "enable_progress_bar": False},
        }

    k2 = run_training(cfg(2), checkpoint_dir=tmp_path / "k2", spec=spec, phase="solid")
    with caplog.at_level(logging.INFO, logger="entrovamp.train.runner"):
        k3 = run_training(cfg(3), checkpoint_dir=tmp_path / "k3", spec=spec, phase="solid",
                          init_from=k2)
    assert k3.is_file()
    assert "2 skipped for shape" in caplog.text
    # The checkpoint is named before the counts that describe it.
    assert caplog.text.index(f"warm start from {k2}") < caplog.text.index("2 skipped for shape")
    sd = torch.load(k3, map_location="cpu", weights_only=False)["state_dict"]
    assert sd[HEAD + "Al.weight"].shape[0] == 3
