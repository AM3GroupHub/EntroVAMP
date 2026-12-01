"""Regression pins of training, on a bare clone, against committed values of the research code.

* ``entrovamp train`` on the committed slice with the published hcp config: the split, every
  pair, the batch of every step, the learning rate and the loss of five steps;
* three AdamW steps of a two-element model with an inner cutoff (``get.cutoff_inner``): the
  loss of every step;
* ``load_warm_start`` against the research code's warm-start filter, transcribed.

The probes are tests/_training_probe.py. The committed values were measured on the research
code with one CPU thread; the tolerances are 1e-6 relative for losses.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "tests" / "_training_probe.py"
NEW_PY = Path(os.environ.get("ENTROVAMP_PY", sys.executable))

INNER_CUTOFF_CONFIG = {
    # two elements, so the backward sums per-element gradients (one head each) into the encoder
    "atomic_numbers": [47, 53] * 32,
    "num_states_per_element": {"Ag": 3, "I": 2},
    "use_pbc": True,
    "get": {"dim": 32, "num_heads": 4, "n_layers": 2, "num_rbf": 16,
            "max_radius": 5.0, "smooth_cutoff": True, "cutoff_inner": 4.0},
    "loss": {"vamp2_eps": 1e-6},
    "training": {"learning_rate": 1e-3, "weight_decay": 0.0},
}


def _write_yaml(path, config):
    import yaml
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _probe():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_training_probe", PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The research code's losses on INNER_CUTOFF_CONFIG (3 steps, batch 4, box 12 A, one thread).
# The same model without cutoff_inner gives -1.0159583, -1.0118340, -1.0156766: 5e-3 to 1.5e-2
# away, so the cutoff is what is pinned.
SOURCE_INNER_CUTOFF_LOSSES = [-1.0103505849838257, -1.0261669158935547, -1.0064979791641235]


def test_three_steps_with_an_inner_cutoff_reproduce_the_committed_source_losses(tmp_path):
    """Three steps from the seed-0 draw (the research code drew the same initial weights)."""
    import argparse

    import torch

    from entrovamp.models.lit_module import PerSiteVAMPNetModule

    a = argparse.Namespace(
        config=str(_write_yaml(tmp_path / "config.yaml", INNER_CUTOFF_CONFIG)),
        init_state=str(tmp_path / "init_state.pt"), init_from=None, dump=None,
        steps=3, batch=4, box=12.0)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        out = _probe().steps_from_config(PerSiteVAMPNetModule, a, None)
    finally:
        torch.set_num_threads(threads)
    for i, (got, want) in enumerate(zip(out["losses"], SOURCE_INNER_CUTOFF_LOSSES, strict=True)):
        assert abs(got - want) / abs(want) < 1e-6, (i, got, want)


def _two_head_module(k_ag, seed):
    import torch

    from entrovamp.models.lit_module import PerSiteVAMPNetModule
    torch.manual_seed(seed)
    cfg = {**INNER_CUTOFF_CONFIG, "num_states_per_element": {"Ag": k_ag, "I": 2},
           "get": {**INNER_CUTOFF_CONFIG["get"], "dim": 8, "n_layers": 1}}
    return PerSiteVAMPNetModule(cfg)


@pytest.mark.parametrize("k_from, k_to", [(3, 4), (3, 3)])
def test_load_warm_start_does_what_the_source_lines_do(k_from, k_to):
    """``SOURCE_WARM_START`` on one copy of a fresh model, load_warm_start on another, from the
    same checkpoint state: the same report and the same weights, for a resized head and for a
    same-K start."""
    import torch
    sd = {k: v.clone() for k, v in _two_head_module(k_from, seed=0).state_dict().items()}
    ours, theirs = _two_head_module(k_to, seed=1), _two_head_module(k_to, seed=1)

    from entrovamp.train.runner import load_warm_start
    report = load_warm_start(ours, dict(sd))
    source = _probe().source_warm_start(theirs, dict(sd))
    assert report == source
    assert len(report["resized"]) == (2 if k_to != k_from else 0)
    for k, v in ours.state_dict().items():
        assert torch.equal(v, theirs.state_dict()[k]), k


# --- the real training entry point, on the committed slice --------------------------------
# The config is the paper's: experiments/entropy_agi/configs/train_hcp.yaml. On the committed
# 182-frame slice its lag (30) and batch (512) would leave one batch per epoch, so the slice run
# takes lag 5 and batch 32 (104 train pairs: 4 batches, the last of 8, so step 5 is the first of
# epoch 1, after a validation pass and a reshuffle). num_workers 0, CPU, one thread.

TINY_DUMP = REPO / "data" / "tiny" / "hcp-AgI-400K-slice.dump"
TRAIN_HCP = REPO / "experiments" / "entropy_agi" / "configs" / "train_hcp.yaml"
RUN_STEPS = 5
CPU = {"training.num_workers": 0, "training.accelerator": "cpu", "training.devices": 1}
TINY_OVERRIDES = {"data.lag": 5, "training.batch_size": 32, **CPU}

SLICE_SPLIT = {"train": {"n_frames": 109, "runs": [[0, 109]]},
               "val": {"n_frames": 18, "runs": [[109, 127]]},
               "test": {"n_frames": 55, "runs": [[127, 182]]}}
#: the t frame of every sample of the research code's first five steps, in batch order
#: (t + lag = t + 5)
SOURCE_SLICE_BATCHES = [
    [86, 79, 23, 100, 18, 60, 2, 32, 82, 87, 12, 38, 103, 74, 14, 53, 48, 21, 64, 83, 37, 13, 80, 34, 1, 54,
     98, 58, 89, 61, 5, 51],
    [50, 59, 69, 102, 78, 94, 41, 84, 24, 22, 70, 67, 25, 45, 46, 47, 4, 88, 3, 42, 10, 77, 19, 28, 95, 8,
     96, 81, 36, 93, 15, 29],
    [101, 27, 20, 30, 99, 33, 97, 91, 73, 85, 0, 16, 40, 26, 49, 57, 72, 66, 62, 71, 75, 31, 52, 9, 11, 6,
     76, 55, 65, 63, 35, 39],
    [44, 7, 56, 17, 68, 90, 43, 92],
    [28, 62, 50, 75, 76, 5, 79, 54, 87, 49, 6, 52, 7, 38, 85, 82, 12, 30, 74, 22, 61, 59, 32, 14, 16, 103,
     39, 86, 73, 24, 44, 67],
]
SOURCE_SLICE_LOSSES = [-1.4890806674957275, -1.4881963729858398, -1.4910717010498047, -1.4980636835098267,
                       -1.4952725172042847]
#: linear warm-up over 5 of 50 epochs at 4 batches an epoch: 20 steps from 1e-6 of 1e-4
SLICE_LR = [1e-10, 5.000095e-06, 1.000009e-05, 1.5000085000000001e-05, 2.000008e-05]


def _run_entry_point(tmp, dump, overrides):
    """The run config (own data dir, own checkpoint dir), then the probe under the interpreter."""
    import yaml
    cfg = _probe().make_run_config(yaml.safe_load(TRAIN_HCP.read_text()), dump,
                                   tmp / "new" / "data", tmp / "new" / "ckpt", overrides)
    path = _write_yaml(tmp / "new" / "run.yaml", cfg)
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out, dump_pt = tmp / "new.json", tmp / "new.pt"
    proc = subprocess.run(
        [str(NEW_PY), str(PROBE), "--config", str(path), "--steps", str(RUN_STEPS),
         "--out", str(out), "--dump", str(dump_pt), "--threads", "1"],
        cwd=tmp, env=env, capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, f"the probe failed:\n{proc.stderr[-4000:]}"
    return json.loads(out.read_text()), dump_pt


def test_entrovamp_train_reproduces_the_sources_split_pairs_batches_and_losses(tmp_path):
    """`entrovamp train` on the committed slice with the published hcp config (lag 5, batch 32):
    the split, every pair, the batch of every step, the learning rate and the loss of every step
    are the research code's. No state is loaded, so the initial weights are the seed-42 draw, and
    this also pins that five steps from the seed are reproducible."""
    new, _ = _run_entry_point(tmp_path, TINY_DUMP, TINY_OVERRIDES)
    assert new["split"] == SLICE_SPLIT
    for name, split in SLICE_SPLIT.items():
        (start, stop), = split["runs"]
        assert new["pairs"][name]["pairs"] == [[t, t + 5] for t in range(start, stop - 5)], name
    assert [b[0] for b in new["batches"]] == SOURCE_SLICE_BATCHES
    assert all(b[1] == [t + 5 for t in b[0]] for b in new["batches"])
    assert [s["lr"][0] for s in new["steps"]] == SLICE_LR
    for i, (s, want) in enumerate(zip(new["steps"], SOURCE_SLICE_LOSSES, strict=True)):
        assert abs(s["loss"] - want) / abs(want) < 1e-6, (i, s["loss"], want)
    assert "train.log" in {Path(f).name for f in new["checkpoint_dir_files"]}
