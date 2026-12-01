"""The feature head: a joint state model on PRECOMPUTED per-atom features.

The paper's variant with a frozen foundation-model encoder trains only a head on the
encoder's stored per-atom features: per-channel standardisation by train-split mu/sd,
a small SiLU MLP, the same joint loss as the GNN (per-block VAMP-2 plus a phase CE).
The package never computes the features. These tests need no data: synthetic
features, a synthetic joint npz, the runner end to end on CPU.

The few-step equivalence against the research trainer is
tests/unit/test_feature_head_equivalence.py.
"""
import numpy as np
import pytest
import torch

from entrovamp.models import FeatureHead

Z_AG, Z_I = 47, 53


def test_committed_standardise_then_mlp_shapes_and_param_count():
    """hidden=[64], F=1024, K=14: 1024*64 + 64 + 64*14 + 14 = 66 510 trainable
    parameters, the count the research config header states for the latent head;
    mu/sd are buffers, not parameters. The state-dict keys are the research
    ``head.pt`` layout (``mu``, ``sd``, ``body.0.*``, ``linear.*``)."""
    torch.manual_seed(0)
    mu, sd = torch.randn(1024), torch.rand(1024) + 0.5
    head = FeatureHead(mu, sd, K=14, hidden=[64])
    assert sum(p.numel() for p in head.parameters()) == 66510
    assert set(head.state_dict()) == {"mu", "sd", "body.0.weight", "body.0.bias",
                                      "linear.weight", "linear.bias"}
    x = torch.randn(5, 7, 1024)
    out = head(x)
    assert out.shape == (5, 7, 14)
    z = (x - mu) / sd
    want = head.linear(torch.nn.functional.silu(head.body[0](z)))
    assert torch.equal(out, want)

    linear = FeatureHead(mu, sd, K=14)                  # hidden = (): one Linear
    assert set(linear.state_dict()) == {"mu", "sd", "linear.weight", "linear.bias"}
    assert sum(p.numel() for p in linear.parameters()) == 1024 * 14 + 14
    assert linear(x).shape == (5, 7, 14)


def test_committed_a_constant_channel_does_not_divide_by_zero():
    """A channel with zero spread (sd = 0) is divided by the floor, not by zero: the
    logits stay finite and the channel enters as (x - mu) / sd_floor."""
    mu = torch.zeros(4)
    sd = torch.tensor([1.0, 0.0, 2.0, 0.0])
    head = FeatureHead(mu, sd, K=3, sd_floor=1e-3)
    x = torch.tensor([[1.0, 1e-4, 4.0, 0.0]])
    out = head(x)
    assert torch.isfinite(out).all()
    z = torch.tensor([[1.0, 0.1, 2.0, 0.0]])
    assert torch.allclose(out, head.linear(z), rtol=0, atol=1e-6)
    # the buffer keeps the measured sd; the floor is applied in forward
    assert torch.equal(head.sd, sd)
    with pytest.raises(ValueError, match="sd_floor"):
        FeatureHead(mu, sd, K=3, sd_floor=0.0)
    with pytest.raises(ValueError, match="differ"):
        FeatureHead(torch.zeros(4), torch.ones(5), K=3)


def _write_features(tmp_path, lengths=(40, 30), n_ag=(6, 4), n_i=(3, 2), dim=8,
                    phase=(0, 1), names=("liquid", "solid")):
    """A joint npz (phase, lengths, block_names, z_b: Ag first, then I) and one
    ``block{b}_Ag.npy`` float16 (F_b, N_Ag_b, dim) per block, with a block offset in
    the features so the head has something to separate."""
    rng = np.random.default_rng(0)
    d = {"lengths": np.array(lengths, dtype=np.int64),
         "phase": np.array(phase, dtype=np.int8),
         "block_names": np.array(names, dtype="U16")}
    feats = tmp_path / "features"
    feats.mkdir()
    for b, (F, na, ni) in enumerate(zip(lengths, n_ag, n_i)):
        d[f"z_{b}"] = np.array([Z_AG] * na + [Z_I] * ni, dtype=np.int64)
        x = rng.standard_normal((F, na, dim)) + 2.0 * b
        np.save(feats / f"block{b}_Ag.npy", x.astype(np.float16))
    npz = tmp_path / "j.npz"
    np.savez(npz, **d)
    return npz, feats


def _features_cfg(npz, feats, dim=8):
    return {
        "data": {"npz_path": str(npz), "features_dir": str(feats), "lag": 2,
                 "val_frac": 0.2, "test_frac": 0.1},
        "model": {"encoder_type": "features", "num_states_per_element": {"Ag": 4},
                  "features": {"dim": dim, "hidden": [5], "sd_floor": 1e-6}},
        "loss": {"lambda_ce": 1.0, "phase_partition": [[0, 1], [2, 3]],
                 "ce_endpoints": "t", "ce_eps": 1e-30},
        "training": {"seed": 42, "batch_size": 4, "num_workers": 0, "max_epochs": 1,
                     "limit_train_batches": 2, "accelerator": "cpu", "devices": 1,
                     "task_name": "feat", "enable_progress_bar": False,
                     "learning_rate": 1e-2, "lr_warmup_epochs": 1, "anneal_epochs": 1},
    }


#: The three library warnings a tiny CPU training raises, filtered in the tests that
#: train (not globally): Lightning on a GPU node run with accelerator 'cpu'; Lightning
#: on num_workers=0 loaders; torch's SequentialLR stepping its next scheduler with
#: an epoch argument at the warm-up milestone (torch's own code, in both trainers).
LIBRARY_WARNINGS = [
    pytest.mark.filterwarnings("ignore:GPU available but not used"),
    pytest.mark.filterwarnings(
        "ignore:The '(train|val)_dataloader' does not have many workers"),
    pytest.mark.filterwarnings(
        "ignore:The epoch parameter in `scheduler.step\\(\\)` was not necessary"
        ":UserWarning"),
]


@LIBRARY_WARNINGS[0]
@LIBRARY_WARNINGS[1]
@LIBRARY_WARNINGS[2]
def test_committed_the_runner_trains_two_steps_on_synthetic_features(tmp_path):
    """``model.encoder_type: features`` is an opt-in branch of the ONE runner: the
    feature datamodule, the feature head inside the joint Lightning module, the
    train-split mu/sd in the head's buffers, two optimiser steps, a best checkpoint
    that loads back."""
    from entrovamp.data import FeatureJointDataModule
    from entrovamp.models.lit_module import FeatureHeadModule
    from entrovamp.train import build_datamodule, run_training

    npz, feats = _write_features(tmp_path)
    cfg = _features_cfg(npz, feats)
    dm = build_datamodule(cfg)
    assert isinstance(dm, FeatureJointDataModule)
    dm.setup()
    mu, sd = dm.feature_stats()

    best = run_training(cfg, checkpoint_dir=tmp_path / "ckpts")
    ck = torch.load(best, map_location="cpu", weights_only=False)
    assert ck["global_step"] == 2
    hp = ck["hyper_parameters"]
    assert hp["encoder_type"] == "features"
    assert hp["features"] == {"dim": 8, "hidden": [5], "sd_floor": 1e-6}
    assert hp["loss"]["phase_partition"] == [[0, 1], [2, 3]]
    assert hp["loss"]["phase_by_block"] == [0, 1]
    assert hp["loss"]["ce_endpoints"] == "t" and hp["loss"]["ce_eps"] == 1e-30
    sdict = ck["state_dict"]
    assert torch.equal(sdict["model.head.mu"], mu)
    assert torch.equal(sdict["model.head.sd"], sd)

    module = FeatureHeadModule.load_from_checkpoint(best, map_location="cpu")
    assert torch.equal(module.model.head.mu, mu)
    # the trained head moved away from its seeded initialisation
    torch.manual_seed(42)
    fresh = FeatureHead(torch.zeros(8), torch.ones(8), K=4, hidden=[5])
    assert not torch.equal(module.model.head.linear.weight, fresh.linear.weight)
    log = (best.parent.parent / "train.log").read_text()
    assert "split      train  block 0  28 frames  26 pairs" in log


@LIBRARY_WARNINGS[0]
@LIBRARY_WARNINGS[1]
@LIBRARY_WARNINGS[2]
# a resume is a new run folder by design (run_training never reuses one); Lightning
# says the old folder's top-k bookkeeping is not carried over
@pytest.mark.filterwarnings("ignore:The dirpath has changed from")
@pytest.mark.parametrize("how", ["init_from", "resume"])
def test_committed_a_checkpoint_start_skips_the_stats_pass(tmp_path, monkeypatch, how):
    """A warm start or a resume takes mu / sd from the checkpoint, so the pass over the
    train split is not made (``feature_stats`` is never called) and the new run's head
    carries the first run's buffers. A warm start from a checkpoint without them is
    refused."""
    from entrovamp.data import FeatureJointDataModule
    from entrovamp.train import run_training

    npz, feats = _write_features(tmp_path)
    first = run_training(_features_cfg(npz, feats), checkpoint_dir=tmp_path / "a")
    mu = torch.load(first, map_location="cpu", weights_only=False)["state_dict"][
        "model.head.mu"]
    assert not torch.equal(mu, torch.zeros_like(mu))

    def no_stats(self, *args, **kwargs):
        raise AssertionError("feature_stats called on a checkpoint start")

    monkeypatch.setattr(FeatureJointDataModule, "feature_stats", no_stats)
    cfg = _features_cfg(npz, feats)
    if how == "resume":
        cfg["training"]["max_epochs"] = 2
    second = run_training(cfg, checkpoint_dir=tmp_path / "b", **{how: first})
    ck = torch.load(second, map_location="cpu", weights_only=False)
    assert torch.equal(ck["state_dict"]["model.head.mu"], mu)

    if how == "init_from":
        bare = tmp_path / "no_stats.ckpt"
        raw = torch.load(first, map_location="cpu", weights_only=False)
        for k in ("model.head.mu", "model.head.sd"):
            del raw["state_dict"][k]
        torch.save(raw, bare)
        with pytest.raises(ValueError, match="mu = 0, sd = 1"):
            run_training(_features_cfg(npz, feats), checkpoint_dir=tmp_path / "c",
                         init_from=bare)


def test_committed_the_feature_datamodule_splits_as_the_joint_one(tmp_path):
    """Per block: head train / middle val / tail test with int() truncation (the
    JointDataModule arithmetic); pairs (t, t + lag) inside a split; dict batches
    {block: (f_t, f_lag)} of float32 features of the element's rows only."""
    from entrovamp.data import FeatureJointDataModule

    npz, feats = _write_features(tmp_path)
    dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.2,
                                test_frac=0.1, element_z=Z_AG, num_workers=0)
    dm.setup()
    assert dm.n_blocks() == 2 and dm.phase_by_block == [0, 1]
    assert dm.block_names == ["liquid", "solid"]
    # block 0: 40 frames -> val 8, test 4, train 28; block 1: 30 -> 6, 3, 21
    assert dm.split_ranges[0] == {"train": (0, 28), "val": (28, 36), "test": (36, 40)}
    assert dm.split_ranges[1] == {"train": (0, 21), "val": (21, 27), "test": (27, 30)}
    assert len(dm.datasets_train[0]) == 26 and len(dm.datasets_test[1]) == 1
    assert dm.get_z(0).tolist() == [Z_AG] * 6 and dm.get_z(1).numel() == 4
    f_t, f_lag = dm.datasets_val[0][3]
    raw = np.load(feats / "block0_Ag.npy")
    assert f_t.dtype == torch.float32
    assert torch.equal(f_t, torch.from_numpy(raw[28 + 3].astype(np.float32)))
    assert torch.equal(f_lag, torch.from_numpy(raw[28 + 3 + 2].astype(np.float32)))
    batch, _, _ = next(iter(dm.train_dataloader()))
    assert set(batch) == {0, 1}
    assert batch[0][0].shape == (4, 6, 8) and batch[1][1].shape == (4, 4, 8)

    dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.2,
                                test_frac=0.1, element_z=Z_AG, max_frames=30)
    dm.setup()
    assert dm.split_ranges[0] == {"train": (0, 21), "val": (21, 27), "test": (27, 30)}
    # a split no longer than the lag yields no pair and is refused, as JointDataModule
    dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.2,
                                test_frac=0.1, element_z=Z_AG, max_frames=20)
    with pytest.raises(ValueError, match="'test' holds 2 frames, <= lag=2"):
        dm.setup()


def _joint_ranges(tmp_path, lengths, lag, val_frac, test_frac):
    """``JointDataModule``'s own split, read off its datasets: positions_b[t] = t, so a
    split's first frame value is its start."""
    from entrovamp.data import JointDataModule
    d = {"lengths": np.array(lengths), "phase": np.arange(len(lengths))}
    for b, F in enumerate(lengths):
        d[f"positions_{b}"] = np.broadcast_to(
            np.arange(F, dtype=np.float32)[:, None, None], (F, 2, 3)).copy()
        d[f"boxes_{b}"] = np.tile(np.eye(3, dtype=np.float32) * 10, (F, 1, 1))
        d[f"z_{b}"] = np.array([Z_AG, Z_AG])
    path = tmp_path / "joint_ref.npz"
    np.savez(path, **d)
    dm = JointDataModule(path, lag=lag, batch_size=2, num_workers=0, val_frac=val_frac,
                         test_frac=test_frac)
    dm.setup()
    out = {}
    for b in range(len(lengths)):
        out[b] = {}
        for split in ("train", "val", "test"):
            ds = getattr(dm, f"datasets_{split}").get(b)
            if ds is not None:
                s = int(ds.data[0, 0])
                out[b][split] = ((s, s + len(ds.data)), len(ds))
    return out


@pytest.mark.parametrize("lengths, lag, val_frac, test_frac",
                         [((40, 30), 2, 0.2, 0.1), ((101, 57), 3, 0.15, 0.15),
                          ((64, 64), 30, 0.0, 0.0), ((50, 33), 1, 0.1, 0.0),
                          ((20, 30), 2, 0.2, 0.1)])
def test_committed_the_split_is_joint_datamodules_split(tmp_path, lengths, lag,
                                                        val_frac, test_frac):
    """The feature datamodule's per-block ranges and pair counts EQUAL the ones
    ``JointDataModule`` builds from the same lengths and fractions, and a split that
    one refuses (no longer than the lag) the other refuses with the same message."""
    from entrovamp.data import FeatureJointDataModule
    npz, feats = _write_features(tmp_path, lengths=lengths, n_ag=(3, 2), n_i=(1, 1))
    dm = FeatureJointDataModule(npz, feats, lag=lag, batch_size=2, val_frac=val_frac,
                                test_frac=test_frac, element_z=Z_AG)
    try:
        want = _joint_ranges(tmp_path, lengths, lag, val_frac, test_frac)
    except ValueError as exc:
        with pytest.raises(ValueError, match=str(exc).split(";")[0].replace("'", ".")):
            dm.setup()
        return
    dm.setup()
    for b in range(len(lengths)):
        got = {split: (dm.split_ranges[b][split],
                       len(getattr(dm, f"datasets_{split}")[b]))
               for split in ("train", "val", "test")
               if split in want[b] or b in getattr(dm, f"datasets_{split}")}
        assert got == want[b], b


def test_committed_a_feature_file_that_disagrees_with_the_npz_is_refused(tmp_path):
    """Rows must be the element's atoms of z_b, frames must be lengths[b]."""
    from entrovamp.data import FeatureJointDataModule

    npz, feats = _write_features(tmp_path)
    np.save(feats / "block1_Ag.npy", np.zeros((30, 5, 8), dtype=np.float16))
    dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.2,
                                test_frac=0.1, element_z=Z_AG)
    with pytest.raises(ValueError, match="5 rows.*4 atoms"):
        dm.setup()
    np.save(feats / "block1_Ag.npy", np.zeros((29, 4, 8), dtype=np.float16))
    dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.2,
                                test_frac=0.1, element_z=Z_AG)
    with pytest.raises(ValueError, match="29 frames.*30"):
        dm.setup()


def test_committed_the_element_is_a_required_argument(tmp_path):
    """No default element: a forgotten ``element_z`` is a TypeError, not Z = 0 (whose
    rows no feature file holds)."""
    from entrovamp.data import FeatureJointDataModule
    npz, feats = _write_features(tmp_path)
    with pytest.raises(TypeError, match="element_z"):
        FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.2,
                               test_frac=0.1)


def test_committed_a_tuple_batch_is_refused_by_the_feature_module():
    """The feature module trains on dict batches only: a tuple batch (the single-
    supercell path of the GNN module) is refused, not run through a feature head."""
    from entrovamp.models.lit_module import FeatureHeadModule
    module = FeatureHeadModule({
        "encoder_type": "features", "num_states_per_element": {"Ag": 4},
        "atomic_numbers": torch.full((3,), Z_AG), "features": {"dim": 8},
        "loss": {}, "training": {}})
    x = torch.randn(2, 3, 8)
    with pytest.raises(ValueError, match="dict batches"):
        module.training_step((x, x, torch.zeros(2, dtype=torch.long)), 0)


def test_committed_the_feature_element_comes_from_the_one_head():
    from entrovamp.train.runner import feature_element_z
    assert feature_element_z({"num_states_per_element": {"Ag": 14}}) == Z_AG
    assert feature_element_z({"num_states_per_element": {47: 14}}) == Z_AG
    with pytest.raises(ValueError, match="one element"):
        feature_element_z({"num_states_per_element": {"Ag": 4, "I": 2}})


def test_committed_a_features_config_with_two_elements_is_refused():
    from entrovamp.models.feature_head import FeatureStateModel
    with pytest.raises(ValueError, match="one element"):
        FeatureStateModel({"num_states_per_element": {"Ag": 4, "I": 2},
                           "features": {"dim": 8}})


_SYSTEM_YAML = """\
name: synthetic_two_phase
data_root: synthetic
type_map: {1: 47, 2: 53}
phases:
  liquid: {files: [liquid.dump]}
  solid: {files: [solid.dump]}
blocks:
  - {phase: liquid, npz_block: 0}
  - {phase: solid, npz_block: 1}
phase_partition:
  liquid: [0, 1]
  solid: [2, 3]
"""


@LIBRARY_WARNINGS[0]
@LIBRARY_WARNINGS[1]
@LIBRARY_WARNINGS[2]
def test_committed_a_head_trained_by_entrovamp_train_exports(tmp_path, monkeypatch):
    """A head `entrovamp train` trains for ``model.encoder_type: features`` is exported by
    `export-cv` with ``features:``: the Lightning checkpoint is read as the
    research head.pt is -- the same head as the trained module's, its partition from the
    loss and its split from the run folder's training_config.yaml."""
    import json

    from entrovamp import cli
    from entrovamp.models import load_feature_head, read_feature_head
    from entrovamp.models.lit_module import FeatureHeadModule
    from entrovamp.train import run_training

    npz, feats = _write_features(tmp_path)
    cfg = _features_cfg(npz, feats)
    cfg["training"]["limit_train_batches"] = 1
    runs = tmp_path / "runs"
    best = run_training(cfg, checkpoint_dir=runs / "synthetic")
    assert torch.load(best, map_location="cpu", weights_only=False)["global_step"] == 1
    run = best.parent.parent
    (runs / "synthetic" / "features").symlink_to(feats)

    rec = read_feature_head(best)
    assert rec["classes"] == [[0, 1], [2, 3]] and rec["K"] == 4 and rec["hidden"] == (5,)
    assert rec["data"]["val_frac"] == 0.2 and rec["data"]["test_frac"] == 0.1
    head = load_feature_head(best)
    module = FeatureHeadModule.load_from_checkpoint(best, map_location="cpu").eval()
    x = torch.randn(3, 6, 8)
    with torch.no_grad():
        assert torch.equal(head(x), module.model.head(x))

    monkeypatch.setenv("ENTROVAMP_RUNS", str(runs))
    (tmp_path / "system.yaml").write_text(_SYSTEM_YAML)
    out = tmp_path / "cv"
    cli._export_floored_kl({
        "kind": "floored_kl", "system": str(tmp_path / "system.yaml"), "symbol": "Ag",
        "references": ["liquid", "solid"], "eps": {"liquid": 1e-3, "solid": 1e-3},
        "features": {"subset": "synthetic/features", "head_run": f"synthetic/{run.name}",
                     "head": best.name},
        "out_dir": str(out), "manifest": str(out / "manifest.json")}, None)
    params = torch.load(out / "cv_params.pt", weights_only=True)
    assert sorted(params) == ["liquid", "solid"] and params["liquid"].shape == (4,)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["split"] == {"val_frac": 0.2, "test_frac": 0.1}
    assert manifest["features"]["head"] == best.name


def test_committed_a_file_that_is_no_feature_head_is_refused(tmp_path):
    from entrovamp.models import read_feature_head
    torch.save({"state_dict": {}, "hyper_parameters": {"encoder_type": "get"}},
               tmp_path / "gnn.ckpt")
    with pytest.raises(ValueError, match="neither a feature head's head.pt"):
        read_feature_head(tmp_path / "gnn.ckpt")
    # a head's bare state dict has `mu` but none of the record's other keys
    torch.save({"mu": torch.zeros(3), "sd": torch.ones(3)}, tmp_path / "bare.pt")
    with pytest.raises(ValueError, match="neither a feature head's head.pt"):
        read_feature_head(tmp_path / "bare.pt")
