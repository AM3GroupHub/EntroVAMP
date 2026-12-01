"""The feature head against the research latent-head trainer's layout and rules, on
synthetic input: ``load_feature_head`` reads the research ``head.pt`` layout,
``feature_stats`` is a float64 reduction over the train frames, and the feature
datamodule's split is the research ``split_ranges``.
"""
import numpy as np
import pytest
import torch

def _research_head_layout(path, K=4, hidden=(3,), dim=6, seed=0, constant_channel=True):
    """A ``head.pt`` in the research trainer's layout, written without its code:
    ``state_dict`` (mu, sd clamped at 1e-6, body.0.*, linear.*), mu, sd (unclamped),
    K, hidden, and the training config."""
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(dim, generator=g)
    sd = torch.rand(dim, generator=g) + 0.5
    if constant_channel:                 # the source floors it at 1e-6
        sd[1] = 0.0
    state = {"mu": mu.clone(), "sd": sd.clamp_min(1e-6)}
    prev = dim
    for i, w in enumerate(hidden):
        state[f"body.{2 * i}.weight"] = torch.randn(w, prev, generator=g)
        state[f"body.{2 * i}.bias"] = torch.randn(w, generator=g)
        prev = w
    state["linear.weight"] = torch.randn(K, prev, generator=g)
    state["linear.bias"] = torch.randn(K, generator=g)
    cfg = {"run_name": "toy", "data": {"lag": 2, "batch_size": 4, "val_frac": 0.1,
                                       "test_frac": 0.1},
           "model": {"K": K, "latent_dim": dim, "sd_floor": 1e-6, "hidden": list(hidden)},
           "loss": {"vamp2_eps": 1e-6},
           "train": {"state_partition": [2, 2], "lambda_ce": 1.0, "lr": 1e-3,
                     "weight_decay": 0.0, "max_epochs": 40, "lr_warmup_epochs": 3,
                     "anneal_epochs": 37, "eta_min": 1e-6, "gradient_clip_val": 1.0,
                     "precision": 32, "seed": 42}}
    torch.save({"state_dict": state, "mu": mu, "sd": sd, "K": K, "hidden": list(hidden),
                "n_params": 0, "partition": [2, 2], "lag": 2, "latent_dim": dim,
                "config": cfg, "phase_by_block": [0, 1], "seed": 42}, path)
    return state


def test_committed_load_feature_head_reads_the_research_layout(tmp_path):
    """The research layout loads strict, and the logits are the formula
    Linear(SiLU(Linear((x - mu) / sd))) with the stored (floored) sd."""
    from entrovamp.models import load_feature_head
    state = _research_head_layout(tmp_path / "head.pt")
    head = load_feature_head(tmp_path / "head.pt")
    assert not head.training and head.hidden == (3,) and head.K == 4
    x = torch.randn(2, 5, 6)
    z = (x - state["mu"]) / state["sd"]
    h = torch.nn.functional.silu(z @ state["body.0.weight"].T + state["body.0.bias"])
    want = h @ state["linear.weight"].T + state["linear.bias"]
    with torch.no_grad():
        assert torch.allclose(head(x), want, rtol=1e-6, atol=1e-6)
    bad = dict(torch.load(tmp_path / "head.pt", weights_only=True))
    bad["state_dict"] = dict(bad["state_dict"], extra=torch.zeros(1))
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match="extra"):
        load_feature_head(tmp_path / "bad.pt")


def _synthetic_store(tmp_path, n_frames=40, n_ag=(5, 5), dim=6):
    rng = np.random.default_rng(1)
    feats = tmp_path / "latents"
    feats.mkdir()
    d = {"lengths": np.array([n_frames] * len(n_ag)), "phase": np.arange(len(n_ag)),
         "block_names": np.array(["a", "b"][:len(n_ag)])}
    for b, n in enumerate(n_ag):
        d[f"z_{b}"] = np.array([47] * n + [53] * 2)
        x = rng.standard_normal((n_frames, n, dim)) * (1 + b) + b
        np.save(feats / f"block{b}_Ag.npy", x.astype(np.float16))
    np.savez(tmp_path / "j.npz", **d)
    return feats, tmp_path / "j.npz"


def test_committed_feature_stats_equal_a_float64_numpy_reduction(tmp_path):
    """``feature_stats`` (float64 streaming merge, any chunk) equals one float64 numpy
    mean / population sd over every element row of the TRAIN frames of all blocks,
    rounded to float32."""
    from entrovamp.data import FeatureJointDataModule
    feats, npz = _synthetic_store(tmp_path, n_ag=(5, 3))
    dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.1,
                                test_frac=0.1, element_z=47, num_workers=0)
    dm.setup()
    rows = np.concatenate([np.load(feats / f"block{b}_Ag.npy")[:32].astype(np.float64)
                           .reshape(-1, 6) for b in range(2)])
    for chunk in (128, 7, 1):
        mu, sd = dm.feature_stats(chunk=chunk)
        assert mu.dtype == torch.float32
        np.testing.assert_allclose(mu.numpy(), rows.mean(0).astype(np.float32),
                                   rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(sd.numpy(), rows.std(0).astype(np.float32),
                                   rtol=1e-6, atol=1e-7)
    mu_val, _ = dm.feature_stats(split="val")
    assert not torch.equal(mu_val, mu)


def _research_split_ranges(n_frames, val_frac, test_frac):
    """The research ``train_head.split_ranges``, transcribed (c891ab6)."""
    n_val = int(n_frames * val_frac)
    n_test = int(n_frames * test_frac)
    n_train = n_frames - n_val - n_test
    return {"train": (0, n_train), "val": (n_train, n_train + n_val),
            "test": (n_train + n_val, n_frames)}


def test_committed_the_split_is_the_research_split_on_synthetic_lengths(tmp_path):
    """The bare-clone twin of the archived-split check: on synthetic stores of several
    lengths the feature datamodule's ranges equal the research rule, transcribed."""
    from entrovamp.data import FeatureJointDataModule
    for n in (40, 57, 101):
        root = tmp_path / str(n)
        root.mkdir()
        feats, npz = _synthetic_store(root, n_frames=n)
        dm = FeatureJointDataModule(npz, feats, lag=2, batch_size=4, val_frac=0.1,
                                    test_frac=0.1, element_z=47)
        dm.setup()
        for b in range(2):
            assert dm.split_ranges[b] == _research_split_ranges(n, 0.1, 0.1), (n, b)
