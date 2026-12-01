"""The pooled joint objective (``loss.vamp2: pooled``), on synthetic data.

The mode scores ONE VAMP-2 over each mini-batch of TUPLE batches drawn by one shuffled
sampler from both blocks' train pairs, the frames of both phases in one covariance,
plus the phase CE over the atoms of both frames of every pair, labelled by
`phase_by_block[traj_id]`, floor 1e-8. The package's default joint objective scores
VAMP-2 per block on dict batches (the AgI model's); this mode is opt-in:
`loss.vamp2: pooled` with `data.mix_blocks: true`.

The tests pin, with synthetic data: the default is per block and unchanged; mixed
batches never cross a block or a split; the mode and the batches go together; unequal
supercells are refused; the pooled loss is one VAMP-2 plus the pair-labelled CE.
"""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from test_joint_datamodule import _write_npz

REPO = Path(__file__).resolve().parents[2]

#: `_joint_loss` of the tiny per-block model below, measured at 5324c87 (before the
#: pooled mode existed), torch 2.6.0, one thread: the default path is that code.
PER_BLOCK_PIN = -1.7813608646392822
#: two torch builds agree to this relative tolerance
REL = 1e-6


#: The synthetic batches the tests draw: random positions in a cubic (block 2: hexagonal)
#: cell of the given density, the lagged frame displaced by 0.1 A noise.
def block(rng, n, B, triclinic, density):
    L = (n / density) ** (1.0 / 3.0)
    if triclinic:        # hexagonal cell of the same volume
        a_len = (2.0 * L ** 3 / np.sqrt(3.0)) ** (1.0 / 3.0)
        cell = np.array([[a_len, 0, 0], [-a_len / 2, a_len * np.sqrt(3) / 2, 0],
                         [0, 0, a_len]])
    else:
        cell = np.eye(3) * L
    frac = rng.random((B, n, 3))
    x = frac @ cell
    x_lag = x + 0.1 * rng.standard_normal((B, n, 3))
    box = np.tile(cell, (B, 1, 1))
    to = lambda arr: torch.as_tensor(arr, dtype=torch.float32)
    return (to(x.reshape(B, n * 3)), to(x_lag.reshape(B, n * 3)),
            torch.zeros(B, dtype=torch.long), to(box), to(box.copy()))


def draw_batch(rng, z_by_block, B, density):
    """One dict batch, blocks drawn in ``z_by_block`` order; block 2 is triclinic.

    Returns ``(batches, sha256 hex of every tensor's bytes, blocks sorted)``.
    """
    batches = {b: block(rng, z.numel(), B, triclinic=(b == 2), density=density)
               for b, z in z_by_block.items()}
    sha = hashlib.sha256()
    for b in sorted(batches):
        for t in batches[b]:
            sha.update(t.numpy().tobytes())
    return batches, sha.hexdigest()


def mix(rng, batches):
    """One tuple batch from a dict batch: every block's pairs, ``traj_id`` = block,
    the rows permuted by ``rng`` so the blocks interleave (as a shuffled sampler over
    the union of the blocks' pairs would). The blocks must share one atom count.

    Returns ``(batch, sha256 hex of every tensor's bytes)``.
    """
    blocks = sorted(batches)
    cols = [torch.cat([batches[b][i] for b in blocks]) for i in range(5)]
    cols[2] = torch.cat([torch.full((batches[b][0].shape[0],), b, dtype=torch.long)
                         for b in blocks])
    perm = torch.as_tensor(rng.permutation(cols[0].shape[0]))
    batch = tuple(c[perm] for c in cols)
    sha = hashlib.sha256()
    for t in batch:
        sha.update(t.numpy().tobytes())
    return batch, sha.hexdigest()


def draw_pooled_batch(rng, z_by_block, B, density):
    """``draw_batch``'s blocks (B pairs each), then :func:`mix` from the same stream."""
    batches, _ = draw_batch(rng, z_by_block, B, density)
    return mix(rng, batches)


def _tiny_config(**loss):
    z = torch.tensor([13] * 8)
    return {"atomic_numbers": z, "num_states_per_element": {"Al": 4}, "use_pbc": True,
            "lag": 1,
            "get": {"dim": 8, "num_heads": 2, "n_layers": 1, "num_rbf": 4,
                    "max_radius": 4.0},
            "training": {"learning_rate": 1e-3, "weight_decay": 0.0},
            "loss": {"vamp2_eps": 1e-6, "lambda_ce": 1.0, "ce_element": "Al",
                     "phase_partition": [[0, 1, 2], [3]], "phase_by_block": [0, 1],
                     **loss}}


def _module(**loss):
    from entrovamp.models.lit_module import PerSiteVAMPNetModule

    torch.manual_seed(0)
    return PerSiteVAMPNetModule(_tiny_config(**loss))


# ------------------------------ bare clone ------------------------------------------


def test_committed_per_block_is_the_default_and_unchanged():
    """No `loss.vamp2` key is `per_block`; spelling it out changes no bit; the loss is
    the block mean of each block's own VAMP-2 and CE, and the value the code gave
    before this mode existed."""
    from entrovamp.models.lit_module import _vamp2_torch, phase_class_ce

    torch.set_num_threads(1)
    z = _tiny_config()["atomic_numbers"]
    batches, _ = draw_batch(np.random.default_rng(0), {0: z, 1: z}, 3, 0.05)
    default, explicit = _module(), _module(vamp2="per_block")
    assert default.vamp2_mode == explicit.vamp2_mode == "per_block"
    loss = default._joint_loss(batches, {0: z, 1: z})
    assert float(explicit._joint_loss(batches, {0: z, 1: z})).hex() == float(loss).hex()

    terms = []
    for b, sub in sorted(batches.items()):
        x, x_lag, _, box, box_lag = sub
        p0 = default.model.encode_z(x, box, z)["Al"].reshape(-1, 4)
        p1 = default.model.encode_z(x_lag, box_lag, z)["Al"].reshape(-1, 4)
        states = torch.tensor([[0, 1, 2], [3]][b])
        terms.append(-_vamp2_torch(p0, p1, 1e-6)
                     + phase_class_ce(torch.cat([p0, p1]), states, eps=1e-8))
    assert float(torch.stack(terms).mean()).hex() == float(loss).hex()
    assert float(loss) == pytest.approx(PER_BLOCK_PIN, rel=REL)


def _encoded_npz(path, lengths=(40, 30), n_atoms=(6, 6)):
    """A joint npz whose every coordinate is 1000 * block + frame: a pair says where
    its frames came from."""
    _write_npz(path, lengths=lengths, n_atoms=n_atoms)
    d = dict(np.load(path))
    for b, F in enumerate(lengths):
        frame = np.arange(F, dtype=np.float32)[:, None, None]
        d[f"positions_{b}"] = np.broadcast_to(1000.0 * b + frame,
                                              d[f"positions_{b}"].shape).copy()
    np.savez(path, **d)
    return path


def _decode(x):
    v = x[:, 0].round().long()
    return v // 1000, v % 1000


def test_committed_mixed_batches_never_cross_a_block_or_split(tmp_path):
    """With mix_blocks: tuple batches, traj_id = the block both frames come from, the
    lag frame `lag` after the t frame, both inside that block's split; one epoch of
    train is every train pair of both blocks once, in batches that mix the blocks,
    in the order the research loader (one TimeLaggedDataset on the concatenated train
    segments, `lengths` per block) draws under the same seed; val is in order."""
    from entrovamp.data import JointDataModule
    from entrovamp.data.dataset import TimeLaggedDataset

    lag = 2
    dm = JointDataModule(_encoded_npz(tmp_path / "j.npz"), lag=lag, batch_size=4,
                         num_workers=0, val_frac=0.2, test_frac=0.2, mix_blocks=True)
    dm.setup()
    ranges = {b: dm._split_ranges(b, F) for b, F in enumerate((40, 30))}

    def pairs(loader, split):
        """Every pair's (block, t frame), checked; and each batch's set of blocks."""
        seen, mixes = [], []
        for batch in loader:
            assert isinstance(batch, (list, tuple)) and len(batch) == 5
            x, x_lag, tid, box, box_lag = batch
            b0, f0 = _decode(x)
            b1, f1 = _decode(x_lag)
            assert torch.equal(tid, b0) and torch.equal(tid, b1)
            assert torch.equal(f1 - f0, torch.full_like(f0, lag))
            for b, f, g in zip(tid.tolist(), f0.tolist(), f1.tolist()):
                s, e = ranges[b][split]
                assert s <= f and g < e, (split, b, f, g)
                seen.append((b, f))
            mixes.append(set(tid.tolist()))
        return seen, mixes

    torch.manual_seed(7)
    seen, mixes = pairs(dm.train_dataloader(), "train")
    expected = [(b, f) for b in (0, 1)
                for f in range(ranges[b]["train"][0], ranges[b]["train"][1] - lag)]
    assert sorted(seen) == sorted(expected) and len(seen) == len(expected)
    assert any(blocks == {0, 1} for blocks in mixes)

    # the research loader's draw: same pairs, same order, same seed
    flat = {b: np.load(tmp_path / "j.npz")[f"positions_{b}"].reshape(F, -1)
            for b, F in enumerate((40, 30))}
    research = TimeLaggedDataset(
        np.concatenate([flat[b][slice(*ranges[b]["train"])] for b in (0, 1)]),
        [ranges[b]["train"][1] - ranges[b]["train"][0] for b in (0, 1)], lag=lag)
    torch.manual_seed(7)
    ref = torch.utils.data.DataLoader(research, batch_size=4, shuffle=True)
    ref_seen = []
    for x, _, tid, _, _ in ref:
        b, f = _decode(x)
        assert torch.equal(tid, b)
        ref_seen += list(zip(b.tolist(), f.tolist()))
    assert ref_seen == seen

    val, _ = pairs(dm.val_dataloader(), "val")
    assert val == [(b, f) for b in (0, 1)
                   for f in range(ranges[b]["val"][0], ranges[b]["val"][1] - lag)]


def test_committed_pooled_requires_mix_blocks(tmp_path):
    """The mode and the batches go together, in the runner and in the module."""
    from entrovamp.train import build_datamodule
    from entrovamp.train.runner import check_vamp2_mode

    npz = _write_npz(tmp_path / "j.npz", lengths=(30, 30), n_atoms=(6, 6))

    def cfg(**data):
        return {"data": {"npz_path": str(npz), "lag": 1, **data},
                "model": {"num_states_per_element": {"Al": 4}}, "loss": {}}

    pooled = cfg()
    pooled["loss"]["vamp2"] = "pooled"
    with pytest.raises(ValueError, match="requires data.mix_blocks: true"):
        build_datamodule(pooled)
    with pytest.raises(ValueError, match="requires loss.vamp2: pooled"):
        build_datamodule(cfg(mix_blocks=True))
    bad = cfg()
    bad["loss"]["vamp2"] = "pool"
    with pytest.raises(ValueError, match="'per_block' or 'pooled'"):
        check_vamp2_mode(bad)
    feat = cfg(mix_blocks=True)
    feat["loss"]["vamp2"] = "pooled"
    feat["model"]["encoder_type"] = "features"
    with pytest.raises(ValueError, match="features"):
        check_vamp2_mode(feat)
    assert check_vamp2_mode(cfg()) == "per_block"
    both = cfg(mix_blocks=True)
    both["loss"]["vamp2"] = "pooled"
    assert build_datamodule(both).mix_blocks

    with pytest.raises(ValueError, match="'per_block' or 'pooled'"):
        _module(vamp2="pool")
    z = _tiny_config()["atomic_numbers"]
    batches, _ = draw_batch(np.random.default_rng(0), {0: z, 1: z}, 2, 0.05)
    with pytest.raises(ValueError, match="not dict batches"):
        _module(vamp2="pooled")._joint_loss(batches, {0: z, 1: z})
    tuple_batch, _ = mix(np.random.default_rng(1), batches)
    with pytest.raises(ValueError, match="needs dict batches"):
        _module().training_step(tuple_batch, 0)        # per block: no silent pooling


def test_committed_unequal_atom_counts_are_refused(tmp_path):
    from entrovamp.data import JointDataModule

    dm = JointDataModule(_write_npz(tmp_path / "j.npz", n_atoms=(6, 4)), lag=1,
                         batch_size=4, num_workers=0, val_frac=0.2, test_frac=0.2,
                         mix_blocks=True)
    with pytest.raises(ValueError, match=r"equal atom counts.*\{0: 6, 1: 4\}"):
        dm.setup()
    # per block, the same file is the ragged case and loads
    JointDataModule(tmp_path / "j.npz", lag=1, batch_size=4, num_workers=0,
                    val_frac=0.2, test_frac=0.2).setup()
    p = _write_npz(tmp_path / "k.npz", n_atoms=(6, 6))
    d = dict(np.load(p))
    d["z_1"] = np.array([13] * 5 + [29], dtype=np.int64)
    np.savez(p, **d)
    with pytest.raises(ValueError, match=r"block\(s\) \[1\] differ"):
        JointDataModule(p, lag=1, batch_size=4, num_workers=0, mix_blocks=True).setup()


def test_committed_the_pooled_loss_is_one_vamp2_plus_the_pair_labelled_ce():
    """On a mixed batch: ONE VAMP-2 over all pairs, and the research `phase_ce` (liquid
    = mass on {0..K-2}, solid = state K-1) over both frames' atoms, each pair labelled
    by its traj_id via repeat_interleave -- transcribed here from the source. For a
    batch of one block the CE is `phase_class_ce` on that block's class."""
    from entrovamp.models.lit_module import _vamp2_torch, phase_class_ce

    torch.set_num_threads(1)
    z = _tiny_config()["atomic_numbers"]
    batch, _ = draw_pooled_batch(np.random.default_rng(3), {0: z, 1: z}, 3, 0.05)
    x, x_lag, tid, box, box_lag = batch
    assert tid.tolist() != sorted(tid.tolist())          # the blocks interleave
    module = _module(vamp2="pooled")
    loss = module._pooled_loss(batch)

    p0, p1 = module.model(x, box=box)["Al"], module.model(x_lag, box=box_lag)["Al"]
    vamp2 = _vamp2_torch(p0.reshape(-1, 4), p1.reshape(-1, 4), 1e-6)
    probs = torch.cat([p0.reshape(-1, 4), p1.reshape(-1, 4)])
    phase = torch.tensor([0, 1])[tid].repeat_interleave(8)
    phase = torch.cat([phase, phase])
    p_liq, p_sol = probs[:, :3].sum(-1).clamp_min(1e-8), probs[:, 3].clamp_min(1e-8)
    ce = -torch.where(phase == 0, p_liq.log(), p_sol.log()).mean()
    assert float(module._last_pooled["vamp2"]).hex() == float(vamp2).hex()
    assert float(module._last_pooled["ce"]).hex() == float(ce).hex()
    assert float(loss).hex() == float(-vamp2 + 1.0 * ce).hex()
    wrong = torch.tensor([0, 1])[tid].repeat(8)          # the trap the source names
    assert not torch.equal(torch.cat([wrong, wrong]), phase)

    solid = tuple(t[tid == 1] for t in batch)
    module._pooled_loss(solid)
    q0 = module.model(solid[0], box=solid[3])["Al"].reshape(-1, 4)
    q1 = module.model(solid[1], box=solid[4])["Al"].reshape(-1, 4)
    assert float(module._last_pooled["ce"]).hex() == float(
        phase_class_ce(torch.cat([q0, q1]), torch.tensor([3]), eps=1e-8)).hex()

    out_of_range = (x, x_lag, torch.full_like(tid, 2), box, box_lag)
    with pytest.raises(ValueError, match="phase_by_block"):
        module._pooled_loss(out_of_range)


def test_committed_pooled_validation_scores_the_whole_split_once():
    """Validation pools the split, as the source's on_validation_epoch_end: val/loss
    is the pooled loss over the concatenated batches, not a mean of batch scores."""
    z = _tiny_config()["atomic_numbers"]
    rng = np.random.default_rng(5)
    halves = [draw_pooled_batch(rng, {0: z, 1: z}, 2, 0.05)[0] for _ in range(2)]
    module = _module(vamp2="pooled")
    module.eval()
    logged = {}
    module.log = lambda name, value, *a, **k: logged.__setitem__(name, value)
    with torch.no_grad():
        module.on_validation_epoch_start()
        for i, half in enumerate(halves):
            module.validation_step(half, i)
        module.on_validation_epoch_end()
        whole = tuple(torch.cat([h[i] for h in halves]) for i in range(5))
        expected = module._pooled_loss(whole)
        means = np.mean([float(module._pooled_loss(h)) for h in halves])
    assert float(logged["val/loss"]) == pytest.approx(float(expected), rel=1e-6)
    assert float(logged["val/loss"]) != pytest.approx(means, rel=1e-4)
    assert {"val/vamp2", "val/ce", "val/vamp2_Al", "val/loss_Al"} <= set(logged)


def test_committed_a_pooled_run_trains_and_validates_on_mixed_batches(tmp_path,
                                                                     monkeypatch):
    """The runner end to end on a toy equal-N npz: every training step is a pooled
    step on a mixed tuple batch, never a dict batch; the checkpoint records the mode."""
    from test_train_runner import _joint_cfg, _joint_spec

    from entrovamp.models.lit_module import PerSiteVAMPNetModule
    from entrovamp.train import run_training

    calls = {"pooled": [], "dict": 0}
    pooled_loss = PerSiteVAMPNetModule._pooled_loss

    def spy(self, batch):
        calls["pooled"].append(set(batch[2].tolist()))
        return pooled_loss(self, batch)

    def no_dict(self, *a, **k):
        calls["dict"] += 1
        raise AssertionError("a pooled run took a dict batch")

    monkeypatch.setattr(PerSiteVAMPNetModule, "_pooled_loss", spy)
    monkeypatch.setattr(PerSiteVAMPNetModule, "_joint_loss", no_dict)
    npz = _write_npz(tmp_path / "j.npz", lengths=(60, 40), n_atoms=(8, 8),
                     names=("liquid", "solid"))
    cfg = _joint_cfg(npz)
    cfg["data"]["mix_blocks"] = True
    cfg["loss"]["vamp2"] = "pooled"
    best = run_training(cfg, checkpoint_dir=tmp_path / "ckpts", spec=_joint_spec(tmp_path))
    assert len(calls["pooled"]) == 4 and calls["dict"] == 0     # 2 epochs x 2 batches
    assert set().union(*calls["pooled"]) == {0, 1}
    hp = torch.load(best, map_location="cpu", weights_only=False)["hyper_parameters"]
    assert hp["loss"]["vamp2"] == "pooled"
    assert hp["loss"]["phase_by_block"] == [0, 1]
    assert np.isfinite(float(best.stem.split("loss")[-1]))


