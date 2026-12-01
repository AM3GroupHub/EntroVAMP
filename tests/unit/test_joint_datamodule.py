"""One TimeLaggedDataset per block; dict batches keyed by block id.

The npz layout is the one the enhanced-sampling campaign wrote (per-block keys, one
phase code PER BLOCK). Tests build a synthetic ragged npz -- two blocks of different
atom counts -- so they run on a bare clone.
"""
import numpy as np
import pytest
import torch

from entrovamp.data.datamodule import JointDataModule


def _write_npz(path, lengths=(40, 30), n_atoms=(6, 4), phase=(0, 1), names=None):
    rng = np.random.default_rng(0)
    d = {"lengths": np.array(lengths, dtype=np.int64),
         "phase": np.array(phase, dtype=np.int8), "stride": np.int64(1)}
    if names is not None:
        d["block_names"] = np.array(names, dtype="U16")
    for b, (F, N) in enumerate(zip(lengths, n_atoms)):
        d[f"positions_{b}"] = rng.random((F, N, 3), dtype=np.float32) * 10
        d[f"boxes_{b}"] = np.tile(np.eye(3, dtype=np.float32) * 10, (F, 1, 1))
        d[f"z_{b}"] = np.array([13] * N, dtype=np.int64)
    np.savez(path, **d)
    return path


def test_each_block_gets_its_own_dataset_and_z(tmp_path):
    dm = JointDataModule(_write_npz(tmp_path / "j.npz"), lag=2, batch_size=4,
                         num_workers=0, val_frac=0.2, test_frac=0.2)
    dm.setup()
    assert dm.n_blocks() == 2
    assert dm.phase_by_block == [0, 1]
    assert dm.get_z(0).numel() == 6 and dm.get_z(1).numel() == 4
    # head 60% / middle 20% / tail 20%, truncating, per block; pairs = frames - lag
    assert len(dm.datasets_train[0]) == 24 - 2
    assert len(dm.datasets_val[1]) == 6 - 2


def test_batches_are_dicts_of_pure_block_tuples(tmp_path):
    dm = JointDataModule(_write_npz(tmp_path / "j.npz"), lag=1, batch_size=4,
                         num_workers=0, val_frac=0.2, test_frac=0.2)
    dm.setup()
    batch, _, _ = next(iter(dm.train_dataloader()))     # CombinedLoader triple, by hand
    assert set(batch) == {0, 1}
    x, x_lag, traj_id, box, box_lag = batch[0]
    assert x.shape == (4, 6 * 3) and box.shape == (4, 3, 3)
    assert torch.all(traj_id == 0)                       # the DICT KEY is the label
    assert batch[1][0].shape == (4, 4 * 3)


def test_per_frame_phase_array_is_refused(tmp_path):
    p = _write_npz(tmp_path / "j.npz")
    d = dict(np.load(p))
    d["phase"] = np.zeros(70, dtype=np.int8)             # the old per-FRAME layout
    np.savez(p, **d)
    dm = JointDataModule(p, lag=1, batch_size=4, num_workers=0)
    with pytest.raises(ValueError, match="PER BLOCK"):
        dm.setup()


def test_a_split_shorter_than_the_lag_is_refused(tmp_path):
    dm = JointDataModule(_write_npz(tmp_path / "j.npz", lengths=(40, 12)), lag=5,
                         batch_size=4, num_workers=0, val_frac=0.2, test_frac=0.2)
    with pytest.raises(ValueError, match="lag"):
        dm.setup()


def test_one_block_is_the_single_trajectory_case(tmp_path):
    """N = 1 block: what JointDataModule yields is exactly one TimeLaggedDataset's
    batches, keyed 0 -- the reduction the whole design rests on."""
    dm = JointDataModule(_write_npz(tmp_path / "j.npz", lengths=(40,), n_atoms=(6,),
                                    phase=(0,)), lag=1, batch_size=4, num_workers=0,
                         val_frac=0.0, test_frac=0.0)
    dm.setup()
    batch, _, _ = next(iter(dm.train_dataloader()))
    assert list(batch) == [0]
    assert len(dm.datasets_train[0]) == 39


def test_validation_sees_every_pair_exactly_once(tmp_path):
    """Train recycles a short block ('max_size_cycle', every phase in every step);
    validation must NOT, because the dict-batch validation scores VAMP-2 once over the
    concatenated split, and a recycled block would enter that covariance twice. So the
    evaluation loaders run 'max_size': an exhausted block yields None, which the
    module skips."""
    dm = JointDataModule(_write_npz(tmp_path / "j.npz", lengths=(100, 40)), lag=1,
                         batch_size=4, num_workers=0, val_frac=0.2, test_frac=0.2)
    dm.setup()
    seen = {0: 0, 1: 0}
    for batch, _, _ in dm.val_dataloader():
        for b, sub in batch.items():
            if sub is not None:
                seen[b] += sub[0].shape[0]
    assert seen == {0: len(dm.datasets_val[0]), 1: len(dm.datasets_val[1])}
    assert seen[0] > seen[1]


def _write_concatenated(path, lengths=(40, 30), n_atoms=6, phase_codes=(0, 1)):
    """The older equal-N layout: one positions array, a per-FRAME phase."""
    rng = np.random.default_rng(0)
    F = sum(lengths)
    np.savez(path,
             positions=rng.random((F, n_atoms, 3), dtype=np.float32) * 10,
             boxes=np.tile(np.eye(3, dtype=np.float32) * 10, (F, 1, 1)),
             atomic_numbers=np.array([13] * n_atoms, dtype=np.int64),
             lengths=np.array(lengths, dtype=np.int64),
             phase=np.repeat(np.array(phase_codes, dtype=np.int8), lengths))
    return path


def test_the_concatenated_equal_n_layout_reads_as_the_same_blocks(tmp_path):
    """Written both ways, the same frames give the same datasets, element for element."""
    cat = _write_concatenated(tmp_path / "cat.npz")
    with np.load(cat) as d:
        pos, boxes, z = d["positions"], d["boxes"], d["atomic_numbers"]
    per = tmp_path / "per.npz"
    np.savez(per, lengths=np.array([40, 30]), phase=np.array([0, 1], dtype=np.int8),
             positions_0=pos[:40], boxes_0=boxes[:40], z_0=z,
             positions_1=pos[40:], boxes_1=boxes[40:], z_1=z)
    a = JointDataModule(cat, lag=2, batch_size=4, num_workers=0, val_frac=0.2, test_frac=0.1)
    b = JointDataModule(per, lag=2, batch_size=4, num_workers=0, val_frac=0.2, test_frac=0.1)
    a.setup(); b.setup()
    assert a.phase_by_block == b.phase_by_block == [0, 1]
    for split in ("train", "val", "test"):
        for blk in (0, 1):
            da, db = getattr(a, f"datasets_{split}")[blk], getattr(b, f"datasets_{split}")[blk]
            assert len(da) == len(db)
            assert all(torch.equal(u, v) for u, v in zip(da[len(da) - 1], db[len(db) - 1]))
            assert torch.equal(da.data, db.data)


def test_a_concatenated_block_mixing_phases_is_refused(tmp_path):
    p = _write_concatenated(tmp_path / "cat.npz")
    d = dict(np.load(p))
    d["phase"][35:45] = 1                                # crosses the block seam
    np.savez(p, **d)
    with pytest.raises(ValueError, match="mixes phase codes"):
        JointDataModule(p, lag=1, batch_size=4, num_workers=0).setup()


def test_training_recycles_the_short_block_in_every_step(tmp_path):
    """The deliberate oversampling: every training step holds EVERY block, for as many
    steps as the longest block needs ('max_size_cycle'). Under 'max_size' the short
    block would go None part-way through the epoch and its phase would drop out."""
    dm = JointDataModule(_write_npz(tmp_path / "j.npz", lengths=(100, 40)), lag=1,
                         batch_size=4, num_workers=0, val_frac=0.2, test_frac=0.2)
    dm.setup()
    steps = [batch for batch, _, _ in dm.train_dataloader()]
    assert len(steps) == len(dm.datasets_train[0]) // 4          # the long block's count
    assert len(steps) > len(dm.datasets_train[1]) // 4
    assert all(batch[b] is not None for batch in steps for b in (0, 1))


def test_block_names_are_kept_when_the_npz_has_them(tmp_path):
    with_names = JointDataModule(_write_npz(tmp_path / "a.npz", names=("liquid", "solid")),
                                 lag=1, batch_size=4, num_workers=0)
    without = JointDataModule(_write_npz(tmp_path / "b.npz"), lag=1, batch_size=4,
                              num_workers=0)
    with_names.setup(); without.setup()
    assert with_names.block_names == ["liquid", "solid"]
    assert without.block_names is None


def test_a_concatenated_file_with_a_per_block_phase_names_the_layout(tmp_path):
    p = _write_concatenated(tmp_path / "cat.npz")
    d = dict(np.load(p))
    d["phase"] = np.array([0, 1], dtype=np.int8)
    np.savez(p, **d)
    with pytest.raises(ValueError, match="concatenated equal-N layout.*PER FRAME"):
        JointDataModule(p, lag=1, batch_size=4, num_workers=0).setup()


def test_a_concatenated_file_repeating_a_block_code_is_refused(tmp_path):
    p = _write_concatenated(tmp_path / "cat.npz", phase_codes=(0, 0))
    with pytest.raises(ValueError, match=r"code\(s\) \[0\] repeated.*Do NOT merge"):
        JointDataModule(p, lag=1, batch_size=4, num_workers=0).setup()


def test_a_per_block_file_repeating_a_block_code_is_refused(tmp_path):
    """The two layouts agree: the per-block reader used to accept what the concatenated
    one refused."""
    p = _write_npz(tmp_path / "j.npz", lengths=(40, 30, 30), n_atoms=(6, 4, 4),
                   phase=(0, 1, 1))
    with pytest.raises(ValueError, match=r"code\(s\) \[1\] repeated.*Do NOT merge"):
        JointDataModule(p, lag=1, batch_size=4, num_workers=0).setup()
