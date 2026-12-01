"""The CE term's partition: validated once, applied to both endpoints, off by default."""
import pytest
import torch

from entrovamp.models.lit_module import PerSiteVAMPNetModule, phase_class_ce


def _cfg(k=4, lambda_ce=0.0, partition=None, by_block=None):
    cfg = {"atomic_numbers": torch.tensor([13] * 8), "num_states_per_element": {"Al": k},
           "use_pbc": True, "lag": 1,
           "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 4, "max_radius": 4.0},
           "loss": {"vamp2_eps": 1e-6, "lambda_ce": lambda_ce}, "training": {}}
    if partition is not None:
        cfg["loss"]["phase_partition"] = partition
    if by_block is not None:
        cfg["loss"]["phase_by_block"] = by_block
    return cfg


def test_lambda_ce_defaults_to_zero_and_needs_no_partition():
    m = PerSiteVAMPNetModule(_cfg())
    assert m.lambda_ce == 0.0 and m.phase_partition is None


def test_partition_must_be_a_disjoint_cover():
    with pytest.raises(ValueError, match="cover"):
        PerSiteVAMPNetModule(_cfg(lambda_ce=1.0, partition=[[0, 1], [3]], by_block=[0, 1]))
    with pytest.raises(ValueError, match="disjoint"):
        PerSiteVAMPNetModule(_cfg(lambda_ce=1.0, partition=[[0, 1, 2], [2, 3]], by_block=[0, 1]))


def test_a_nonzero_lambda_ce_requires_a_partition():
    with pytest.raises(ValueError, match="phase_partition"):
        PerSiteVAMPNetModule(_cfg(lambda_ce=1.0))


def test_phase_by_block_must_index_the_partition():
    with pytest.raises(ValueError, match="phase_by_block"):
        PerSiteVAMPNetModule(_cfg(lambda_ce=1.0, partition=[[0, 1, 2], [3]], by_block=[0, 2]))


def test_ce_is_zero_when_all_mass_sits_on_the_right_class():
    probs = torch.zeros(5, 4); probs[:, 3] = 1.0
    ce = phase_class_ce(probs, torch.tensor([3]))
    assert ce.item() == pytest.approx(0.0, abs=1e-6)


def test_ce_is_ln_k_for_a_uniform_row_against_one_state():
    probs = torch.full((5, 4), 0.25)
    ce = phase_class_ce(probs, torch.tensor([3]))
    assert ce.item() == pytest.approx(torch.log(torch.tensor(4.0)).item(), rel=1e-6)


def test_ce_reproduces_the_last_state_is_solid_convention():
    """The source's phase_ce (K-1 liquid + 1 solid) is the partition [[0..K-2],[K-1]]."""
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(7, 4), -1)
    liquid = -probs[:, :3].sum(-1).clamp_min(1e-8).log().mean()
    solid = -probs[:, 3].clamp_min(1e-8).log().mean()
    assert phase_class_ce(probs, torch.tensor([0, 1, 2])).item() == pytest.approx(liquid.item(), rel=1e-7)
    assert phase_class_ce(probs, torch.tensor([3])).item() == pytest.approx(solid.item(), rel=1e-7)


def _batch(B=4, N=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(B, N * 3, generator=g) * 10
    x_lag = x + 0.05 * torch.randn(B, N * 3, generator=g)
    box = (torch.eye(3) * 10.0).unsqueeze(0).expand(B, -1, -1).contiguous()
    return (x, x_lag, torch.zeros(B, dtype=torch.long), box, box.clone())


def test_the_ce_reads_both_endpoints_and_the_block_class():
    """CE_b is over the atoms of the t frame AND the t+lag frame, against the class
    that phase_by_block assigns to block b -- here block 1 -> class 0, crosswise."""
    m = PerSiteVAMPNetModule(_cfg(lambda_ce=0.5, partition=[[0, 1, 2], [3]],
                                  by_block=[1, 0])).eval()
    z = m.model.atomic_numbers
    batches = {0: _batch(seed=1), 1: _batch(seed=2)}
    with torch.no_grad():
        loss = m._joint_loss(batches, {0: z, 1: z})
        want = {}
        for b, cls in ((0, [3]), (1, [0, 1, 2])):
            x, x_lag, _, box, box_lag = batches[b]
            p0 = m.model.encode_z(x, box, z)["Al"].reshape(-1, 4)
            p1 = m.model.encode_z(x_lag, box_lag, z)["Al"].reshape(-1, 4)
            want[b] = phase_class_ce(torch.cat([p0, p1]), torch.tensor(cls))
            t_only = phase_class_ce(p0, torch.tensor(cls))
            assert not torch.equal(t_only, want[b])      # the t frame alone differs
    for b in (0, 1):
        assert torch.equal(m._last_joint["ce"][b], want[b])
    terms = [-m._last_joint["vamp2"][b] + 0.5 * want[b] for b in (0, 1)]
    assert torch.equal(loss, torch.stack(terms).mean())


def test_lambda_ce_zero_with_a_partition_measures_but_does_not_optimise():
    """The unsupervised control: the CE is reported, the loss is VAMP-2 alone."""
    plain = PerSiteVAMPNetModule(_cfg()).eval()
    control = PerSiteVAMPNetModule(_cfg(lambda_ce=0.0, partition=[[0, 1, 2], [3]],
                                        by_block=[0])).eval()
    control.load_state_dict(plain.state_dict())
    z = plain.model.atomic_numbers
    with torch.no_grad():
        a = plain._joint_loss({0: _batch()}, {0: z})
        b = control._joint_loss({0: _batch()}, {0: z})
    assert torch.equal(a, b)
    assert 0 in control._last_joint["ce"] and not plain._last_joint["ce"]


def test_a_tuple_batch_with_lambda_ce_is_refused():
    """A tuple batch carries no block, so a configured CE would silently not apply."""
    m = PerSiteVAMPNetModule(_cfg(lambda_ce=1.0, partition=[[0, 1, 2], [3]], by_block=[0, 1]))
    with pytest.raises(ValueError, match="dict batches"):
        m._tuple_loss(_batch())


def test_an_empty_class_is_refused():
    with pytest.raises(ValueError, match="empty"):
        PerSiteVAMPNetModule(_cfg(lambda_ce=1.0, partition=[[0, 1, 2, 3], []], by_block=[0, 1]))


def test_ce_endpoints_t_reads_the_t_frame_only_with_its_own_floor():
    """The MultiPhaseLitModule convention, transcribed: t frame only, floor 1e-30."""
    cfg = _cfg(lambda_ce=1.0, partition=[[0, 1, 2], [3]], by_block=[0, 1])
    cfg["loss"].update(ce_endpoints="t", ce_eps=1e-30)
    m = PerSiteVAMPNetModule(cfg).eval()
    z = m.model.atomic_numbers
    batches = {0: _batch(seed=1), 1: _batch(seed=2)}
    with torch.no_grad():
        m._joint_loss(batches, {0: z, 1: z})
        for b, cls in ((0, [0, 1, 2]), (1, [3])):
            x, x_lag, _, box, _ = batches[b]
            p0 = m.model.encode_z(x, box, z)["Al"].reshape(-1, 4)
            want = phase_class_ce(p0, torch.tensor(cls), eps=1e-30)
            assert torch.equal(m._last_joint["ce"][b], want)


def test_the_floor_zeroes_the_gradient_below_it():
    """ce_eps is a clamp: under it the class mass gets no gradient at all."""
    probs = torch.tensor([[1e-12, 1.0 - 1e-12]], requires_grad=True)
    phase_class_ce(probs, torch.tensor([0]), eps=1e-8).backward()
    assert probs.grad.abs().sum().item() == 0.0
    probs.grad = None
    phase_class_ce(probs, torch.tensor([0]), eps=1e-30).backward()
    assert probs.grad[0, 0].item() < 0.0


@pytest.mark.parametrize("bad", [{"ce_endpoints": "tlag"}, {"ce_endpoints": "t+tlag"},
                                 {"ce_eps": 0.0}, {"ce_eps": -1e-8}])
def test_an_unknown_ce_convention_is_refused(bad):
    cfg = _cfg(lambda_ce=1.0, partition=[[0, 1, 2], [3]], by_block=[0, 1])
    cfg["loss"].update(bad)
    with pytest.raises(ValueError, match="ce_endpoints|ce_eps"):
        PerSiteVAMPNetModule(cfg)


def test_a_one_block_joint_run_logs_the_tuple_runs_keys(tmp_path):
    """Same keys, same step/epoch flags, as the logger sees them -- plus the joint ones."""
    from pathlib import Path

    import lightning as L
    import numpy as np
    from lightning.pytorch.loggers import CSVLogger

    from entrovamp.data import JointDataModule, TimeLaggedDataModule
    from entrovamp.data.dataset import TimeLaggedDataset

    rng = np.random.default_rng(0)
    pos = (rng.random((40, 8, 3), dtype=np.float32) * 10)
    boxes = np.tile(np.eye(3, dtype=np.float32) * 10, (40, 1, 1))
    np.savez(tmp_path / "j.npz", lengths=np.array([40]), phase=np.array([0], dtype=np.int8),
             positions_0=pos, boxes_0=boxes, z_0=np.array([13] * 8))
    joint = JointDataModule(tmp_path / "j.npz", lag=1, batch_size=4, num_workers=0,
                            val_frac=0.2, test_frac=0.0)

    class Tuple(TimeLaggedDataModule):
        def setup(self, stage=None):
            self.atomic_numbers = [13] * 8
            flat = pos.reshape(40, 24)
            self.datasets = {"train": TimeLaggedDataset(flat[:32], [32], 1, boxes[:32]),
                             "val": TimeLaggedDataset(flat[32:], [8], 1, boxes[32:])}

    tup = Tuple(data_root=str(tmp_path), xyz_files=["none"], batch_size=4, num_workers=0)

    def keys(dm, name):
        torch.manual_seed(0)
        m = PerSiteVAMPNetModule(_cfg())
        t = L.Trainer(max_epochs=1, accelerator="cpu", enable_checkpointing=False,
                      enable_progress_bar=False, limit_train_batches=3, num_sanity_val_steps=0,
                      logger=CSVLogger(tmp_path, name=name), log_every_n_steps=1)
        t.fit(m, datamodule=dm)
        header = (Path(t.logger.log_dir) / "metrics.csv").read_text().splitlines()[0]
        return set(header.split(",")) - {"epoch", "step"}

    tuple_keys, joint_keys = keys(tup, "tuple"), keys(joint, "joint")
    assert tuple_keys <= joint_keys, tuple_keys - joint_keys
    assert "train/loss_Al_step" in joint_keys and "train/loss_Al_epoch" in joint_keys
    assert joint_keys - tuple_keys == {"train/vamp2", "train/vamp2_b0",
                                       "val/vamp2", "val/vamp2_b0"}


@pytest.mark.parametrize("eps", [1e-8, 1e-30])
def test_the_module_ce_uses_the_configured_floor(eps):
    """An atom with class mass 1e-12 is floored at 1e-8 (CE = -ln 1e-8) but not at
    1e-30 (CE = -ln 1e-12): the module's CE must take its floor from config."""
    cfg = _cfg(lambda_ce=1.0, partition=[[0, 1, 2], [3]], by_block=[1])
    cfg["loss"].update(ce_eps=eps)
    m = PerSiteVAMPNetModule(cfg)
    p = torch.tensor([[[0.5, 0.5 - 1e-12, 0.0, 1e-12]]], dtype=torch.float64)  # (1, 1, 4)
    ce = m._block_ce({"Al": p}, {"Al": p}, 0)
    assert ce.item() == pytest.approx(-torch.log(torch.tensor(max(1e-12, eps),
                                                              dtype=torch.float64)).item(),
                                      rel=1e-9)


@pytest.mark.parametrize("eps", [1e-30, 1e-8])
def test_a_float16_floor_below_tiny_flushes_to_zero_and_warns(eps):
    """Measured, not assumed: in float16 (precision 16-true) both conventions' floors
    round to 0, so an atom whose class mass underflowed gives CE = inf -- the floor
    does not hold. phase_class_ce says so, once per dtype. float32 with the same floor
    is finite and silent."""
    import math
    import warnings

    import entrovamp.models.lit_module as lm
    probs32 = torch.softmax(torch.tensor([[30.0, -30.0, -30.0], [0.0, 0.0, 0.0]]), -1)
    states = torch.tensor([1, 2])
    lm._CE_EPS_WARNED.discard(torch.float16)
    with pytest.warns(UserWarning, match="below the smallest normal"):
        ce16 = phase_class_ce(probs32.half(), states, eps=eps)
    assert torch.tensor(eps, dtype=torch.float16).item() == 0.0
    assert ce16.item() == math.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # once per dtype: silent now,
        phase_class_ce(probs32.half(), states, eps=eps)
        ce32 = phase_class_ce(probs32, states, eps=eps)  # and float32 never warns
    assert math.isfinite(ce32.item())
