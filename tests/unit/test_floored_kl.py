"""The floored-KL class CV: the math on known cases, then the module on a tiny model.

The math (build_log_q_eps / floored_kl / class_mass) is the source's, unchanged; the
cases below are the ones whose answer is known by construction. The module is then
checked the way tests/unit/test_cv.py checks the entropy CV: it scripts, the TorchScript
file reproduces the eager value, and the metatomic envelope loads back and agrees.
"""
import math

import numpy as np
import pytest
import torch

from entrovamp.cv.floored_kl import (FlooredKLCV, build_floored_kl_cv, build_log_q_eps,
                                     class_mass, floored_kl, measure_q_ref)


def test_floored_reference_sums_to_one_and_floors_the_complement():
    q = torch.tensor([0.5, 0.3, 0.1, 0.05, 0.05], dtype=torch.float64)
    logq = build_log_q_eps(q, torch.tensor([0, 1]), eps=1e-2)
    qe = logq.exp()
    assert qe.sum().item() == pytest.approx(1.0, abs=1e-12)
    assert torch.allclose(qe[2:], torch.full((3,), 1e-2, dtype=torch.float64))


def test_eps_domain_bound_raises():
    q = torch.ones(5, dtype=torch.float64) / 5
    with pytest.raises(ValueError, match="1/n_comp"):
        build_log_q_eps(q, torch.tensor([0, 1]), eps=1.0 / 3)      # 3 complement states
    with pytest.raises(ValueError, match="> 0"):
        build_log_q_eps(q, torch.tensor([0, 1]), eps=0.0)


def test_a_reference_block_without_mass_is_refused():
    q = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="no mass"):
        build_log_q_eps(q, torch.tensor([0, 1]), eps=1e-2)


def test_kl_is_zero_at_the_reference_and_bounded_by_minus_log_eps():
    q = torch.tensor([0.6, 0.4, 0.0, 0.0], dtype=torch.float64)
    logq = build_log_q_eps(q, torch.tensor([0, 1]), eps=1e-2)
    at_ref = torch.log(logq.exp()).unsqueeze(0)          # logits whose softmax == q^eps
    assert floored_kl(at_ref, logq).item() == pytest.approx(0.0, abs=1e-12)
    far = torch.tensor([[-1e3, -1e3, 50.0, -1e3]], dtype=torch.float64)   # all mass on one complement state
    assert floored_kl(far, logq).item() == pytest.approx(-math.log(1e-2), rel=1e-9)


def test_kl_is_finite_when_the_reference_block_underflows():
    q = torch.tensor([0.6, 0.4, 0.0, 0.0], dtype=torch.float64)
    logq = build_log_q_eps(q, torch.tensor([0, 1]), eps=1e-2)
    logits = torch.tensor([[-800.0, -800.0, 0.0, 0.0]], dtype=torch.float64)
    assert torch.isfinite(floored_kl(logits, logq)).all()


def test_class_mass_is_the_softmax_mass_on_the_block():
    logits = torch.zeros(3, 4)
    assert torch.allclose(class_mass(logits, torch.tensor([2, 3])), torch.full((3,), 0.5))


def test_the_phase_progress_term_is_not_deleted():
    """Section 4.5's trap: KL against q^eps, not sum p log p on the complement. Moving
    mass from the reference block to the complement must RAISE the divergence by
    ~ -log(eps) per unit mass, which a q = 1 complement would not."""
    q = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64)
    logq = build_log_q_eps(q, torch.tensor([0, 1]), eps=1e-3)
    half = torch.log(torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float64))
    s = floored_kl(half, logq).item()
    # p = 1/4 each: 0.5 * log(0.25/0.4995) + 0.5 * log(0.25/1e-3)
    want = 0.5 * math.log(0.25 / (0.5 * (1 - 2e-3))) + 0.5 * math.log(0.25 / 1e-3)
    assert s == pytest.approx(want, rel=1e-12)


# --------------------------------------------------------------------- the module
Z = [47] * 6 + [53] * 6          # a leading run of the headed element, then graph context
K = 5
PARTITION = {"a": [0, 1], "b": [2, 3, 4]}


def _hparams(z=Z):
    return {"atomic_numbers": list(z), "num_states_per_element": {"Ag": K},
            "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                    "max_radius": 4.0}}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    """A Lightning-shaped checkpoint of an untrained model: what load_encoder_logits reads."""
    from entrovamp.models import PerSiteVAMPNet
    torch.manual_seed(0)
    model = PerSiteVAMPNet(_hparams())
    path = tmp_path_factory.mktemp("ckpt") / "tiny.ckpt"
    torch.save({"hyper_parameters": _hparams(),
                "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               path)
    return path


def _frame(n=12, seed=0, box=9.0):
    rng = np.random.default_rng(seed)
    return (torch.tensor(rng.random((n, 3)) * box, dtype=torch.float64),
            torch.eye(3, dtype=torch.float64) * box)


def _cv(ckpt, ref="a", eps=1e-2):
    q = torch.full((K,), 1.0 / K, dtype=torch.float64)
    return build_floored_kl_cv(ckpt, symbol="Ag", ref_states=PARTITION[ref], q_ref=q,
                               eps=eps)


def test_the_cv_is_the_mean_of_its_per_atom_divergences(ckpt):
    cv = _cv(ckpt)
    pos, cell = _frame()
    with torch.no_grad():
        per = cv.per_atom(pos, cell)
        assert per.shape == (6,)                     # only the headed element
        assert cv(pos, cell).item() == pytest.approx(per.mean().item(), rel=0, abs=0)
        assert (per >= -1e-12).all() and (per <= cv.ceiling + 1e-12).all()
    assert cv.ceiling == pytest.approx(-math.log(1e-2))
    assert cv.ref_states == [0, 1] and cv.n_complement_states == 3


def test_the_floored_kl_cv_scripts_and_exports(ckpt, tmp_path):
    from entrovamp.cv import export_torchscript
    cv = _cv(ckpt, ref="b", eps=1e-3)
    out = export_torchscript(cv, tmp_path / "cv.pt")
    loaded = torch.jit.load(str(out))
    for seed in range(3):
        pos, cell = _frame(seed=seed)
        with torch.no_grad():
            assert loaded(pos, cell).item() == cv(pos, cell).item()   # exact, CPU
    assert loaded.ceiling == cv.ceiling and list(loaded.ref_states) == [2, 3, 4]


def test_the_exported_metatomic_model_loads_back_and_agrees(ckpt, tmp_path):
    pytest.importorskip("metatomic.torch")      # env/setup_env.sh installs it
    from metatomic.torch import (ModelEvaluationOptions, ModelOutput, System,
                                 load_atomistic_model)
    from entrovamp.cv.export import export_metatomic
    cv = _cv(ckpt)
    model = load_atomistic_model(str(export_metatomic(cv, tmp_path / "cv.pt",
                                                      atomic_types=[47, 53])))
    pos, cell = _frame(seed=4)
    system = System(types=torch.tensor(Z, dtype=torch.int32), positions=pos, cell=cell,
                    pbc=torch.tensor([True, True, True]))
    options = ModelEvaluationOptions(
        length_unit="angstrom",
        outputs={"features": ModelOutput(quantity="", unit="", sample_kind="system")})
    got = model([system], options, False)["features"].block().values.item()
    with torch.no_grad():
        assert got == cv(pos, cell).item()


def test_a_reference_the_head_does_not_have_is_refused(ckpt):
    q = torch.full((K,), 1.0 / K, dtype=torch.float64)
    with pytest.raises(ValueError, match="states"):
        build_floored_kl_cv(ckpt, symbol="Ag", ref_states=[3, 7], q_ref=q, eps=1e-2)
    with pytest.raises(ValueError, match="entries"):
        build_floored_kl_cv(ckpt, symbol="Ag", ref_states=[0], q_ref=q[:4], eps=1e-2)


def _npz(path, blocks):
    arrays = {}
    for b, (z, n) in enumerate(blocks):
        rng = np.random.default_rng(b)
        arrays[f"positions_{b}"] = (rng.random((n, len(z), 3)) * 9.0).astype(np.float32)
        arrays[f"boxes_{b}"] = np.tile(np.eye(3, dtype=np.float32) * 9.0, (n, 1, 1))
        arrays[f"z_{b}"] = np.asarray(z, dtype=np.int64)
    np.savez(path, phase=np.arange(len(blocks), dtype=np.int8), **arrays)
    return path


def test_measure_q_ref_reads_the_held_out_tail_by_either_route(ckpt, tmp_path):
    """Buffer path on the registered supercell, z-path on another atom count; on the
    registered supercell the two routes are the same function, so q_ref agrees exactly."""
    from entrovamp.cv import load_encoder_logits
    small = [47] * 4 + [53] * 4
    npz = _npz(tmp_path / "joint.npz", [(Z, 50), (small, 50)])
    enc = load_encoder_logits(ckpt, symbol="Ag")
    got = measure_q_ref(enc, npz, block=0, val_frac=0.1, test_frac=0.1, target_frames=5)
    assert got["route"] == "buffer" and got["test_slice"] == [45, 50]
    assert got["stride"] == 1 and got["n_frames"] == 5 and got["n_atoms_headed"] == 6
    assert got["q_ref"].sum() == pytest.approx(1.0, abs=1e-12)
    zpath = measure_q_ref(enc, npz, block=0, val_frac=0.1, test_frac=0.1,
                          target_frames=5, z=np.asarray(Z))
    assert zpath["route"] == "z_path"
    np.testing.assert_array_equal(zpath["q_ref"], got["q_ref"])
    other = measure_q_ref(enc, npz, block=1, val_frac=0.1, test_frac=0.1, target_frames=5)
    assert other["route"] == "z_path" and other["n_atoms_headed"] == 4


# ------------------------------------------------ export-cv: the partition is THIS one
def _joint_ckpt(path, classes):
    """The tiny model, with the hparams a joint-trained checkpoint carries: the class
    partition (block order) under loss.phase_partition, and the split it trained on."""
    from entrovamp.models import PerSiteVAMPNet
    torch.manual_seed(0)
    model = PerSiteVAMPNet(_hparams())
    hp = dict(_hparams(), loss={"phase_partition": classes},
              data={"val_frac": 0.1, "test_frac": 0.1})
    torch.save({"hyper_parameters": hp,
                "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               path)
    return path


def _floored_kl_export(tmp_path, ckpt, partition):
    """A scratch experiment (system.yaml + configs/export.yaml) around ``ckpt``."""
    import yaml
    from entrovamp import cli
    exp = tmp_path / "exp"
    (exp / "configs").mkdir(parents=True, exist_ok=True)
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "T", "data_root": "d",
        "phases": {"a": {"files": ["a.dump"]}, "b": {"files": ["b.dump"]}},
        "blocks": [{"phase": "a", "npz_block": 0}, {"phase": "b", "npz_block": 1}],
        "phase_partition": partition}))
    npz = _npz(tmp_path / "joint.npz", [(Z, 40), (Z, 40)])
    cfg = {"system": "../system.yaml", "checkpoint": str(ckpt), "kind": "floored_kl",
           "symbol": "Ag", "npz_path": str(npz), "references": ["a", "b"],
           "eps": {"a": 1e-2, "b": 1e-3}, "q_ref_target_frames": 4,
           "out_dir": str(tmp_path / "out"), "manifest": None}
    return cli._export_floored_kl(cfg, exp / "configs" / "export.yaml")


def test_export_refuses_a_label_swapped_partition(tmp_path):
    """Swapping two phases' states in system.yaml keeps every block a class of the
    checkpoint, so a membership check passes it -- and cv_a would be floored on b's
    states. The export must compare the partition in BLOCK order with the recorded one."""
    ckpt = _joint_ckpt(tmp_path / "joint.ckpt", [[0, 1], [2, 3, 4]])
    with pytest.raises(SystemExit, match="trained with classes"):
        _floored_kl_export(tmp_path, ckpt, {"a": [2, 3, 4], "b": [0, 1]})
    out = _floored_kl_export(tmp_path, ckpt, PARTITION)            # the right one runs
    assert [p.split("/")[-1] for p in out.splitlines()] == [
        "cv_a.torchscript.pt", "cv_b.torchscript.pt"]


def test_export_refuses_a_checkpoint_that_records_no_partition(tmp_path, ckpt):
    """Nothing to verify the partition against is a refusal, not a pass."""
    with pytest.raises(SystemExit, match="cannot be verified"):
        _floored_kl_export(tmp_path, ckpt, PARTITION)
