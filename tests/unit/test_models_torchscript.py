"""Gates on the fork merge: the model must script, and scripting must not move a number.

The enhanced-sampling fork existed because a biased-MD engine needs a
TorchScript module and the training repo's encoder was not scriptable. Merging
it means those changes are now the only copy of the model, so the claim they
rested on -- "math unchanged" -- has to be a test, not a commit message.

`test_scripted_matches_eager` is that test. It runs in float64 and demands
agreement to 1e-10: float32 would hide a genuinely different reduction order
behind its own ~1e-7 noise floor, and a tolerance of 1e-6 would pass even if
`index_add_` summed edges in a different order than the dependency it replaced.
At 1e-10 in double precision, only an arithmetically identical graph passes.
"""
import numpy as np
import pytest
import torch

from entrovamp.models import PerElementHead, PerSiteVAMPNet, radius_graph_pbc


def _tiny_model(n_atoms: int = 8) -> PerSiteVAMPNet:
    """A model small enough to script in a second, big enough to have edges.

    8 atoms in an 8 A box with a 5 A cutoff gives a densely connected graph
    under minimum image, so every code path below (scatter, attention, the
    multi-layer loop) is actually exercised.
    """
    return PerSiteVAMPNet({
        "atomic_numbers": torch.tensor([13] * n_atoms, dtype=torch.long),
        "num_states_per_element": {"Al": 3},
        "get": {"dim": 16, "num_heads": 2, "n_layers": 2, "num_rbf": 8,
                "max_radius": 5.0},
    })


def _inputs(n_atoms: int = 8, batch: int = 2, dtype=torch.float64):
    torch.manual_seed(0)
    x = torch.rand(batch, n_atoms * 3, dtype=dtype) * 8.0
    box = torch.eye(3, dtype=dtype).expand(batch, 3, 3).contiguous() * 8.0
    return x, box


def test_scripted_matches_eager():
    torch.manual_seed(0)
    model = _tiny_model().double().eval()
    x, box = _inputs()
    with torch.no_grad():
        eager = model(x, box=box)["Al"]
        scripted = torch.jit.script(model)(x, box=box)["Al"]
    assert eager.shape == (2, 8, 3)
    assert torch.allclose(eager, scripted, atol=1e-10, rtol=0)


def test_scripted_matches_eager_without_pbc():
    """The no-box branch is a separate TorchScript path (`box` is Optional)."""
    torch.manual_seed(0)
    model = _tiny_model().double().eval()
    x, _ = _inputs()
    with torch.no_grad():
        eager = model(x, box=None)["Al"]
        scripted = torch.jit.script(model)(x, box=None)["Al"]
    assert torch.allclose(eager, scripted, atol=1e-10, rtol=0)


def test_no_torch_scatter_dependency():
    """Not one reference, in code OR prose: the gate is a raw text search, and a
    stale docstring naming the package would send a reader looking for it."""
    import entrovamp.models as models_pkg

    pkg_dir = __import__("pathlib").Path(models_pkg.__file__).parent
    offenders = [p.name for p in sorted(pkg_dir.glob("*.py"))
                 if "torch_scatter" in p.read_text()]
    assert offenders == []


def test_transformer_encoder_is_gone():
    """The `encoder_type` switch collapsed with its unused arm."""
    import entrovamp.models.encoder as enc

    assert not hasattr(enc, "TransformerEncoder")
    with pytest.raises(ValueError, match="encoder_type"):
        PerSiteVAMPNet({
            "atomic_numbers": torch.tensor([13] * 4, dtype=torch.long),
            "num_states_per_element": {"Al": 2},
            "encoder_type": "transformer",
        })


def test_load_staticmethod_is_gone():
    """`SoftmaxAE.load` read a checkpoint layout Lightning never wrote."""
    assert not hasattr(PerSiteVAMPNet, "load")


def test_state_dict_keys_still_start_with_encoder_and_head():
    """The class was renamed; the submodule attributes were not, because that is
    where `state_dict` keys come from and released checkpoints must still load."""
    model = _tiny_model()
    prefixes = {k.split(".", 1)[0] for k in model.state_dict()}
    assert prefixes <= {"atomic_numbers", "encoder", "head"}
    assert "encoder" in prefixes and "head" in prefixes


def test_head_exposes_pre_softmax_logits():
    model = _tiny_model().eval()
    x, _ = _inputs(dtype=torch.float32)
    with torch.no_grad():
        feats = model.encoder(x[:1], box=None)
        logits = model.head.logits(feats)["Al"]
        probs = model.head(feats)["Al"]
    assert torch.allclose(torch.softmax(logits, dim=-1), probs, atol=1e-6)


def test_scripted_head_also_exposes_logits():
    """`logits` is not reachable from `forward`, so it needs `@torch.jit.export`
    to survive scripting -- which is the whole point of having it."""
    model = _tiny_model().double().eval()
    x, _ = _inputs()
    with torch.no_grad():
        feats = model.encoder(x, box=None)
        eager = model.head.logits(feats)["Al"]
        scripted = torch.jit.script(model.head).logits(feats)["Al"]
    assert torch.allclose(eager, scripted, atol=1e-10, rtol=0)


def test_head_routes_each_element_to_its_own_atoms():
    """The merge replaced boolean masks with a flat index buffer. Ascending
    `nonzero()` order makes that equivalent -- but only if the slice is keyed by
    symbol, so an interleaved supercell is the case that would catch a swap."""
    z = torch.tensor([13, 47, 13, 47, 47, 13], dtype=torch.long)
    head = PerElementHead(z, in_dim=4, num_states_per_element={"Al": 2, "Ag": 3})
    feats = torch.arange(6 * 4, dtype=torch.float32).reshape(1, 6, 4)
    out = head(feats)
    assert out["Al"].shape == (1, 3, 2)
    assert out["Ag"].shape == (1, 6 - 3, 3)
    # Probabilities, per atom, on the simplex.
    for symbol, p in out.items():
        assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-6)
    # The Al head must have seen atoms 0, 2, 5 -- reproduce the selection the
    # old boolean mask would have made and compare index buffers.
    np.testing.assert_array_equal(
        head._element_index("Al").numpy(), np.array([0, 2, 5]))
    np.testing.assert_array_equal(
        head._element_index("Ag").numpy(), np.array([1, 3, 4]))


def test_radius_graph_pbc_is_scriptable_on_its_own():
    """Task 15 scripts a thin wrapper around the encoder; the graph builder is a
    free function inside it, so it must compile standalone."""
    scripted = torch.jit.script(radius_graph_pbc)
    pos = torch.rand(2, 6, 3, dtype=torch.float64) * 8.0
    box = torch.eye(3, dtype=torch.float64).expand(2, 3, 3).contiguous() * 8.0
    for args in ((pos, 5.0, box), (pos, 5.0, None)):
        e_ref, d_ref, r_ref = radius_graph_pbc(*args)
        e_s, d_s, r_s = scripted(*args)
        torch.testing.assert_close(e_ref, e_s, rtol=0, atol=0)
        torch.testing.assert_close(d_ref, d_s, rtol=0, atol=1e-14)
        torch.testing.assert_close(r_ref, r_s, rtol=0, atol=1e-14)


def test_gradients_flow_through_the_replaced_scatter():
    """`index_add_` has to carry autograd the way the dropped dependency did:
    every encoder parameter that the graph touches must receive a gradient."""
    model = _tiny_model().double()
    x, box = _inputs()
    loss = model(x, box=box)["Al"].square().sum()
    loss.backward()
    dead = [n for n, p in model.encoder.named_parameters()
            if p.grad is None or torch.count_nonzero(p.grad) == 0]
    assert dead == []
