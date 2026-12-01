"""The ragged-N route: a per-call `z` overriding the registered supercell.

Eager-only, never exported. Two claims: on the buffer's own supercell it is bit-identical
to the buffer path (so single-block training through it is the existing training); and
it accepts a different atom count (so a 432-atom block trains in the same model as a
512-atom one, which is what joint AgI training needs).
"""
import pytest
import torch

from entrovamp.models.encoder import GETEncoder
from entrovamp.models.head import PerElementHead
from entrovamp.models.vampnet import PerSiteVAMPNet


def _z(n_a: int, n_b: int) -> torch.Tensor:
    return torch.tensor([47] * n_a + [53] * n_b, dtype=torch.long)


def _box(B: int) -> torch.Tensor:
    return (torch.eye(3) * 10.0).unsqueeze(0).expand(B, -1, -1).contiguous()


def test_encoder_z_path_is_bit_identical_to_the_buffer_path():
    torch.manual_seed(0)
    z = _z(8, 8)
    enc = GETEncoder(z, dim=32, num_heads=4, n_layers=2, num_rbf=8, max_radius=4.0)
    x = torch.rand(2, 16 * 3) * 10
    out_buffer = enc(x, _box(2))
    out_z = enc(x, _box(2), z=z)
    assert torch.equal(out_buffer, out_z)


def test_encoder_z_path_takes_another_atom_count():
    torch.manual_seed(0)
    enc = GETEncoder(_z(8, 8), dim=32, num_heads=4, n_layers=2, num_rbf=8, max_radius=4.0)
    x = torch.rand(2, 12 * 3) * 10
    out = enc(x, _box(2), z=_z(6, 6))
    assert out.shape == (2, 12, 32)


# Li / P / S interleaved as a LAMMPS dump sorted by id leaves them, with heads on Li
# and S only: no headed element is a leading contiguous run, and P is graph context.
# A router that took "the first N_e atoms" instead of "the atoms of element e" agrees
# with the real one on _z(8, 8) (the head's element first) and on nothing else.
INTERLEAVED = torch.tensor([3, 15, 16, 3, 16, 3, 15, 3, 16, 16, 3, 3])
INTERLEAVED_SMALL = torch.tensor([16, 3, 15, 3, 16, 3, 3, 16])
CASES = {
    "leading-run": (_z(8, 8), _z(6, 6), {"Ag": 4}),
    "interleaved": (INTERLEAVED, INTERLEAVED_SMALL, {"Li": 3, "S": 2}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_head_z_path_matches_and_routes_other_n(case):
    z, z_small, states = CASES[case]
    torch.manual_seed(0)
    head = PerElementHead(z, in_dim=32, num_states_per_element=states)
    feats = torch.rand(2, z.numel(), 32)
    for symbol in head.element_symbols:
        assert torch.equal(head(feats)[symbol], head.forward_z(feats, z)[symbol])
        assert torch.equal(head.logits(feats)[symbol], head.logits_z(feats, z)[symbol])
    feats_small = torch.rand(2, z_small.numel(), 32)
    out = head.logits_z(feats_small, z_small)
    for symbol, z_e in zip(head.element_symbols, head.element_zs):
        # routed by species: element e's head sees exactly element e's atoms, in order
        own = (z_small == z_e).nonzero().flatten()
        assert torch.equal(out[symbol], head.heads[symbol](feats_small[:, own]))
        assert out[symbol].shape == (2, own.numel(), states[symbol])


def test_head_z_path_refuses_a_shape_mismatch():
    import pytest
    head = PerElementHead(_z(8, 8), in_dim=32, num_states_per_element={"Ag": 4})
    with pytest.raises(ValueError, match="atoms"):
        head.forward_z(torch.rand(2, 16, 32), _z(6, 6))


def test_model_encode_z_matches_encode_on_the_buffer_supercell():
    torch.manual_seed(0)
    z = _z(8, 8)
    cfg = {"atomic_numbers": z, "num_states_per_element": {"Ag": 4}, "use_pbc": True,
           "get": {"dim": 32, "num_heads": 4, "n_layers": 2, "num_rbf": 8, "max_radius": 4.0}}
    model = PerSiteVAMPNet(cfg)
    x = torch.rand(2, 16 * 3) * 10
    assert torch.equal(model.encode(x, _box(2))["Ag"], model.encode_z(x, _box(2), z)["Ag"])


def test_the_encoder_embeds_z_not_the_registered_buffer():
    """Same atom count, different species order: a model registered on z_a and
    called with z=z_b must be the model registered on z_b, to the bit. An encoder that
    embedded its own buffer (or a slice of it) instead of z would still pass every
    shape check and the buffer-supercell equality above."""
    torch.manual_seed(0)
    z_a = _z(4, 4)                                   # [Ag]*4 + [I]*4
    z_b = torch.tensor([47, 53] * 4)                 # interleaved
    get = {"dim": 32, "num_heads": 4, "n_layers": 2, "num_rbf": 8, "max_radius": 4.0}
    model_a = PerSiteVAMPNet({"atomic_numbers": z_a, "num_states_per_element": {"Ag": 4},
                              "use_pbc": True, "get": get})
    model_b = PerSiteVAMPNet({"atomic_numbers": z_b, "num_states_per_element": {"Ag": 4},
                              "use_pbc": True, "get": get})
    weights = {k: v for k, v in model_a.state_dict().items()
               if not k.endswith("atomic_numbers")}  # the supercell stays each model's own
    model_b.load_state_dict(weights, strict=False)
    x = torch.rand(2, 8 * 3) * 10
    via_z = model_a.encode_z(x, _box(2), z_b)["Ag"]
    assert torch.equal(via_z, model_b.encode(x, _box(2))["Ag"])
    assert not torch.equal(via_z, model_a.encode(x, _box(2))["Ag"])


def test_the_z_path_does_not_break_scripting():
    """The z-path is @torch.jit.ignore; scripting the model must still work."""
    z = _z(4, 4)
    cfg = {"atomic_numbers": z, "num_states_per_element": {"Ag": 3}, "use_pbc": True,
           "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 4, "max_radius": 4.0}}
    torch.jit.script(PerSiteVAMPNet(cfg))
