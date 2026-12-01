"""One block with lambda_ce = 0 IS the existing module: same loss, to the bit.

This is the test of the claim that joint training is one parameter away from what the
entropy experiments train with. It drives the same weights through the tuple path and
through a {0: tuple} dict path with z = the registered supercell, and asserts equality
with `==`, not approx: the two paths must execute the same gathers on the same tensors.
"""
import pytest
import torch

from entrovamp.models.lit_module import PerSiteVAMPNetModule

# One element, and Li / P / S interleaved with heads on Li and S only -- the second is
# the case where routing by species and routing by "the first N_e atoms" disagree, so
# the gate has to hold there too, and two heads make the per-element weighting real.
SUPERCELLS = {
    "one-element": (torch.tensor([13] * 8), {"Al": 3}),
    "interleaved": (torch.tensor([3, 15, 16, 3, 16, 3, 15, 3, 16, 16, 3, 3]),
                    {"Li": 3, "S": 2}),
}


def _cfg(supercell="one-element"):
    z, states = SUPERCELLS[supercell]
    return {"atomic_numbers": z, "num_states_per_element": states,
            "use_pbc": True, "lag": 1,
            "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 4, "max_radius": 4.0},
            "loss": {"vamp2_eps": 1e-6}, "training": {}}


def _batch(B=6, N=8):
    torch.manual_seed(1)
    x = torch.rand(B, N * 3) * 10
    x_lag = x + 0.05 * torch.randn(B, N * 3)
    box = (torch.eye(3) * 10.0).unsqueeze(0).expand(B, -1, -1).contiguous()
    return (x, x_lag, torch.zeros(B, dtype=torch.long), box, box.clone())


@pytest.mark.parametrize("supercell", list(SUPERCELLS))
def test_dict_batch_with_one_block_and_no_ce_is_bit_identical(supercell):
    m = PerSiteVAMPNetModule(_cfg(supercell)).eval()
    z = m.model.atomic_numbers
    batch = _batch(N=z.numel())
    with torch.no_grad():
        tuple_loss = m._tuple_loss(batch)
        dict_loss = m._joint_loss({0: batch}, {0: z})
    assert tuple_loss.item() == dict_loss.item()
    assert torch.equal(tuple_loss, dict_loss)


@pytest.mark.parametrize("supercell", list(SUPERCELLS))
def test_two_identical_blocks_average_to_the_same_loss(supercell):
    m = PerSiteVAMPNetModule(_cfg(supercell)).eval()
    z = m.model.atomic_numbers
    batch = _batch(N=z.numel())
    with torch.no_grad():
        one = m._joint_loss({0: batch}, {0: z})
        two = m._joint_loss({0: batch, 1: batch}, {0: z, 1: z})
    assert two.item() == one.item()
