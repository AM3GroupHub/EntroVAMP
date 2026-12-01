"""GETEncoder inner cutoff (cutoff_inner, needs smooth_cutoff=True).

Edges get full weight up to cutoff_inner and a cosine taper from cutoff_inner to max_radius (switch_cutoff),
instead of the cosine from 0. The weight gates both the radial basis and the scalar attention. Checked here: the
switch function's values and smoothness, the argument checks, that the default None changes nothing, continuity
when an atom crosses either radius, that pairs inside cutoff_inner see no taper, the TorchScript path, the
config key, and the forward pass against the committed output of the authors' research code on shared weights.
"""
import numpy as np
import pytest
import torch

from entrovamp.models import PerSiteVAMPNet
from entrovamp.models.encoder import GETEncoder, cosine_cutoff, radius_graph_pbc, switch_cutoff



# --- switch_cutoff -----------------------------------------------------------------------------------------
def test_switch_cutoff_values():
    d = torch.tensor([0.0, 2.0, 4.0, 4.4, 4.5, 5.0, 5.5], dtype=torch.float64)
    f = switch_cutoff(d, 4.0, 5.0)
    assert torch.equal(f[:3], torch.ones(3, dtype=torch.float64))              # full weight up to inner
    assert abs(f[3].item() - 0.5 * (np.cos(0.4 * np.pi) + 1)) < 1e-12         # 4.4 A: 0.6545
    assert abs(f[4].item() - 0.5) < 1e-6                                        # midpoint of the taper
    assert f[5].item() == 0.0 and f[6].item() == 0.0
    # inner -> 0 recovers the plain cosine cutoff
    assert torch.allclose(switch_cutoff(d, 1e-12, 5.0), cosine_cutoff(d, 5.0))


def test_switch_cutoff_is_continuous_with_zero_slope_at_both_ends():
    for r in (4.0 + 1e-4, 5.0 - 1e-4):
        d = torch.tensor([r], dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(switch_cutoff(d, 4.0, 5.0).sum(), d)
        assert abs(g.item()) < 1e-2, (r, g.item())
    for r in (4.0, 5.0):
        d = torch.tensor([r - 1e-7, r + 1e-7], dtype=torch.float64)
        f = switch_cutoff(d, 4.0, 5.0)
        assert abs((f[0] - f[1]).item()) < 1e-6, (r, f)


# --- construction ------------------------------------------------------------------------------------------
_KW = dict(dim=16, num_heads=4, n_layers=3, num_rbf=8, max_radius=5.0)


def _encoder(**kw):
    torch.manual_seed(0)
    return GETEncoder(torch.tensor([47, 47, 53]), **{**_KW, **kw}).double().eval()


def test_cutoff_inner_requires_smooth_cutoff():
    with pytest.raises(ValueError, match="requires smooth_cutoff"):
        GETEncoder(torch.tensor([47, 53]), **_KW, smooth_cutoff=False, cutoff_inner=4.0)


@pytest.mark.parametrize("bad", [0.0, 5.0, 6.0, -1.0])
def test_cutoff_inner_must_lie_inside_the_radius(bad):
    with pytest.raises(ValueError):
        GETEncoder(torch.tensor([47, 53]), **_KW, smooth_cutoff=True, cutoff_inner=bad)


def _features(enc, r):
    """All atoms' features when atom 2 sits at distance r from atom 0 along x; atom 1 (2.5, 0.6, 0) keeps atom 2
    inside its own cutoff, so the vector message reaches an invariant output."""
    x = torch.tensor([[0.0, 0.0, 0.0, 2.5, 0.6, 0.0, r, 0.0, 0.0]], dtype=torch.float64)
    return enc(x)[0]


def test_default_none_is_bit_identical_to_smooth_cutoff_alone():
    a = _encoder(smooth_cutoff=True)
    b = _encoder(smooth_cutoff=True, cutoff_inner=None)
    assert a.state_dict().keys() == b.state_dict().keys()
    with torch.no_grad():
        for r in (3.3, 4.5):
            assert torch.equal(_features(a, r), _features(b, r))


# --- behaviour ---------------------------------------------------------------------------------------------
def test_output_is_continuous_when_an_atom_crosses_the_cutoff():
    """Continuous at max_radius (the edge leaves the graph) and at cutoff_inner (the taper starts)."""
    enc = _encoder(smooth_cutoff=True, cutoff_inner=4.0)
    with torch.no_grad():
        far = _features(enc, 3.0)
        for r0 in (5.0, 4.0):
            a, b = _features(enc, r0 - 1e-7), _features(enc, r0 + 1e-7)
            jump, scale = (a - b).abs().max().item(), (far - b).abs().max().item()
            assert jump < 1e-5 * scale, (r0, jump, scale)


def test_atoms_inside_r_on_are_unaffected_by_the_taper():
    """Every pair closer than cutoff_inner: weight exactly 1, the same as a model whose taper starts only just
    below max_radius. The plain cosine (cutoff_inner=None) weights the same pairs below 1 and differs."""
    x = torch.tensor([[0.0, 0.0, 0.0, 2.5, 0.6, 0.0, 3.7, 0.0, 0.0]], dtype=torch.float64)
    pair = torch.cdist(x.reshape(3, 3), x.reshape(3, 3))
    assert pair.max().item() < 4.0
    with torch.no_grad():
        tapered = _encoder(smooth_cutoff=True, cutoff_inner=4.0)(x)
        flat = _encoder(smooth_cutoff=True, cutoff_inner=5.0 - 1e-6)(x)
        cosine = _encoder(smooth_cutoff=True)(x)
    assert torch.equal(tapered, flat)
    assert (tapered - cosine).abs().max().item() > 1e-3


# --- an 8-atom triclinic cell with pairs on both sides of each radius ---------------------------------------
_Z = [47, 47, 47, 47, 47, 53, 53, 53]
_BOX = [[8.6, 0.0, 0.0], [0.8, 8.2, 0.0], [0.3, 0.5, 8.0]]


def _cell():
    frac = np.array([[(i + 1) * a % 1.0 for a in (0.6180339887, 0.4142135624, 0.7320508076)]
                     for i in range(len(_Z))])
    box = torch.tensor([_BOX], dtype=torch.float64)
    x = (torch.tensor(frac, dtype=torch.float64) @ box[0]).reshape(1, -1)
    return x, box


def _synthetic_encoder():
    """Deterministic weights (no RNG), so the committed values below do not depend on torch's generator."""
    enc = GETEncoder(torch.tensor(_Z), **_KW, smooth_cutoff=True, cutoff_inner=4.0).double().eval()
    with torch.no_grad():
        for i, p in enumerate(enc.parameters()):
            n = p.numel()
            p.copy_((0.5 * torch.sin(1.3 * torch.arange(n, dtype=torch.float64) + 0.7 * i)).reshape(p.shape))
    return enc


def _probe(out):
    """Eight numbers that pin the (1, 8, 16) output: each atom's features against a fixed probe vector."""
    return (out[0] @ torch.cos(torch.arange(out.shape[-1], dtype=out.dtype))).tolist()


# The source encoder's output (the authors' research code) on _cell() with _synthetic_encoder()'s weights,
# through _probe (bitwise equal to this package's output). With cutoff_inner=None each entry moves by 1e-2 to 5e-2.
SOURCE_PROBE = [-0.7885567454, -0.845412942, -0.8073290393, -0.8002841591,
                -0.8006674054, -0.7101077913, -0.7577845684, -0.6841621964]


def test_the_cell_straddles_both_radii():
    x, box = _cell()
    _, _, dist = radius_graph_pbc(x.reshape(1, len(_Z), 3), 100.0, box)    # every minimum-image pair
    assert (dist < 4.0).any() and ((dist > 4.0) & (dist < 5.0)).any() and (dist > 5.0).any()


def test_forward_matches_the_committed_source_values():
    x, box = _cell()
    with torch.no_grad():
        got = _probe(_synthetic_encoder()(x, box))
    assert np.allclose(got, SOURCE_PROBE, atol=1e-6, rtol=0), (got, SOURCE_PROBE)


def test_scripted_equals_eager_with_cutoff_inner():
    enc = _synthetic_encoder()
    scripted = torch.jit.script(enc)
    x, box = _cell()
    with torch.no_grad():
        assert torch.allclose(scripted(x, box), enc(x, box), atol=1e-6)


def test_vampnet_config_key_reaches_the_encoder():
    def net(get):
        return PerSiteVAMPNet({"atomic_numbers": [47, 47, 53], "num_states_per_element": {"Ag": 3, "I": 1},
                               "get": {**_KW, **get}})
    enc = net({"smooth_cutoff": True, "cutoff_inner": 4.0}).encoder
    assert enc.has_cutoff_inner is True and enc.cutoff_inner == 4.0
    assert enc.smooth_cutoff is True and enc.max_radius == 5.0
    enc = net({"smooth_cutoff": True}).encoder
    assert enc.has_cutoff_inner is False and enc.cutoff_inner == 0.0
