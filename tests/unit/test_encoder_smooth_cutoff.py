"""GETEncoder smooth_cutoff switch (2026-10-29).

The plain GaussianSmearing basis (our substitute for BAMBOO's ExpNormalSmearing) does not vanish at max_radius,
so the vector message, and through it the invariant output and any CV built on it, jumps when an atom crosses
the graph cutoff. smooth_cutoff=True multiplies the basis by the cosine cutoff as BAMBOO does. Checked here:
the step exists with the default, vanishes with the switch, the default is False, and the switch survives
torch.jit.script (the CV export path).
"""
import pytest
import torch

from entrovamp.models.encoder import GETEncoder


def _encoder(smooth):
    torch.manual_seed(0)
    return GETEncoder(torch.tensor([47, 47, 53]), dim=16, num_heads=4, n_layers=3, num_rbf=8, max_radius=4.0,
                      smooth_cutoff=smooth).double().eval()


def _features(enc, r):
    """All atoms' features when atom 2 sits at distance r from atom 0 along x; atom 1 (2.5, 0.6, 0) keeps atom 2
    inside its own cutoff. Three atoms are needed: in a two-atom cluster the vector message never reaches an
    invariant output, so no step is visible."""
    x = torch.tensor([[0.0, 0.0, 0.0, 2.5, 0.6, 0.0, r, 0.0, 0.0]], dtype=torch.float64)
    return enc(x)[0]


@pytest.mark.parametrize("smooth", [False, True])
def test_step_at_cutoff(smooth):
    enc = _encoder(smooth)
    with torch.no_grad():
        inside = _features(enc, 4.0 - 1e-7)
        outside = _features(enc, 4.0 + 1e-7)               # edge 0-2 no longer in the graph
        far = _features(enc, 3.0)
    jump = (inside - outside).abs().max().item()
    scale = (far - outside).abs().max().item()
    if smooth:
        assert jump < 1e-5 * scale, (jump, scale)
    else:
        assert jump > 1e-2 * scale, (jump, scale)          # documents the original step


def test_default_is_false():
    enc = GETEncoder(torch.tensor([47, 53]), dim=16, num_heads=4, n_layers=2, num_rbf=8, max_radius=4.0)
    assert enc.smooth_cutoff is False


@pytest.mark.parametrize("smooth", [False, True])
def test_scripted_matches_eager(smooth):
    enc = _encoder(smooth)
    scripted = torch.jit.script(enc)
    x = torch.tensor([[0.0, 0.0, 0.0, 2.5, 0.6, 0.0, 3.9, 0.1, 0.0]], dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(scripted(x), enc(x), atol=1e-12)
