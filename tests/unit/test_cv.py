"""Collective variables: the CV itself, TorchScript export, and the PLUMED deck."""
import math

import numpy as np
import pytest
import torch

from entrovamp.cv import (
    EncoderLogits,
    SoftmaxEntropyCV,
    export_torchscript,
    softmax_entropy,
    write_plumed,
)
from entrovamp.cv.plumed import KB_EV, grid_from_corners, metatomic_line
from entrovamp.models import PerSiteVAMPNet


def _model(n=8, k=3):
    torch.manual_seed(0)
    return PerSiteVAMPNet({
        "atomic_numbers": torch.tensor([13] * n, dtype=torch.long),
        "num_states_per_element": {"Al": k},
        "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                "max_radius": 5.0},
    }).double().eval()


def _cv(n=8, k=3):
    m = _model(n, k)
    return SoftmaxEntropyCV(EncoderLogits(m.encoder, m.head, symbol="Al"), n_states=k)


# ── the entropy itself ───────────────────────────────────────────────────
def test_entropy_is_zero_in_the_one_hot_limit():
    logits = torch.tensor([[0.0, 1000.0, 0.0]], dtype=torch.float64)
    assert softmax_entropy(logits).item() == pytest.approx(0.0, abs=1e-12)


def test_entropy_is_log_k_at_the_uniform_point():
    logits = torch.zeros(1, 4, dtype=torch.float64)
    assert softmax_entropy(logits).item() == pytest.approx(math.log(4))


def test_entropy_stays_finite_where_naive_log_softmax_would_not():
    """log(softmax) underflows to -inf; log_softmax is logits - logsumexp."""
    logits = torch.tensor([[0.0, -800.0, -900.0]], dtype=torch.float64)
    h = softmax_entropy(logits)
    assert torch.isfinite(h).all()


def test_entropy_matches_the_plain_definition_on_safe_values():
    torch.manual_seed(1)
    logits = torch.randn(20, 5, dtype=torch.float64)
    p = torch.softmax(logits, dim=-1)
    assert torch.allclose(softmax_entropy(logits), -(p * p.log()).sum(-1), atol=1e-12)


def test_entropy_is_shift_invariant():
    """softmax ignores an additive constant, so the entropy must too."""
    torch.manual_seed(2)
    logits = torch.randn(10, 4, dtype=torch.float64)
    assert torch.allclose(softmax_entropy(logits), softmax_entropy(logits + 7.5),
                          atol=1e-12)


# ── the CV wrapper ───────────────────────────────────────────────────────
def test_cv_is_bounded_by_log_k():
    cv = _cv(k=3)
    pos = torch.rand(8, 3, dtype=torch.float64) * 8.0
    cell = torch.eye(3, dtype=torch.float64) * 8.0
    value = cv(pos, cell)
    assert value.ndim == 0
    assert 0.0 <= value.item() <= cv.log_k + 1e-12
    assert cv.log_k == pytest.approx(math.log(3))


def test_cv_is_the_mean_of_its_own_per_atom_values():
    cv = _cv()
    pos = torch.rand(8, 3, dtype=torch.float64) * 8.0
    cell = torch.eye(3, dtype=torch.float64) * 8.0
    assert cv(pos, cell).item() == pytest.approx(cv.per_atom(pos, cell).mean().item())


def test_probabilities_are_the_softmax_of_the_logits():
    cv = _cv()
    pos = torch.rand(8, 3, dtype=torch.float64) * 8.0
    cell = torch.eye(3, dtype=torch.float64) * 8.0
    assert torch.allclose(cv.probabilities(pos, cell),
                          torch.softmax(cv.logits(pos, cell), dim=-1), atol=1e-12)


def test_the_cv_is_differentiable_with_respect_to_positions():
    """PLUMED needs dCV/dx for the bias forces, even with frozen parameters."""
    cv = _cv()
    pos = (torch.rand(8, 3, dtype=torch.float64) * 8.0).requires_grad_(True)
    cell = torch.eye(3, dtype=torch.float64) * 8.0
    cv(pos, cell).backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    assert pos.grad.abs().sum() > 0


# ── TorchScript export ───────────────────────────────────────────────────
def test_exported_module_reproduces_the_python_value(tmp_path):
    cv = _cv()
    out = export_torchscript(cv, tmp_path / "cv.pt")
    loaded = torch.jit.load(str(out))
    pos = torch.rand(8, 3, dtype=torch.float64) * 8.0
    cell = torch.eye(3, dtype=torch.float64) * 8.0
    with torch.no_grad():
        assert torch.allclose(cv(pos, cell), loaded(pos, cell), atol=1e-10, rtol=0)


def test_export_creates_missing_parent_directories(tmp_path):
    out = export_torchscript(_cv(), tmp_path / "nested" / "deeper" / "cv.pt")
    assert out.is_file()


# ── PLUMED deck ──────────────────────────────────────────────────────────
def _spec(**over):
    spec = {
        "model": "cv.pt",
        "species": {"SPECIES1": "1-256", "SPECIES2": "257-512"},
        "species_to_types": [47, 53],
        "temperature": 400.0,
        "sigma": 0.0123456,
    }
    spec.update(over)
    return spec


def test_height_is_kT_in_eV(tmp_path):
    text = write_plumed(_spec(), tmp_path / "plumed.dat").read_text()
    assert f"HEIGHT={KB_EV * 400.0:.4f}" in text
    assert "TEMP=400" in text


def test_deck_carries_the_required_directives(tmp_path):
    text = write_plumed(_spec(), tmp_path / "plumed.dat").read_text()
    for directive in ("UNITS LENGTH=A ENERGY=eV TIME=ps", "METATOMIC", "METAD",
                      "FILE=HILLS", "FLUSH", "PRINT", "SPECIES_TO_TYPES=47,53"):
        assert directive in text


def test_walls_are_emitted_symmetrically(tmp_path):
    text = write_plumed(_spec(walls={"at": 0.25, "kappa": 1500.0}),
                        tmp_path / "plumed.dat").read_text()
    assert "uwall: UPPER_WALLS" in text and "AT=+0.25" in text
    assert "lwall: LOWER_WALLS" in text and "AT=-0.25" in text
    assert "uwall.bias" in text and "lwall.bias" in text


def test_grid_is_only_written_when_asked(tmp_path):
    plain = write_plumed(_spec(), tmp_path / "a.dat").read_text()
    assert "GRID_MIN" not in plain
    gridded = write_plumed(_spec(grid=(-1.5, 2.25, 400)), tmp_path / "b.dat").read_text()
    assert "GRID_MIN=-1.5000 GRID_MAX=2.2500 GRID_BIN=400" in gridded


def test_missing_required_keys_are_named(tmp_path):
    with pytest.raises(KeyError, match="sigma"):
        write_plumed({"model": "cv.pt", "species": {}, "species_to_types": [13],
                      "temperature": 300.0}, tmp_path / "x.dat")


def test_grid_rule_brackets_the_cv_range_and_resolves_sigma():
    """Bounds must contain the corner extremes, and a hill spans >= 3 bins."""
    coef, par, box, sigma = (1.0, -1.0), (0.2, 0.3), (2.0, 3.0), 0.05
    gmin, gmax, gbin = grid_from_corners(coef, par, box, sigma)
    corners = [coef[0] * (x - par[0]) + coef[1] * (y - par[1])
               for x in (0.0, box[0]) for y in (0.0, box[1])]
    assert gmin <= min(corners) and gmax >= max(corners)
    assert gbin % 100 == 0
    assert (gmax - gmin) / gbin <= sigma / 3.0 + 1e-12


def test_grid_rule_rejects_a_nonpositive_sigma():
    with pytest.raises(ValueError, match="sigma"):
        grid_from_corners((1.0, 1.0), (0.0, 0.0), (1.0, 1.0), 0.0)


def test_metatomic_line_keeps_species_order():
    line = metatomic_line("s", "m.pt", {"SPECIES1": "1-10", "SPECIES2": "11-20"},
                          [47, 53], device="cuda")
    assert line.startswith("s: METATOMIC MODEL=m.pt SPECIES1=1-10 SPECIES2=11-20")
    assert line.endswith("SPECIES_TO_TYPES=47,53 DEVICE=cuda")


# ── well-tempered bias and the ASE calculator ────────────────────────────
def test_empty_bias_is_zero():
    from entrovamp.cv import WellTemperedMetaD
    m = WellTemperedMetaD(sigma=0.1, height0=0.05, bias_factor=10.0, kT=0.025)
    assert m.bias(0.3) == (0.0, 0.0)


def test_first_gaussian_has_the_full_height():
    from entrovamp.cv import WellTemperedMetaD
    m = WellTemperedMetaD(sigma=0.1, height0=0.05, bias_factor=10.0, kT=0.025)
    assert m.deposit(0.0) == pytest.approx(0.05)
    assert m.bias(0.0)[0] == pytest.approx(0.05)


def test_well_tempered_heights_decay_as_the_bias_fills_in():
    from entrovamp.cv import WellTemperedMetaD
    m = WellTemperedMetaD(sigma=0.1, height0=0.05, bias_factor=10.0, kT=0.025)
    heights = [m.deposit(0.0) for _ in range(6)]
    assert all(b < a for a, b in zip(heights, heights[1:]))


def test_bias_gradient_matches_finite_differences():
    from entrovamp.cv import WellTemperedMetaD
    m = WellTemperedMetaD(sigma=0.2, height0=0.1, bias_factor=5.0, kT=0.025)
    for s in (-0.3, 0.1, 0.45):
        m.deposit(s)
    s0, eps = 0.2, 1e-6
    _, dV = m.bias(s0)
    fd = (m.bias(s0 + eps)[0] - m.bias(s0 - eps)[0]) / (2 * eps)
    assert dV == pytest.approx(fd, rel=1e-5)


def test_bias_peaks_at_its_deposition_centre():
    from entrovamp.cv import WellTemperedMetaD
    m = WellTemperedMetaD(sigma=0.1, height0=0.05, bias_factor=10.0, kT=0.025)
    m.deposit(0.5)
    assert m.bias(0.5)[0] > m.bias(0.8)[0] > m.bias(1.5)[0]


def test_free_energy_is_the_scaled_negative_bias():
    from entrovamp.cv import WellTemperedMetaD
    import numpy as np
    m = WellTemperedMetaD(sigma=0.2, height0=0.1, bias_factor=5.0, kT=0.025)
    for s in (0.0, 0.3):
        m.deposit(s)
    grid = np.linspace(-1, 1, 41)
    F = m.fes(grid)
    V = np.array([m.bias(float(s))[0] for s in grid])
    expected = -(5.0 / 4.0) * V
    assert np.allclose(F, expected - expected.min())
    assert F.min() == pytest.approx(0.0)


def test_bias_factor_must_exceed_one():
    from entrovamp.cv import WellTemperedMetaD
    with pytest.raises(ValueError, match="bias_factor"):
        WellTemperedMetaD(sigma=0.1, height0=0.05, bias_factor=1.0, kT=0.025)


def test_torch_cv_fn_returns_the_value_and_its_position_gradient():
    """The gradient is what becomes the bias force, so its shape must match."""
    from entrovamp.cv import torch_cv_fn
    ase = pytest.importorskip("ase")
    cv = _cv()
    atoms = ase.Atoms("Al8", positions=(torch.rand(8, 3) * 8.0).numpy(),
                      cell=[8.0, 8.0, 8.0], pbc=True)
    s, grad = torch_cv_fn(cv)(atoms)
    assert isinstance(s, float)
    assert grad.shape == (8, 3)
    assert np.isfinite(grad).all()


# ── the path deck ────────────────────────────────────────────────────────
def _path_spec(**over):
    spec = {"species": {"SPECIES1": "1-8"}, "species_to_types": [13], "temperature": 300,
            "cvs": [{"label": "x", "model": "x.pt"}, {"label": "y", "model": "y.pt"}],
            "path": {"label": "sp", "coefficients": [0.5, -0.25], "parameters": [0.1, 2.0]},
            "perp": {"label": "sq", "coefficients": [0.25, 0.5]},
            "walls": {"half_width": 0.08, "kappa": 510.0}, "sigma": 0.002,
            "box": [4.0, 8.0]}
    spec.update(over)
    return spec


def test_the_path_deck_combines_two_cvs_walls_the_perpendicular_and_biases_the_path(tmp_path):
    from entrovamp.cv import write_plumed_path
    text = write_plumed_path(_path_spec(), tmp_path / "p.dat").read_text()
    active = [l for l in text.splitlines() if l and not l.startswith("#")]
    gmin, gmax, gbin = grid_from_corners((0.5, -0.25), (0.1, 2.0), (4.0, 8.0), 0.002)
    assert active == [
        "UNITS LENGTH=A ENERGY=eV TIME=ps",
        "x: METATOMIC MODEL=x.pt SPECIES1=1-8 SPECIES_TO_TYPES=13 DEVICE=cpu",
        "y: METATOMIC MODEL=y.pt SPECIES1=1-8 SPECIES_TO_TYPES=13 DEVICE=cpu",
        "sp: COMBINE ARG=x,y COEFFICIENTS=0.500000,-0.250000 PARAMETERS=0.100000,2.000000 "
        "POWERS=1,1 PERIODIC=NO",
        "sq: COMBINE ARG=x,y COEFFICIENTS=0.250000,0.500000 PARAMETERS=0.100000,2.000000 "
        "POWERS=1,1 PERIODIC=NO",
        "uwall: UPPER_WALLS ARG=sq AT=+0.08 KAPPA=510.0 EXP=2 EPS=1 OFFSET=0",
        "lwall: LOWER_WALLS ARG=sq AT=-0.08 KAPPA=510.0 EXP=2 EPS=1 OFFSET=0",
        f"metad: METAD ARG=sp PACE=25 HEIGHT={KB_EV * 300:.4f} SIGMA=0.0020000 "
        f"BIASFACTOR=100 TEMP=300 GRID_MIN={gmin:.4f} GRID_MAX={gmax:.4f} "
        f"GRID_BIN={gbin} FILE=HILLS",
        "FLUSH STRIDE=500",
        "PRINT ARG=x,y,sp,sq,metad.bias,uwall.bias,lwall.bias FILE=COLVAR STRIDE=100 "
        "FMT=%22.16f",
    ]
    # the grid brackets sp over the whole CV box: corners (0,8) and (4,0)
    assert gmin <= 0.5 * (0 - 0.1) - 0.25 * (8 - 2.0) and gmax >= 0.5 * (4 - 0.1) + 0.5


def test_the_path_deck_refuses_a_third_cv_and_a_bad_wall(tmp_path):
    from entrovamp.cv import write_plumed_path
    three = _path_spec(cvs=[{"label": c, "model": f"{c}.pt"} for c in "xyz"])
    with pytest.raises(ValueError, match="two"):
        write_plumed_path(three, tmp_path / "a.dat")
    with pytest.raises(ValueError, match="half_width"):
        write_plumed_path(_path_spec(walls={"half_width": "inf", "kappa": 1.0}),
                          tmp_path / "b.dat")
    with pytest.raises(KeyError, match="box"):
        spec = _path_spec()
        del spec["box"]
        write_plumed_path(spec, tmp_path / "c.dat")
    with pytest.raises(KeyError, match="temperature"):
        write_plumed_path(_path_spec(temperature=None), tmp_path / "d.dat")


@pytest.mark.parametrize("over,message", [
    ({"cvs": [{"label": "x"}, {"label": "y", "model": "y.pt"}]},
     "path spec: a cvs entry needs 'label' and 'model' (missing: ['model'])"),
    ({"path": {"coefficients": [0.5, -0.25], "parameters": [0.1, 2.0]}},
     "path spec: path needs 'label', 'coefficients' and 'parameters' (missing: ['label'])"),
    ({"perp": {"label": "sq", "coefficients": None}},
     "path spec: perp needs 'label' and 'coefficients' (missing: ['coefficients'])"),
    ({"walls": {"half_width": 0.08}},
     "path spec: walls needs 'half_width' and 'kappa' (missing: ['kappa'])"),
])
def test_the_path_deck_names_the_entry_that_lacks_a_key(tmp_path, over, message):
    from entrovamp._refusal import ConfigKeyError
    from entrovamp.cv import write_plumed_path
    with pytest.raises(ConfigKeyError) as exc:
        write_plumed_path(_path_spec(**over), tmp_path / "e.dat")
    assert str(exc.value) == message


def test_an_entry_that_is_not_a_mapping_is_refused(tmp_path):
    from entrovamp.cv import write_plumed
    spec = {"model": "cv.pt", "species": {"SPECIES1": "1-8"}, "species_to_types": [13],
            "temperature": 300, "sigma": 0.01, "walls": [0.1, 100.0]}
    with pytest.raises(ValueError, match="a walls entry must be a mapping with 'at' and "
                                         "'kappa', got"):
        write_plumed(spec, tmp_path / "f.dat")


def test_a_monitor_is_loaded_and_printed_but_not_biased(tmp_path):
    text = write_plumed(_spec(label="a", monitors=[{"label": "b", "model": "b.pt"}]),
                        tmp_path / "m.dat").read_text()
    assert "b: METATOMIC MODEL=b.pt" in text
    assert "METAD ARG=a " in text and "PRINT ARG=a,b,metad.bias " in text
