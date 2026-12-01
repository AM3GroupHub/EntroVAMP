"""The latent CV's in-model ML-IAP file (``entrovamp.models.feature_mliap``), which
``scripts/build_feature_mliap.py`` builds from ``experiments/es_agi/configs/mliap_latent.yaml``.

Bare clone: a tiny synthetic potential (pair features, float64; no foundation file, no
mace) carries the ported force call, and the CVs, the bias energy and the bias's pair
forces are checked against an independent numpy formula (its floored reference computed
from the definition, PLUMED's kernel constants written out from PLUMED's source, no
constant or function of the package) and central finite differences; the step counter,
the hills, the repeat guard, the pickle and the refusals against the source's rules.
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from entrovamp.cv.deck import DeckError
from entrovamp.cv.floored_kl import build_log_q_eps
from entrovamp.models.feature_head import FeatureHead
from entrovamp.models.feature_mliap import (BiasStack, FeatureBiasMixin,
                                            FeatureFlooredKLCV)

# PLUMED 2.10's constants, written out from its source, NOT read from the package:
# k_B in eV/K = tools/Tools.h kBoltzmann (0.0083144621 kJ/mol/K) over tools/Units.cpp's
# eV (96.48530749925792 kJ/mol); the stretched-Gaussian kernel of tools/... (METAD's
# default kernel): a hill is h (A exp(-dp2) + B) for dp2 = (ds/SIGMA)^2 / 2 < 6.25 and 0
# beyond, with A = 1 / (1 - exp(-6.25)) and B = -exp(-6.25) / (1 - exp(-6.25)), so that
# the kernel reaches 0 at the cut.
P_KB_EV = 0.0083144621 / 96.48530749925792
P_DP2_CUT = 6.25
P_A = 1.0 / (1.0 - math.exp(-P_DP2_CUT))
P_B = -math.exp(-P_DP2_CUT) / (1.0 - math.exp(-P_DP2_CUT))

CENTRES = np.array([1.0, 1.5, 2.0, 2.5])
WIDTH = 0.3
RC = 3.0
SYMBOLS = ["Ag", "I"]


def _radial(r):
    """(E, M) features of pair length r: Gaussians times a smooth cutoff."""
    fc = 0.5 * (np.cos(np.pi * r / RC) + 1.0)
    return np.exp(-((r[:, None] - CENTRES) ** 2) / WIDTH) * fc[:, None]


class TinyConfig:
    """The stock config's role: re-read at the first call."""
    def __init__(self):
        self.debug_profile = False


class TinyInner(torch.nn.Module):
    """A synthetic potential with the LAMMPS-branch interface of MACE's model:
    per-atom features = sum over the atom's pairs of radial Gaussians x the sender's
    element, a fixed linear + tanh energy. Float64."""

    def __init__(self, n_species):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.w = torch.randn(len(CENTRES) * n_species, generator=g, dtype=torch.float64)

    def forward(self, batch, **kw):
        assert kw["lammps_mliap"] and not kw["compute_edge_forces"]
        v = batch["vectors"].requires_grad_(True)
        n = batch["natoms"][0]
        r = torch.linalg.vector_norm(v, dim=1)
        fc = 0.5 * (torch.cos(math.pi * r / RC) + 1.0)
        phi = torch.exp(-((r[:, None] - torch.as_tensor(CENTRES)) ** 2) / WIDTH) * fc[:, None]
        snd, rcv = batch["edge_index"]
        attrs = batch["node_attrs"][snd]
        e = (phi[:, :, None] * attrs[:, None, :]).reshape(len(r), -1)
        feats = torch.zeros(n, e.shape[1], dtype=v.dtype).index_add(0, rcv, e)
        node_e = torch.tanh(feats @ self.w)
        return {"node_feats": feats, "interaction_energy": node_e, "node_energy": node_e}


class TinyWrapper(torch.nn.Module):
    def __init__(self, n_species):
        super().__init__()
        self.model = TinyInner(n_species)
        self.register_buffer("head", torch.tensor([0]))
        self.register_buffer("total_charge", torch.tensor([0.0]))
        self.register_buffer("total_spin", torch.tensor([1.0]))


class TinyBase:
    """The stock ML-IAP class's pieces the mixin uses, as MACE writes them."""

    def __init__(self):
        self.config = TinyConfig()
        self.model = TinyWrapper(len(SYMBOLS))
        self.element_types = list(SYMBOLS)
        self.num_species = len(SYMBOLS)
        self.dtype = torch.float64
        self.device = "cpu"
        self.initialized = False
        self.step = 0

    def _initialize_device(self, data):
        self.device = torch.device("cpu")
        self.initialized = True

    def _manage_profiling(self):
        pass

    def _prepare_batch(self, data, natoms, nghosts, species):
        return {"vectors": torch.as_tensor(data.rij).to(self.dtype),
                "node_attrs": torch.nn.functional.one_hot(
                    species, num_classes=self.num_species).to(self.dtype),
                "edge_index": torch.stack([torch.as_tensor(data.pair_j, dtype=torch.int64),
                                           torch.as_tensor(data.pair_i, dtype=torch.int64)]),
                "batch": torch.zeros(natoms, dtype=torch.int64),
                "lammps_class": data, "natoms": (natoms, nghosts)}

    def _update_lammps_data(self, data, atom_energies, pair_forces, natoms):
        e = atom_energies[:natoms].detach()
        np.copyto(data.eatoms, e.numpy())
        data.energy = e.sum().item()
        data.pair_forces = pair_forces.detach().numpy().copy()

    def compute_forces(self, data):           # the stock call, overridden by the mixin
        raise AssertionError("the mixin's compute_forces must win")


class TinyBiased(FeatureBiasMixin, TinyBase):
    def __init__(self, base, bias, symbol="Ag"):
        self._adopt(base, bias, torch.arange(len(CENTRES) * len(SYMBOLS)), symbol)


class Data:
    """One rank, no ghosts: every pair of the cluster within RC."""

    def __init__(self, pos, species):
        n = len(pos)
        i, j = np.where((np.linalg.norm(pos[None] - pos[:, None], axis=-1) < RC)
                        & ~np.eye(n, dtype=bool))
        self.nlocal = self.ntotal = n
        self.pair_i, self.pair_j = i.astype(np.int32), j.astype(np.int32)
        self.npairs = len(i)
        self.rij = pos[j] - pos[i]
        self.elems = species.astype(np.int32)
        self.eatoms = np.zeros(n)
        self.energy = None


def _cluster(seed=0, n=8):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, 3.2, size=(n, 3))
    species = np.array([0, 1] * (n // 2))
    return pos, species


def _head():
    torch.manual_seed(7)
    h = FeatureHead(torch.rand(8) * 0.2, torch.rand(8) * 0.5 + 0.1, K=4, hidden=(5,))
    return h.eval()


Q_REF = np.array([0.4, 0.3, 0.2, 0.1])
#: label -> (reference states, eps)
FLOORS = {"s_a": ([0, 1], 0.05), "s_b": ([2, 3], 0.02)}


def _log_q():
    """The package's floored references (what the model is built with)."""
    q = torch.as_tensor(Q_REF, dtype=torch.float64)
    return {k: build_log_q_eps(q, torch.tensor(ref), eps) for k, (ref, eps) in FLOORS.items()}


def _numpy_log_q_eps(ref, eps):
    """log q^eps from its definition: every state outside the reference block floored at
    eps, the reference block q_ref renormalised to carry the rest, 1 - n_complement eps."""
    k = len(Q_REF)
    comp = [s for s in range(k) if s not in ref]
    q = np.empty(k)
    q[comp] = eps
    q[ref] = Q_REF[ref] / Q_REF[ref].sum() * (1.0 - len(comp) * eps)
    return np.log(q)


DECK = """UNITS LENGTH=A ENERGY=eV TIME=ps
s_a: METATOMIC MODEL=IN_MODEL_NOT_A_FILE SPECIES1=1-4
s_b: METATOMIC MODEL=IN_MODEL_NOT_A_FILE SPECIES1=1-4
s_p: COMBINE ARG=s_a,s_b COEFFICIENTS=0.7,-0.3 PARAMETERS=0.1,0.2 POWERS=1,1 PERIODIC=NO
uw: UPPER_WALLS ARG=s_p AT={at} KAPPA=50.0 EXP=2 EPS=1 OFFSET=0
metad: METAD ARG=s_p PACE=2 HEIGHT=0.05 SIGMA=0.02 BIASFACTOR=10 TEMP=300 FILE=HILLS
PRINT ARG=s_a,s_b,s_p,metad.bias,uw.bias FILE=COLVAR STRIDE=1 FMT=%.17e
"""


def _model():
    return TinyBiased(TinyBase(), BiasStack(FeatureFlooredKLCV(_head(), _log_q(), ["s_a", "s_b"])))


def _numpy_bias(rij, pair_i, pair_j, species, head, hills, at):
    """The independent formula: features, head, floored KL, COMBINE, wall, hills."""
    phi = _radial(np.linalg.norm(rij, axis=1))
    attrs = np.eye(len(SYMBOLS))[species[pair_j]]
    e = (phi[:, :, None] * attrs[:, None, :]).reshape(len(rij), -1)
    x = np.zeros((len(species), e.shape[1]))
    np.add.at(x, pair_i, e)
    x = x[species == 0]                                   # the headed element, Ag
    sd = head.state_dict()
    z = (x - sd["mu"].double().numpy()) / np.maximum(sd["sd"].double().numpy(), head.sd_floor)
    a = z @ sd["body.0.weight"].double().numpy().T + sd["body.0.bias"].double().numpy()
    a = a / (1.0 + np.exp(-a))
    lg = a @ sd["linear.weight"].double().numpy().T + sd["linear.bias"].double().numpy()
    lp = lg - lg.max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    s = {k: float(np.mean((np.exp(lp) * (lp - _numpy_log_q_eps(ref, eps))).sum(-1)))
         for k, (ref, eps) in FLOORS.items()}
    sp = 0.7 * (s["s_a"] - 0.1) - 0.3 * (s["s_b"] - 0.2)
    wall = 50.0 * max(sp - at, 0.0) ** 2
    c, h = hills
    dp2 = 0.5 * ((sp - c) / 0.02) ** 2
    vb = float(np.sum(np.where(dp2 < P_DP2_CUT, h * (P_A * np.exp(-dp2) + P_B), 0.0)))
    return s, sp, vb, wall


def _write_hills(path, centres, heights, bf=10.0):
    with open(path, "w") as f:
        f.write("#! FIELDS time s_p sigma_s_p height biasf\n#! SET multivariate false\n"
                "#! SET kerneltype stretched-gaussian\n")
        for k, (c, h) in enumerate(zip(centres, heights)):
            f.write("%23.16g%23.16g%23.16g%23.16g%23.16g\n"
                    % (0.002 * (k + 1), c, 0.02, h * bf / (bf - 1.0), bf))


def _run_dir(tmp_path, monkeypatch, at, hills=None):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "deck.dat").write_text(DECK.format(at=at))
    monkeypatch.setenv("MLES_DECK", "deck.dat")
    monkeypatch.setenv("MLES_DT_PS", "0.001")
    monkeypatch.delenv("MLES_HILLS_IN", raising=False)
    if hills is not None:
        _write_hills(tmp_path / "HILLS_IN", *hills)
        monkeypatch.setenv("MLES_HILLS_IN", "HILLS_IN")


def _colvar(path):
    rows = [[float(v) for v in ln.split()] for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    return np.array(rows)


@pytest.mark.parametrize("wall_on", [False, True])
def test_committed_the_cvs_the_bias_and_its_pair_forces_equal_an_independent_formula(
        tmp_path, monkeypatch, wall_on):
    pos, species = _cluster()
    data = Data(pos, species)
    head = _head()
    # where s_p sits on this frame decides where the hills and the wall go
    s, sp, _, _ = _numpy_bias(data.rij, data.pair_i, data.pair_j, species, head,
                              (np.zeros(0), np.zeros(0)), 1e9)
    # one hill beyond the cut (dp2 > 6.25), one inside the last quarter-unit before it
    # (0.0699 / 0.02 = 3.495 sigma: dp2 = 6.108), the rest well inside
    centres = sp + np.array([-0.03, -0.01, 0.0, 0.015, 0.0699, 0.2])
    heights = np.array([0.04, 0.03, 0.05, 0.02, 0.05, 0.05])
    dp2 = 0.5 * ((sp - centres) / 0.02) ** 2
    assert np.sum((dp2 >= 6.0) & (dp2 < 6.25)) == 1 and np.sum(dp2 >= 6.25) == 1
    at = sp - 0.01 if wall_on else sp + 1.0
    _run_dir(tmp_path, monkeypatch, at, (centres, heights))

    m = _model()
    m.compute_forces(data)
    m.bias.close()
    row = _colvar("COLVAR")[0]
    s_np, sp_np, vb_np, wall_np = _numpy_bias(data.rij, data.pair_i, data.pair_j, species,
                                              head, (centres, heights), at)
    assert row[1] == pytest.approx(s_np["s_a"], rel=1e-12, abs=1e-14)
    assert row[2] == pytest.approx(s_np["s_b"], rel=1e-12, abs=1e-14)
    assert row[3] == pytest.approx(sp_np, rel=1e-12, abs=1e-14)
    assert row[4] == pytest.approx(vb_np, rel=1e-12) and vb_np > 0
    assert row[5] == pytest.approx(wall_np, rel=1e-12, abs=1e-15)
    assert (wall_np > 0) == wall_on

    # the bias is not in the energy LAMMPS gets; it is in the pair forces
    biased_f, biased_e = data.pair_forces.copy(), data.energy
    plain = TinyBiased(TinyBase(), None)
    d0 = Data(pos, species)
    plain.compute_forces(d0)
    assert biased_e == d0.energy
    bias_f = biased_f - d0.pair_forces

    # dV/dr_ij by central differences of the numpy formula, every pair, every component
    h = 1e-6
    fd = np.zeros_like(data.rij)
    for k in range(len(data.rij)):
        for c in range(3):
            vals = []
            for sgn in (1, -1):
                r = data.rij.copy()
                r[k, c] += sgn * h
                _, _, vb, w = _numpy_bias(r, data.pair_i, data.pair_j, species, head,
                                          (centres, heights), at)
                vals.append(vb + w)
            fd[k, c] = (vals[0] - vals[1]) / (2 * h)
    scale = np.abs(fd).max()
    assert scale > 1e-3
    np.testing.assert_allclose(bias_f, fd, atol=1e-6 * scale, rtol=0)


def test_committed_steps_hills_and_the_repeat_guard_follow_the_source(tmp_path, monkeypatch):
    """One force call per step: step 0 is the setup call, no hill on it; then a hill at
    every PACE-th step, tempered by the bias before it; COLVAR time = step x MLES_DT_PS;
    the same configuration twice in a row is refused before anything is written."""
    pos, species = _cluster(1)
    _run_dir(tmp_path, monkeypatch, at=1e3)
    m = _model()
    rng = np.random.default_rng(5)
    for _ in range(5):
        pos = pos + rng.normal(scale=0.01, size=pos.shape)
        m.compute_forces(Data(pos, species))
    with pytest.raises(RuntimeError, match="re-evaluates the configuration"):
        m.compute_forces(Data(pos, species))
    m.bias.close()
    cv = _colvar("COLVAR")
    np.testing.assert_array_equal(cv[:, 0], [0.0, 0.001, 0.002, 0.003, 0.004])
    hills = _colvar("HILLS")
    np.testing.assert_array_equal(hills[:, 0], [0.002, 0.004])   # PACE 2, none at step 0
    # centre = s_p printed (HILLS %23.16g, COLVAR %.17e: two printings of one double)
    np.testing.assert_allclose(hills[:, 1], cv[[2, 4], 3], rtol=1e-15)
    kbt = P_KB_EV * 300.0
    h1 = 0.05
    dp2 = 0.5 * ((cv[4, 3] - hills[0, 1]) / 0.02) ** 2
    v_before = h1 * (P_A * math.exp(-dp2) + P_B) if dp2 < P_DP2_CUT else 0.0
    assert cv[4, 4] == pytest.approx(v_before, rel=1e-12, abs=1e-15)
    h2 = 0.05 * math.exp(-v_before / (kbt * 9.0))
    np.testing.assert_allclose(hills[:, 3] * 9.0 / 10.0, [h1, h2], rtol=2e-15)


def test_committed_the_file_carries_the_cvs_never_the_engine(tmp_path, monkeypatch):
    """torch.save / torch.load, as the engine loads the file: the bias engine (open
    files) is not pickled, a fresh load computes the same, and the CV module is float64
    with no trainable parameter."""
    pos, species = _cluster(2)
    _run_dir(tmp_path, monkeypatch, at=1e3)
    m = _model()
    buf = io.BytesIO()
    torch.save(m, buf)
    m.compute_forces(Data(pos, species))
    assert m.bias.metad is not None
    buf2 = io.BytesIO()
    torch.save(m, buf2)
    m.bias.close()
    buf2.seek(0)
    again = torch.load(buf2, weights_only=False)
    assert again.bias.metad is None and again.bias.labels == ("s_a", "s_b")
    assert all(p.dtype == torch.float64 and not p.requires_grad
               for p in again.bias.cv.parameters())
    first = _colvar("COLVAR")[0]
    (tmp_path / "b").mkdir()
    monkeypatch.chdir(tmp_path / "b")
    (tmp_path / "b" / "deck.dat").write_text(DECK.format(at=1e3))
    buf.seek(0)
    fresh = torch.load(buf, weights_only=False)
    fresh.compute_forces(Data(pos, species))
    fresh.bias.close()
    np.testing.assert_array_equal(_colvar("COLVAR")[0], first)


def test_committed_refusals(tmp_path, monkeypatch):
    pos, species = _cluster(3)
    # a deck label the model does not compute
    _run_dir(tmp_path, monkeypatch, at=1e3)
    (tmp_path / "deck.dat").write_text(DECK.format(at=1e3).replace(
        "s_p: COMBINE", "s_x: METATOMIC MODEL=IN_MODEL_NOT_A_FILE\ns_p: COMBINE"))
    with pytest.raises(DeckError, match="s_x"):
        _model().compute_forces(Data(pos, species))
    # no timestep, no deck: refused at the first call, before a file is written
    (tmp_path / "deck.dat").write_text(DECK.format(at=1e3))
    for var in ("MLES_DT_PS", "MLES_DECK"):
        monkeypatch.setenv("MLES_DECK", "deck.dat")
        monkeypatch.setenv("MLES_DT_PS", "0.001")
        monkeypatch.delenv(var)
        (tmp_path / "COLVAR").unlink(missing_ok=True)
        with pytest.raises(RuntimeError, match=var):
            _model().compute_forces(Data(pos, species))
        assert not (tmp_path / "COLVAR").exists()
    # the headed element must be one of the potential's
    with pytest.raises(ValueError, match="Xe"):
        TinyBiased(TinyBase(), None, symbol="Xe")
    # the references must match the head and the labels
    with pytest.raises(ValueError, match="log_q_eps"):
        FeatureFlooredKLCV(_head(), torch.zeros(3, 4), ["s_a", "s_b"])


def test_committed_the_cv_module_is_the_mean_of_the_per_atom_floored_kl():
    head, lq = _head(), _log_q()
    cv = FeatureFlooredKLCV(head, lq, ["s_a", "s_b"])
    x = torch.randn(2, 6, 8, dtype=torch.float32)
    per = cv.per_atom(x)
    assert per.shape == (2, 6, 2) and per.dtype == torch.float64
    torch.testing.assert_close(cv(x), per.mean(-2), rtol=0, atol=0)
    # the caller's head is untouched (float32), the module's copy is float64
    assert head.linear.weight.dtype == torch.float32
    assert cv.head.linear.weight.dtype == torch.float64

