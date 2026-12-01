"""Metadynamics inside the MD engine's potential, on the floored-KL CVs of a :class:`FeatureHead`.

One ML-IAP model file (``pair_style mliap unified``) holds the potential, the CVs on its per-atom
features and the bias; per step: one forward, the CVs, the bias of a PLUMED-format deck, one autograd
call for potential and bias forces. This module is the part that does not need the potential's package
(:mod:`entrovamp.models.feature_mliap_mace` adds it). What a run needs and writes:

* ``MLES_DECK``: the deck, relative to the run folder; its METATOMIC lines only declare CV labels, each
  one of the model's. ``HILLS`` and ``COLVAR`` go to the run folder (an existing one is renamed
  ``bck.<N>.<name>``, as PLUMED does), flushed at the deck's FLUSH stride and at interpreter exit.
* ``MLES_DT_PS``: the MD timestep in ps, for the time column (the engine input checks it equals
  ``timestep``). ``MLES_HILLS_IN``: optional HILLS loaded before the first step (a test hook).
* The METAD step is the number of force calls of this model instance minus 1 (the setup call of ``run``
  is step 0), so exactly one ``run`` per instance: a call that repeats the previous configuration (same
  pair count, sum |r_ij|^2 and sum |r_ij|^4 within ``REPEAT_RTOL``) raises before anything is written.
* The bias is in the pair forces (so in the virial) and in COLVAR, not in the reported potential energy.
* One MPI rank only: the CV is a mean over all headed atoms.
"""
from __future__ import annotations

import atexit
import copy
import os
import sys
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from ..cv.deck import DeckError, parse_deck
from ..cv.floored_kl import floored_kl
from ..cv.metad import MetaD
from .feature_head import FeatureHead

#: the environment the model reads at its first call
DECK_ENV = "MLES_DECK"
DT_ENV = "MLES_DT_PS"
HILLS_IN_ENV = "MLES_HILLS_IN"
#: configuration-repeat guard: a fingerprint equal to the previous call's within this relative tolerance
REPEAT_RTOL = 1e-13


class FeatureFlooredKLCV(nn.Module):
    """``forward(features (..., N, F)) -> (..., n)`` float64: the n floored-KL CVs, each the mean over
    the N headed atoms of ``D_KL(softmax(head(x_i)) || q^eps)``; ``log q^eps`` is an (n, K) buffer, row i
    for ``labels[i]``. Holds a float64 copy of ``head``."""

    def __init__(self, head: FeatureHead, log_q_eps: torch.Tensor | Mapping[str, torch.Tensor],
                 labels: Sequence[str]):
        super().__init__()
        self.head = copy.deepcopy(head).to(torch.float64).eval()
        self.labels = tuple(str(x) for x in labels)
        if len(set(self.labels)) != len(self.labels) or not self.labels:
            raise ValueError(f"labels must be distinct and non-empty, got {self.labels}")
        if isinstance(log_q_eps, Mapping):
            missing = [x for x in self.labels if x not in log_q_eps]
            if missing:
                raise ValueError(f"log_q_eps has no entry for {missing}")
            log_q_eps = torch.stack([torch.as_tensor(log_q_eps[x], dtype=torch.float64)
                                     for x in self.labels])
        lqe = torch.as_tensor(log_q_eps, dtype=torch.float64)
        if lqe.shape != (len(self.labels), self.head.K) or not torch.isfinite(lqe).all():
            raise ValueError(f"log_q_eps must be finite ({len(self.labels)}, {self.head.K}), "
                             f"got {tuple(lqe.shape)}")
        self.register_buffer("log_q_eps", lqe.clone().to(self.head.mu.device))

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.to(torch.float64))

    def per_atom(self, x: torch.Tensor) -> torch.Tensor:
        """(..., N, F) -> (..., N, n) per-atom floored KL."""
        lg = self.logits(x)
        return torch.stack([floored_kl(lg, self.log_q_eps[i])
                            for i in range(len(self.labels))], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.per_atom(x).mean(dim=-2)


def _required_env(name: str, what: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} is not set: {what} (the biased ML-IAP model reads it "
                           f"at its first call; the launcher sets it)")
    return value


class BiasStack:
    """The float64 CV module and, built at the first force call, the bias engine of ``$MLES_DECK``.

    Only the CV module is pickled into the model file.
    """

    def __init__(self, cv: FeatureFlooredKLCV):
        if not isinstance(cv, FeatureFlooredKLCV):
            raise TypeError(f"cv must be a FeatureFlooredKLCV, got {type(cv).__name__}")
        self.cv = cv.to(torch.float64).eval()
        for p in self.cv.parameters():
            p.requires_grad_(False)
        self.metad: MetaD | None = None

    @property
    def labels(self) -> tuple:
        return self.cv.labels

    def __getstate__(self):
        state = dict(self.__dict__)
        state["metad"] = None             # open files / device buffers never go into the file
        return state

    def build(self, device: torch.device) -> MetaD:
        """The bias engine of ``$MLES_DECK`` on ``device``, writing to the cwd."""
        deck = _required_env(DECK_ENV, "the PLUMED-format deck of the run")
        dt = float(_required_env(DT_ENV, "the MD timestep in ps (the engine's `timestep`)"))
        spec = parse_deck(deck)
        bad = [x for x in spec.inputs if x not in self.labels]
        if bad:
            raise DeckError(f"{deck}: METATOMIC input(s) {bad} are not model CVs {self.labels}")
        hills_in = os.environ.get(HILLS_IN_ENV) or None
        self.cv = self.cv.to(device)
        self.metad = MetaD(spec, dt_ps=dt, workdir=".", hills_in=hills_in, device=device)
        print(f"biased ML-IAP model: deck {os.path.abspath(deck)}, dt_ps {dt}, hills_in "
              f"{os.path.abspath(hills_in) if hills_in else 'none'}", file=sys.stderr,
              flush=True)
        atexit.register(self.close)       # no end-of-run hook: flush at interpreter exit
        return self.metad

    def values(self, features: torch.Tensor) -> dict:
        """Headed-atom features (N, F) -> the deck's float64 values (CVs, COMBINEs, biases), with graph."""
        s = self.cv(features.to(torch.float64))
        return self.metad.values({n: s[i] for i, n in enumerate(self.labels)})

    def close(self) -> None:
        if self.metad is not None:
            self.metad.close()


class FeatureBiasMixin:
    """The force call of a biased ML-IAP unified model, mixed into MACE's ``LAMMPS_MLIAP_MACE``.

    :meth:`_adopt` takes over a built base model's state instead of re-running its constructor.
    """

    def _adopt(self, base, bias: BiasStack | None, feature_cols: torch.Tensor,
               symbol: str) -> None:
        if bias is not None and not isinstance(bias, BiasStack):
            raise TypeError(f"bias must be a BiasStack or None, got {type(bias).__name__}")
        self.__dict__.update(base.__dict__)
        self.initialized = False
        self.step = 0
        self.bias = bias
        self._ncalls = 0
        self._n_headed = None
        self._last_fp = None
        self.feature_cols = torch.as_tensor(feature_cols, dtype=torch.long).cpu()
        if symbol not in self.element_types:
            raise ValueError(f"headed element {symbol!r} is not one of the potential's "
                             f"{self.element_types}")
        self.symbol = symbol
        self.head_index = self.element_types.index(symbol)

    def compute_forces(self, data):
        natoms = data.nlocal
        nghosts = data.ntotal - natoms
        species = torch.as_tensor(data.elems, dtype=torch.int64)

        if not self.initialized:
            # the pickled config holds the env of BUILD time: re-read it at run time
            self.config = type(self.config)()
            self._initialize_device(data)
        self.step += 1
        self._ncalls += 1
        self._manage_profiling()

        if natoms == 0 or data.npairs <= 1:
            if self.bias is not None:
                raise RuntimeError(f"biased model needs every atom local (nlocal={natoms}, "
                                   f"npairs={data.npairs}): single MPI rank only")
            return

        batch = self._prepare_batch(data, natoms, nghosts, species)
        fp = None
        if self.bias is not None:
            rij = torch.as_tensor(data.rij)
            r2 = (rij.to(torch.float64) ** 2).sum(-1)
            fp = torch.stack((r2.sum(), (r2 * r2).sum()))

        wrapper = self.model
        batch["head"] = wrapper.head
        batch["total_charge"] = wrapper.total_charge
        batch["total_spin"] = wrapper.total_spin
        out = wrapper.model(
            batch,
            training=False,
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
            compute_displacement=False,
            compute_edge_forces=False,
            lammps_mliap=True,
        )
        node_feats = out["node_feats"]
        assert node_feats.shape[0] == natoms, (node_feats.shape, natoms)

        energy = out["interaction_energy"].sum()
        values = None
        if self.bias is not None:
            values = self._bias_values(node_feats, species[:natoms])
            energy = energy + self.bias.metad.total_bias(values).to(energy.dtype)

        vectors = batch["vectors"]              # requires_grad set by prepare_graph
        (grad,) = torch.autograd.grad(energy, vectors, allow_unused=True)
        pair_forces = torch.zeros_like(vectors) if grad is None else grad
        if torch.device(self.device).type != "cpu":
            torch.cuda.synchronize()

        if values is not None:
            self._check_not_repeated(int(data.npairs), *fp.tolist())
        self._update_lammps_data(data, out["node_energy"], pair_forces, natoms)
        if values is not None:
            self.bias.metad.update(self._ncalls - 1, values)

    def _check_not_repeated(self, npairs: int, s2: float, s4: float) -> None:
        last, self._last_fp = self._last_fp, (npairs, s2, s4)
        if (last is not None and last[0] == npairs
                and abs(s2 - last[1]) <= REPEAT_RTOL * abs(s2)
                and abs(s4 - last[2]) <= REPEAT_RTOL * abs(s4)):
            raise RuntimeError(
                f"biased ML-IAP model: call {self._ncalls} re-evaluates the configuration "
                f"of call {self._ncalls - 1} (npairs {npairs}, sum|r_ij|^2 {s2:.12e}, "
                f"sum|r_ij|^4 {s4:.12e}): a second `run` / `run 0` on the same biased "
                "model instance would shift the METAD step counter. Use exactly one `run` "
                "per biased model instance.")

    def _bias_values(self, node_feats: torch.Tensor, elems_local: torch.Tensor) -> dict:
        if self.bias.metad is None:
            self.bias.build(node_feats.device)
        headed = elems_local.to(node_feats.device) == self.head_index
        cols = self.feature_cols.to(node_feats.device)
        x = node_feats[headed][:, cols]
        if self._n_headed is None:
            self._n_headed = x.shape[0]
        elif x.shape[0] != self._n_headed:
            raise RuntimeError(f"local {self.symbol} count changed {self._n_headed} -> "
                               f"{x.shape[0]}: the biased model needs all atoms on one "
                               "MPI rank")
        return self.bias.values(x)
