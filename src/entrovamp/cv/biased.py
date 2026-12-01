"""Biased MD on a torch collective variable without PLUMED: an ASE :class:`BiasedCalculator`.

It takes any ``cv_fn(atoms) -> (s, dS/dR)``; :func:`torch_cv_fn` builds one from a CV module. For short
runs and tests; production runs go through PLUMED.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


class WellTemperedMetaD:
    """History-dependent Gaussian bias on a scalar CV.

        V(s) = sum_k h_k exp(-(s - s_k)^2 / 2 sigma^2)

    with well-tempered height scaling ``h_k = h0 exp(-V(s_k) / (k_B dT))`` where
    ``k_B dT = (gamma - 1) kT``. As V grows the deposited heights shrink, so V
    converges and the free energy is recovered as
    ``F(s) = -(gamma / (gamma - 1)) V(s) + const``.
    """

    def __init__(self, sigma: float, height0: float, bias_factor: float, kT: float):
        if bias_factor <= 1.0:
            raise ValueError(f"bias_factor (gamma) must be > 1, got {bias_factor}")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.sigma = float(sigma)
        self.h0 = float(height0)
        self.gamma = float(bias_factor)
        self.kT = float(kT)
        self.centers: list[float] = []
        self.heights: list[float] = []

    def bias(self, s: float) -> tuple[float, float]:
        """``(V(s), dV/ds)`` from every deposited Gaussian."""
        if not self.centers:
            return 0.0, 0.0
        c = np.asarray(self.centers)
        h = np.asarray(self.heights)
        d = float(s) - c
        e = np.exp(-0.5 * (d / self.sigma) ** 2)
        return float(np.dot(h, e)), float(np.dot(h, e * (-d / self.sigma ** 2)))

    def deposit(self, s: float) -> float:
        """Deposit a well-tempered Gaussian at ``s``; return its height."""
        V, _ = self.bias(s)
        h = self.h0 * np.exp(-V / (self.kT * (self.gamma - 1.0)))
        self.centers.append(float(s))
        self.heights.append(float(h))
        return float(h)

    def fes(self, s_grid: np.ndarray) -> np.ndarray:
        """Reconstructed free energy on ``s_grid``, shifted to a minimum of 0."""
        V = np.array([self.bias(float(s))[0] for s in s_grid])
        F = -(self.gamma / (self.gamma - 1.0)) * V
        return F - F.min()


def torch_cv_fn(cv: torch.nn.Module, device: str = "cpu") -> Callable:
    """Wrap a ``(positions (N,3) f64, cell (3,3) f64) -> 0-d`` CV as ``cv_fn(atoms) -> (s, dS/dR)``."""
    def cv_fn(atoms):
        pos = torch.tensor(np.asarray(atoms.get_positions()), dtype=torch.float64,
                           device=device, requires_grad=True)
        box = torch.tensor(np.asarray(atoms.get_cell()), dtype=torch.float64,
                           device=device)
        s = cv(pos, box)
        (grad,) = torch.autograd.grad(s, pos)
        return float(s.detach()), grad.detach().cpu().numpy()

    return cv_fn


def _calculator_base():
    try:
        from ase.calculators.calculator import Calculator, all_changes
    except ImportError as exc:                       # pragma: no cover - env dependent
        raise ImportError("ase is required for BiasedCalculator") from exc
    return Calculator, all_changes


class BiasedCalculator:
    """ASE calculator adding a metadynamics bias (a Gaussian every ``pace`` steps) to a base potential.

    Needs ase; the class is built on first use, so importing :mod:`entrovamp.cv` does not.
    """

    def __new__(cls, *args, **kwargs):
        Calculator, all_changes = _calculator_base()

        class _BiasedCalculator(Calculator):
            implemented_properties = ["energy", "forces", "stress"]

            def __init__(self, base_calc, cv_fn, metad, pace=500, **kw):
                super().__init__(**kw)
                self.base = base_calc
                self.cv_fn = cv_fn
                self.metad = metad
                self.pace = int(pace)
                self.nsteps = 0
                self.colvar: list[tuple[int, float, float]] = []

            def calculate(self, atoms=None, properties=("energy", "forces"),
                          system_changes=all_changes):
                Calculator.calculate(self, atoms, properties, system_changes)
                # one base evaluation for energy, forces and stress: a barostat's get_stress() reuses it
                try:
                    self.base.calculate(atoms, ["energy", "forces", "stress"],
                                        system_changes)
                    base_stress = self.base.results.get("stress")
                except Exception:
                    self.base.calculate(atoms, ["energy", "forces"], system_changes)
                    base_stress = None
                e0 = self.base.results["energy"]
                f0 = self.base.results["forces"]
                s, dsdx = self.cv_fn(atoms)

                if "positions" in system_changes:
                    self.nsteps += 1
                    if self.nsteps % self.pace == 0:
                        self.metad.deposit(s)

                V, dV = self.metad.bias(s)
                self.results["energy"] = float(e0 + V)
                self.results["forces"] = f0 - dV * dsdx      # -(dV/ds)(dS/dR)
                if base_stress is not None:
                    # the base virial only: the CV's cell dependence is neglected
                    self.results["stress"] = base_stress
                self.colvar.append((self.nsteps, float(s), float(V)))

        return _BiasedCalculator(*args, **kwargs)
