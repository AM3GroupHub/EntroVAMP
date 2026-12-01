"""PLUMED-equivalent well-tempered metadynamics (:class:`MetaD`): COMBINE, walls, METAD and PRINT of a deck.

Use it where a result must equal PLUMED 2.10's (a replay of a run's records, a CV PLUMED cannot see);
:mod:`entrovamp.cv.biased` is the simple in-process engine. Per MD step: ``vals = md.values(cv)``, add
``md.total_bias(vals)`` to the energy, then exactly one ``md.update(step, vals)`` (consecutive steps).
PLUMED's conventions: no hill on the first ``update()``, then one at every step % PACE == 0; COLVAR's bias
is the one before that step's deposit; HILLS stores ``h BIASFACTOR / (BIASFACTOR - 1)``; the stretched
Gaussian is cut at ``dp2 >= 6.25``; k_B is PLUMED's (:data:`PLUMED_KB_EV`); existing outputs are renamed
``bck.<N>.<name>``. ``GRID_*`` is ignored: the hills are summed directly in float64.
"""
from __future__ import annotations

import math
import os
import weakref
from collections.abc import Mapping

import numpy as np
import torch

from .deck import DeckSpec

#: PLUMED 2.10's k_B in eV/K: tools/Tools.h kBoltzmann (kJ/mol/K) over tools/Units.cpp's
#: eV (kJ/mol), = 8.617334924349956e-05; not the package's KB_EV.
PLUMED_KB_EV = 0.0083144621 / 96.48530749925792
#: PLUMED evaluates a hill only where dp2 < 6.25 (ds < 3.54 SIGMA); A exp(-dp2) + B reaches 0 there.
DP2_CUTOFF = 6.25
STRETCH_A = 1.00193418799744762399     # 1/(1-exp(-6.25)),  PLUMED dp2cutoffA
STRETCH_B = -.00193418799744762399     # -exp(-6.25)/(1-exp(-6.25)),  PLUMED dp2cutoffB


def _close_all(handles):
    for fh in handles:
        if fh is not None and not fh.closed:
            fh.flush()
            fh.close()


def read_hills(path: str | os.PathLike):
    """``(time, center, sigma, height_deposited, biasf)`` of a one-CV, well-tempered PLUMED HILLS file.

    ``height_deposited`` is the stored height times ``(biasf - 1)/biasf``, the height the bias sums.
    """
    rows, fields = [], None
    with open(path) as f:
        for n, ln in enumerate(f, 1):
            if ln.startswith("#! FIELDS"):
                fl = ln.split()[2:]
                if (len(fl) != 5 or fl[0] != "time" or fl[2] != f"sigma_{fl[1]}"
                        or fl[3:] != ["height", "biasf"]):
                    raise ValueError(f"{path}:{n}: not a one-CV well-tempered HILLS "
                                     f"header: {ln.strip()!r}")
                if fields is not None and fl != fields:
                    raise ValueError(f"{path}:{n}: FIELDS changed from {fields} to {fl}")
                fields = fl
            elif ln.strip() and not ln.startswith("#"):
                if fields is None:
                    raise ValueError(f"{path}:{n}: a hill before the '#! FIELDS' header")
                v = ln.split()
                if len(v) != 5:
                    raise ValueError(f"{path}:{n}: {len(v)} columns, not 5")
                rows.append([float(x) for x in v])
    a = np.array(rows, dtype=np.float64).reshape(-1, 5)
    bf = a[:, 4]
    if np.any(bf <= 1.0):
        raise ValueError(f"{path}: biasf <= 1 (not well-tempered)")
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3] * (bf - 1.0) / bf, bf


class MetaD:
    """The bias of a parsed deck (:func:`entrovamp.cv.deck.parse_deck`), step by step."""

    def __init__(self, spec: DeckSpec, dt_ps: float, workdir: str | None = None,
                 hills_in: str | None = None, device: str | torch.device = "cpu"):
        self.spec = spec
        self.dt = float(dt_ps)
        self.device = torch.device(device)
        m = spec.metad
        self._half_inv_s2 = 0.5 / (m.sigma * m.sigma)
        self._bf = m.biasfactor
        self._kbt = PLUMED_KB_EV * m.temp
        self._bias_name = f"{m.label}.bias"
        self._walls = [(w, f"{w.label}.bias") for w in spec.walls]
        self._flush = spec.flush_stride
        self._first = True
        self._last_step: int | None = None

        cap = 1024
        self._c = torch.zeros(cap, dtype=torch.float64, device=self.device)
        self._h = torch.zeros(cap, dtype=torch.float64, device=self.device)
        self.n_hills = 0

        if hills_in is not None:
            _, c, s, h, _ = read_hills(hills_in)
            if len(s) and not np.allclose(s, m.sigma, rtol=1e-12, atol=0):
                raise ValueError(f"{hills_in}: SIGMA column differs from the deck ({m.sigma})")
            self._append(torch.as_tensor(c, dtype=torch.float64),
                         torch.as_tensor(h, dtype=torch.float64))
        self._hills = self._colvar = None
        if workdir is not None:
            hills_path = os.path.join(workdir, m.file)
            colvar_path = os.path.join(workdir, spec.print.file)
            # restarting into the same HILLS file == PLUMED RESTART: append to both outputs
            restart = (hills_in is not None
                       and os.path.abspath(hills_in) == os.path.abspath(hills_path))
            self._hills = self._open(hills_path, restart,
                                     f"#! FIELDS time {m.arg} sigma_{m.arg} height biasf\n"
                                     "#! SET multivariate false\n"
                                     "#! SET kerneltype stretched-gaussian\n")
            self._colvar = self._open(colvar_path, restart,
                                      "#! FIELDS time " + " ".join(spec.print.args) + "\n")
        self._pfmt = " " + spec.print.fmt
        self._finalizer = weakref.finalize(self, _close_all, [self._hills, self._colvar])

    @staticmethod
    def _open(path, append, header):
        fresh = not (append and os.path.exists(path) and os.path.getsize(path) > 0)
        if fresh and os.path.exists(path):          # PLUMED backup: bck.<N>.<name>
            d, b = os.path.split(path)
            n = 0
            while os.path.exists(os.path.join(d, f"bck.{n}.{b}")):
                n += 1
            os.rename(path, os.path.join(d, f"bck.{n}.{b}"))
        # open for the whole run; close() (or the finalizer) closes it
        fh = open(path, "w" if fresh else "a", buffering=1 << 20)  # noqa: SIM115
        if fresh:
            fh.write(header)
        return fh

    def _append(self, centers: torch.Tensor, heights: torch.Tensor):
        k = centers.numel()
        need = self.n_hills + k
        if need > self._c.numel():
            cap = self._c.numel()
            while cap < need:
                cap *= 2
            for name in ("_c", "_h"):
                old = getattr(self, name)
                new = torch.zeros(cap, dtype=torch.float64, device=self.device)
                new[:self.n_hills] = old[:self.n_hills]
                setattr(self, name, new)           # a live graph keeps the old buffer
        # through .data: rows a live graph saved are untouched and its version counter is not bumped
        self._c.data[self.n_hills:need] = centers.to(self.device)
        self._h.data[self.n_hills:need] = heights.to(self.device)
        self.n_hills = need

    @property
    def hills(self):
        """``(centers, sigma, heights)``: copies of the deposited centres and summed heights, and SIGMA."""
        n = self.n_hills
        return self._c[:n].detach().clone(), self.spec.metad.sigma, self._h[:n].detach().clone()

    def metad_bias(self, s: torch.Tensor) -> torch.Tensor:
        """Sum of stretched Gaussians at ``s`` (0-dim), differentiable in ``s``."""
        n = self.n_hills
        d = s - self._c[:n]
        dp2 = d * d * self._half_inv_s2
        k = STRETCH_A * torch.exp(-dp2) + STRETCH_B
        kern = torch.where(dp2 < DP2_CUTOFF, k, torch.zeros_like(k))
        return (self._h[:n] * kern).sum()

    def values(self, cv: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Input CVs + COMBINE values + ``<metad>.bias`` + each wall's ``<label>.bias``."""
        out = dict(cv)
        spec = self.spec
        for name in spec.names:
            if name in out:
                continue
            if name in spec.combines:
                c = spec.combines[name]
                v = 0.0
                for a, k, p, pw in zip(c.args, c.coeffs, c.params, c.powers):
                    d = out[a] - p
                    v = v + k * (d if pw == 1.0 else d ** pw)
                out[name] = v
            elif name == self._bias_name:
                out[name] = self.metad_bias(out[spec.metad.arg])
        for w, name in self._walls:          # trivial ops skipped: fewer kernel launches
            u = out[w.arg] - w.at
            if w.offset:
                u = u + w.offset if w.kind == "upper" else u - w.offset
            if w.eps != 1.0:
                u = u / w.eps
            u = u.clamp_min(0.0) if w.kind == "upper" else u.clamp_max(0.0)
            out[name] = w.kappa * (u * u if w.exp == 2.0 else u ** w.exp)
        return out

    def total_bias(self, values: dict[str, torch.Tensor]) -> torch.Tensor:
        """METAD bias plus every wall's: the energy the deck adds."""
        b = values[self._bias_name]
        for _, name in self._walls:
            b = b + values[name]
        return b

    def update(self, step: int, values: Mapping[str, float | torch.Tensor]) -> None:
        """PRINT at step % STRIDE == 0; a hill at step % PACE == 0 except on the first call.

        ``step`` must be the previous call's + 1; ``values`` are read with ``float()`` only when used.
        """
        if self._last_step is not None and step != self._last_step + 1:
            raise ValueError(f"MetaD.update: step {step} after step {self._last_step}; "
                             "exactly one update() per MD step, consecutive steps")
        self._last_step = step
        t = step * self.dt
        p = self.spec.print
        if self._colvar is not None and step % p.stride == 0:
            # printf formats on purpose: the deck's FMT is one, and PLUMED's are
            self._colvar.write(" %f" % t  # noqa: UP031
                               + "".join(self._pfmt % float(values[a]) for a in p.args)
                               + "\n")
        m = self.spec.metad
        if step % m.pace == 0 and not self._first:
            s = float(values[m.arg])
            v = float(self.metad_bias(torch.tensor(s, dtype=torch.float64, device=self.device)))
            h = m.height * math.exp(-v / (self._kbt * (self._bf - 1.0)))
            self._append(torch.tensor([s], dtype=torch.float64),
                         torch.tensor([h], dtype=torch.float64))
            if self._hills is not None:
                self._hills.write("%23.16g%23.16g%23.16g%23.16g%23.16g\n"  # noqa: UP031
                                  % (t, s, m.sigma, h * self._bf / (self._bf - 1.0), self._bf))
        self._first = False
        if self._flush and step % self._flush == 0:
            for fh in (self._hills, self._colvar):
                if fh is not None:
                    fh.flush()

    def close(self) -> None:
        """Flush and close HILLS and COLVAR (also done when the engine is collected)."""
        self._finalizer()
