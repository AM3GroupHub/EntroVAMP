"""Replay an archived well-tempered metadynamics run through :class:`~entrovamp.cv.metad.MetaD`.

From the deck, COLVAR and HILLS alone (no MD, no CV model): the engine recomputes every hill's height from
the recorded centres, and at every COLVAR row the bias before that step's deposit, from the recomputed and
from the recorded hills, and each wall's bias; :func:`check` holds the differences to tolerances. The engine
sums hills directly, so a gridded PLUMED run differs by its spline error (``engine_grid``).
"""
from __future__ import annotations

import numpy as np
import torch

from ..es.colvar import half_unit, read_colvar
from .deck import DeckSpec
from .metad import DP2_CUTOFF, PLUMED_KB_EV, STRETCH_A, STRETCH_B, MetaD

#: :func:`entrovamp.es.colvar.half_unit` under the private name an experiment's replay imports.
_half_unit = half_unit


def bias_from_hills(s: float, centers: np.ndarray, heights: np.ndarray, sigma: float) -> float:
    """The engine's stretched-Gaussian sum (:meth:`MetaD.metad_bias`) of given hills at ``s``."""
    dp2 = 0.5 * ((s - centers) / sigma) ** 2
    k = STRETCH_A * np.exp(-dp2) + STRETCH_B
    return float(np.sum(np.where(dp2 < DP2_CUTOFF, heights * k, 0.0)))


def _steps(t: np.ndarray, dt_ps: float, what: str) -> np.ndarray:
    st = np.rint(t / dt_ps).astype(np.int64)
    if np.any(np.abs(st * dt_ps - t) > 1e-6 * dt_ps + 1e-9):
        raise ValueError(f"{what}: a time is not a whole number of {dt_ps} ps steps")
    if np.any(np.diff(st) <= 0):
        raise ValueError(f"{what}: times are not strictly increasing")
    return st


def replay(deck: DeckSpec, colvar: dict[str, np.ndarray], hills: np.ndarray, dt_ps: float,
           *, engine_grid: bool | None = None) -> dict:
    """Recompute a finished run's hills, bias and walls and compare them with its records.

    ``colvar``: :func:`read_colvar`'s columns; ``hills``: :func:`entrovamp.cv.metad.read_hills` as an
    (n, 5) array; ``engine_grid`` defaults to the deck's GRID_*. Returns ``{hills, metad_bias, walls,
    n_hills, n_rows}`` of max ``|replayed - recorded|`` (heights relative).
    """
    hills = np.asarray(hills, dtype=np.float64)
    if hills.ndim != 2 or hills.shape[1] != 5:
        raise ValueError(f"hills: expected an (n, 5) array, got {hills.shape}")
    if hills.shape[0] == 0:
        raise ValueError("hills: no hill was deposited; there is nothing to replay")
    if "time" in colvar and len(colvar["time"]) == 0:
        raise ValueError("colvar: no row; there is nothing to replay")
    m = deck.metad
    t_h, c_h, s_h, h_rec, bf_h = hills.T
    if not np.allclose(s_h, m.sigma, rtol=1e-12, atol=0):
        raise ValueError(f"hills: SIGMA column differs from the deck ({m.sigma})")
    if not np.all(bf_h == m.biasfactor):
        raise ValueError(f"hills: biasf column differs from the deck ({m.biasfactor})")
    for name in (m.arg, f"{m.label}.bias", "time"):
        if name not in colvar:
            raise ValueError(f"colvar: no column {name!r}")
    hill_steps = _steps(t_h, dt_ps, "hills")
    row_steps = _steps(colvar["time"], dt_ps, "colvar")
    if np.any(hill_steps % m.pace) or np.any(np.diff(hill_steps) != m.pace):
        raise ValueError(f"hills: not one hill every PACE={m.pace} steps")
    first, last = int(row_steps[0]), int(max(row_steps[-1], hill_steps[-1]))
    if not first < hill_steps[0] <= first + m.pace:
        raise ValueError(f"hills: the first hill (step {hill_steps[0]}) is not the first "
                         f"PACE multiple after the run's first step {first}")

    md = MetaD(deck, dt_ps=dt_ps)
    bias_name = f"{m.label}.bias"
    wall_names = [f"{w.label}.bias" for w in deck.walls]
    for wn in wall_names:
        if wn not in colvar:
            raise ValueError(f"colvar: no column {wn!r}")
    cv_names = [n for n in deck.names if n in colvar and n != bias_name
                and n not in wall_names]
    n_rows = len(row_steps)
    bias_rep = np.empty(n_rows)
    walls_rep = {wn: np.empty(n_rows) for wn in wall_names}

    hill_of_step = {int(s): k for k, s in enumerate(hill_steps)}
    row_of_step = {int(s): r for r, s in enumerate(row_steps)}
    dep = {m.arg: 0.0}
    for step in range(first, last + 1):
        r = row_of_step.get(step)
        if r is not None:                  # the printed row: bias before this step's hill
            vals = md.values({n: torch.tensor(colvar[n][r], dtype=torch.float64)
                              for n in cv_names})
            bias_rep[r] = float(vals[bias_name])
            for wn in wall_names:
                walls_rep[wn][r] = float(vals[wn])
        k = hill_of_step.get(step)
        if k is not None:
            dep[m.arg] = float(c_h[k])
        md.update(step, dep)
    if md.n_hills != len(hill_steps):
        raise ValueError(f"the engine deposited {md.n_hills} hills, the run {len(hill_steps)}")
    c_rep, _, h_rep = md.hills
    if not np.array_equal(c_rep.numpy(), c_h):
        raise AssertionError("the engine's hill centres are not the recorded ones")
    h_rep = h_rep.numpy()

    # bias from the recorded hills as given; at deposit rows also with the hill included
    n_before = np.searchsorted(hill_steps, row_steps, side="left")
    bias_given = np.array([bias_from_hills(colvar[m.arg][r], c_h[:n], h_rec[:n], m.sigma)
                           for r, n in enumerate(n_before)])
    dep_rows = np.flatnonzero(np.isin(row_steps, hill_steps))
    k_dep = n_before[dep_rows]                    # the hill deposited at that row's step
    bias_incl = np.array([bias_from_hills(colvar[m.arg][r], c_h[:k + 1], h_rec[:k + 1],
                                          m.sigma) for r, k in zip(dep_rows, k_dep)])
    printed = colvar[bias_name]
    kbt = PLUMED_KB_EV * m.temp
    h_from_printed = m.height * np.exp(-printed[dep_rows] / (kbt * (m.biasfactor - 1.0)))
    # at every deposit: the bias hill k was tempered with (from its height) vs. the hills before it
    v_used = -kbt * (m.biasfactor - 1.0) * np.log(h_rec / m.height)
    v_given = np.array([bias_from_hills(c_h[k], c_h[:k], h_rec[:k], m.sigma)
                        for k in range(len(c_h))])
    # HILLS centre (%23.16g) and COLVAR value (FMT) print one double: half-units plus round-off apart
    c_dep, s_dep = c_h[k_dep], colvar[m.arg][dep_rows]
    bound = (half_unit("%23.16g", c_dep) + half_unit(deck.print.fmt, s_dep)
             + 4 * np.spacing(np.abs(s_dep)))
    center_mismatch = int(np.sum(np.abs(c_dep - s_dep) > bound))

    def mx(a):
        return float(np.max(np.abs(a))) if len(a) else 0.0

    return {
        "hills": {
            "center_max_abs": mx(c_h[k_dep] - colvar[m.arg][dep_rows]),
            "center_print_mismatch": center_mismatch,
            "n_center_rows": len(dep_rows),
            "height_max_rel": mx(h_rep / h_rec - 1.0),
            "height_from_printed_bias_max_rel": mx(h_from_printed / h_rec[k_dep] - 1.0),
            "first_height_recomputed": float(h_rep[0]),
        },
        "metad_bias": {
            "max_abs": mx(bias_rep - printed),
            "max_abs_recorded_hills": mx(bias_given - printed),
            "max_abs_including_same_step_hill": mx(bias_incl - printed[dep_rows]),
            "deposit_max_abs_recorded_hills": mx(v_given - v_used),
            "grid": bool(m.grid if engine_grid is None else engine_grid),
        },
        "walls": {f"{wn[:-len('.bias')]}_max_abs": mx(walls_rep[wn] - colvar[wn])
                  for wn in wall_names},
        "n_hills": len(hill_steps),
        "n_rows": n_rows,
    }


def check(result: dict, tol: dict) -> list[str]:
    """What of a :func:`replay` result breaks the tolerances ``tol``; empty when nothing.

    ``tol``: ``bias_abs``, ``grid_bias_abs``, ``wall_abs`` (eV), ``height_rel``, ``grid_height_rel``,
    ``center_abs``; optional ``printed_cv_bias_abs`` and ``printed_bias_height_rel`` for the comparisons
    that read a coarsely printed CV or bias (default: ``bias_abs`` or ``grid_bias_abs``, ``height_rel``).
    """
    h, b, w = result["hills"], result["metad_bias"], result["walls"]
    grid = b["grid"]
    bias_tol = tol["grid_bias_abs"] if grid else tol["bias_abs"]
    at_printed_cv = tol.get("printed_cv_bias_abs", bias_tol)
    out = []

    def over(what, value, bound):
        if not value <= bound:
            out.append(f"{what} = {value:.3g} > {bound:.3g}")

    over("metad_bias.max_abs_recorded_hills", b["max_abs_recorded_hills"], at_printed_cv)
    over("metad_bias.max_abs", b["max_abs"], at_printed_cv)
    over("metad_bias.deposit_max_abs_recorded_hills", b["deposit_max_abs_recorded_hills"],
         bias_tol)
    over("hills.height_max_rel", h["height_max_rel"],
         tol["grid_height_rel"] if grid else tol["height_rel"])
    over("hills.height_from_printed_bias_max_rel", h["height_from_printed_bias_max_rel"],
         tol.get("printed_bias_height_rel", tol["height_rel"]))
    over("hills.center_max_abs", h["center_max_abs"], tol["center_abs"])
    if h["center_print_mismatch"]:
        out.append(f"hills.center_print_mismatch = {h['center_print_mismatch']}")
    for k, v in w.items():
        over(f"walls.{k}", v, tol["wall_abs"])
    if not b["max_abs_including_same_step_hill"] > at_printed_cv:
        out.append("the printed bias does not tell the pre-deposit convention apart")
    return out


__all__ = ["bias_from_hills", "check", "half_unit", "read_colvar", "replay"]
