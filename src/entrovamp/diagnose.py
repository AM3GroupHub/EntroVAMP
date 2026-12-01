"""The ``diagnose`` driver: are the states a run learned usable?

Every number is read off an encode cache with the functions the entropy pipeline uses, so a
diagnosis cannot disagree with the entropy report beside it. The report gives the per-state
occupancy (rare states as information), the checkpoint and its loss, how close the sieve verdict
was, the measured first-shell CN as a diagnostic (not the m ``S_loc`` is quoted at), and a gate
of four decisive checks (``oversplit``, ``spectral_gap``, ``confidence``, ``own_motion``) that
changes no entropy number. Entry points: :func:`run_diagnose`, :func:`format_diagnosis_log`.
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np

from ._refusal import ConfigKeyError
from .constants import R_GAS
from .data import EncodeCache, select_window
from .entropy import core
from .entropy.pipeline import (first_shell_cn, open_encode_cache, sieve_thresholds,
                               spec_defaults, thresholds_are_default)
from .runs import default_diagnose_out, run_folder
from .states.transition import GAP_MAX, RARE_OCCUPANCY

log = logging.getLogger(__name__)

#: Where a run's checkpoints sit relative to a config's ``run_dir`` (the encode cache).
_CKPT_DIRS = (".", "models", "..", "../models")


def _named_checkpoint(named: str, run_dir: Path) -> Path:
    """The file a config's ``checkpoint:`` (or ``--checkpoint``) names: an absolute path as is;
    a bare file name in ``<run folder>/models/``, then ``<run folder>/``; any other relative
    path under the data root. Not found: refused, naming every place looked at.
    """
    import os

    from .paths import resolve
    from .runs import MODELS
    p = Path(named)
    bare = "/" not in str(named) and (os.altsep is None or os.altsep not in str(named))
    if p.is_absolute():
        cands = [p]
    elif bare:
        cands = [run_folder(run_dir) / MODELS / p, run_folder(run_dir) / p]
    else:
        cands = [resolve(p)]
    for c in cands:
        if c.is_file():
            return c
    hint = ""
    if not p.is_absolute() and not bare and (run_folder(run_dir) / p).is_file():
        hint = (f"; it exists under the run folder: {(run_folder(run_dir) / p).parent}, "
                f"so give its bare name ({p.name}) or an absolute path")
    raise FileNotFoundError(f"checkpoint {named!r} not found; looked at "
                            f"{', '.join(str(c) for c in cands)}{hint}")


def _checkpoint(run_dir: Path, encoded_with: str | None = None,
                named: str | None = None) -> dict:
    """The checkpoint this diagnosis is about, with the loss its filename encodes.

    ``named`` wins, else the best near ``run_dir`` by
    :func:`~entrovamp.train.checkpoints.pick_best` (the VAMP loss is negative: never sort
    names here). ``tied`` lists files at the same best loss; ``warning`` is set when the
    cache records another checkpoint, or none while the best loss is tied.
    """
    from .train.checkpoints import parse_loss, pick_best, tied_best

    out = None
    for rel in _CKPT_DIRS:
        cand = (run_dir / rel).resolve()
        if not cand.is_dir():
            continue
        try:
            best = pick_best(cand)
        except FileNotFoundError:
            continue
        loss = parse_loss(best.name)
        tied = [p.name for p in tied_best(cand) if p.name != best.name]
        out = {"name": best.name, "dir": str(cand), "loss": loss, "tied": tied,
               "chosen_by": "pick_best",
               "tie_rule": (None if not tied else
                            f"{len(tied) + 1} checkpoints share the best loss "
                            f"{loss:+.4f}; pick_best takes the first name in sorted "
                            f"order (the earliest epoch for zero-padded epochs): "
                            f"{best.name}"),
               "note": "the filename's loss includes its sign; VAMP-2 loss is "
                       "negative, so the largest magnitude is the best"}
        break
    if out is None:
        out = {"name": None, "dir": None, "loss": None, "tied": [], "tie_rule": None,
               "chosen_by": None,
               "note": f"no loss-tagged .ckpt under {run_dir} or {_CKPT_DIRS}; an "
                       f"encode cache fetched on its own carries no checkpoint"}
    candidates = ([] if out["name"] is None else sorted([out["name"], *out["tied"]]))
    if named is not None:
        path = _named_checkpoint(str(named), run_dir)
        loss = None
        try:
            loss = parse_loss(path.name)
        except ValueError:
            pass
        out.update(name=path.name, dir=str(path.parent), loss=loss, chosen_by="config",
                   tie_rule=None)
    out["encoded_with"] = encoded_with
    out["warning"] = None
    if encoded_with and out["name"] and encoded_with != out["name"]:
        out["warning"] = (f"the encode cache was encoded with {encoded_with}, but the "
                          f"checkpoint diagnosed here is {out['name']} "
                          f"({'named by the config' if named else 'pick_best'}): the "
                          f"probabilities diagnosed are not that checkpoint's")
    elif not encoded_with and named is None and len(candidates) > 1:
        out["warning"] = (f"the encode cache does not record which checkpoint encoded "
                          f"it, and {len(candidates)} files tie at the best loss "
                          f"{out['loss']:+.4f}: it could be any of "
                          f"{', '.join(candidates)}. Name the right one with "
                          f"`checkpoint:` in the config (or --checkpoint)")
    return out


def _occupancy(states: np.ndarray, probs: np.ndarray | None, K: int,
               rare_at: float) -> dict:
    """Pooled argmax occupancy and mean soft weight per state, the states below ``rare_at``
    with the plug-in bound ``-p ln p R`` (J/(K mol)) on their ``S_pool`` term, and the states
    never the most probable one. Information, not a check."""
    counts = np.bincount(states.reshape(-1), minlength=K).astype(np.int64)
    total = max(int(counts.sum()), 1)
    occ = counts / total
    # do not sum in float32: a running sum over ~1e8 entries stops growing near 2**24
    soft = (probs.reshape(-1, K).mean(axis=0, dtype=np.float64) if probs is not None
            else None)
    rare = [int(i) for i in np.flatnonzero(occ < rare_at)]
    return {
        "counts": [int(c) for c in counts],
        "occupancy": [float(x) for x in occ],
        "soft_weight": None if soft is None else [float(x) for x in soft],
        "min_occupancy": float(occ.min()),
        "rare_threshold": float(rare_at),
        "rare_states": rare,
        "rare_bound_J_per_K_mol": [float(-occ[k] * np.log(occ[k]) * R_GAS)
                                   if occ[k] > 0 else 0.0 for k in rare],
        "empty_states": [int(i) for i in np.flatnonzero(counts == 0)],
    }


def _persistence(labels: np.ndarray, K: int, lag: int, dt_ps: float | None,
                 frames: list[int], traj_lengths: list[int] | None = None) -> dict:
    """Each state's persistence at ``lag`` frames, the diagonal of the hard transition matrix
    on ``labels`` (the report window, unstrided); None for a state no atom is in. Frame pairs
    across a trajectory boundary of ``traj_lengths`` are left out and counted."""
    n_pairs = max(labels.shape[0] - lag, 0)
    keep = np.ones(n_pairs, dtype=bool)
    if traj_lengths is not None and len(traj_lengths) > 1 and n_pairs:
        which = np.repeat(np.arange(len(traj_lengths)), traj_lengths)
        which = which[frames[0]:frames[1]]
        keep = which[:n_pairs] == which[lag:lag + n_pairs]
    a = labels[:n_pairs][keep].reshape(-1)
    b = labels[lag:lag + n_pairs][keep].reshape(-1)
    start = np.bincount(a, minlength=K)
    stay = np.bincount(a[a == b], minlength=K)
    return {"lag_frames": int(lag), "lag_ps": None if dt_ps is None else lag * dt_ps,
            "frames": [int(f) for f in frames],
            "n_trajectories": None if traj_lengths is None else len(traj_lengths),
            "pairs_across_trajectories_left_out": int(n_pairs - keep.sum()),
            "values": [None if start[k] == 0 else float(stay[k] / start[k])
                       for k in range(K)]}


def _stay(value: float | None) -> str:
    """A persistence for a table cell; ``-`` for a state nobody was in."""
    return "-" if value is None else f"{value:.4f}"


def _rare_lines(st: dict) -> list[str]:
    """One line per rare state and per state never the most probable one; not a check."""
    out = []
    bounds = st.get("rare_bound_J_per_K_mol") or [None] * len(st["rare_states"])
    for k, b in zip(st["rare_states"], bounds):
        soft = ("" if not st.get("soft_weight") else
                f", soft weight {st['soft_weight'][k]:.3g}")
        bound = "" if b is None else f", plug-in bound -p ln p R = {b:.3g} J/(K mol)"
        out.append(f"state {k} is rare: argmax share {st['occupancy'][k]:.3g}{soft}"
                   f"{bound} (below rare_occupancy {st['rare_threshold']:g})")
    for k in st.get("empty_states", []):
        out.append(f"state {k} is never the most probable state")
    return out


def _sieve(states: np.ndarray, K: int, sieve_thresh=None, sieve_floor_J=None) -> dict:
    """The verdict, and how far each of the two gates was from flipping it; the thresholds
    are resolved as the entropy report resolves them."""
    thresh, floor_J = sieve_thresholds(sieve_thresh, sieve_floor_J)
    est = core.estimators(states, K)
    exchangeable, ratio = core.sieve_regime(est["Sa"], est["Spool"],
                                            thresh=thresh, floor_J=floor_J)
    delta = max(est["Spool"] - est["Sa"], 0.0)
    delta_J = delta * R_GAS

    def margin(value: float, gate: float) -> float:
        # A gate at 0 passes on any positive value: an infinite margin, or none at all.
        if gate > 0:
            return value / gate
        return float("inf") if value > 0 else 0.0

    rel, ab = margin(ratio, thresh), margin(delta_J, floor_J)
    if thresh == 0 and floor_J == 0:
        binding = None
    else:
        binding = "relative" if rel <= ab else "absolute"
    return {
        "frames": int(est["T"]),
        "S_pool_nats": est["Spool"],
        "S_atom_nats": est["Sa"],
        "delta_nats": float(delta),
        "delta_J_per_K_mol": float(delta_J),
        "ratio": float(ratio),
        "threshold": thresh,
        "floor_J_per_K_mol": floor_J,
        "thresholds_default": thresholds_are_default(thresh, floor_J),
        # > 1: that gate argues non-exchangeable; the smaller of the two binds. A gate at
        # 0 has no margin (null), and with both at 0 none binds.
        "ratio_over_threshold": rel if np.isfinite(rel) else None,
        "delta_over_floor": ab if np.isfinite(ab) else None,
        "binding_gate": binding,
        "regime": "exchangeable" if exchangeable else "non-exchangeable",
    }


def _confidence(states: np.ndarray, probs: np.ndarray, K: int,
                conf_thresh: float) -> dict:
    """Does the softmax commit its mobile atoms to states? ``c_norm`` (the estimators'
    ``conf_norm`` on the report window) against ``conf_thresh``; 0 turns the check off."""
    from .states import transition

    est = core.estimators(states, K, probs=probs)
    c_norm = est["conf_norm"]
    passes = transition.confidence_passes(c_norm, K, conf_thresh)
    reason = None
    if not passes:
        reason = (f"c_norm {c_norm:.3f} < conf_thresh {conf_thresh:.3g}: on the "
                  f"{est['n_mobile']} mobile atom(s) the raw median max-probability is "
                  f"{est['conf_med']:.3f} against the uniform 1/K = {1.0 / K:.3f}, so "
                  f"the softmax is close to uniform and the {K} states are weakly "
                  f"separated.")
    return {
        "c_norm": float(c_norm),
        "conf_med": float(est["conf_med"]),
        "conf_thresh": float(conf_thresh),
        "default": float(conf_thresh) == float(transition.CONF_THRESH),
        "passes": bool(passes),
        "n_mobile": int(est["n_mobile"]),
        "n_locked": int(est["n_locked"]),
        "locked_frac": float(core.LOCKED_FRAC),
        "window": "report",
        "reason": reason,
    }


def _cn_diagnostic(cache: EncodeCache, window: slice, config: dict,
                   phase: str | None, spec) -> dict:
    """The measured first-shell CN (from g(r)) and the spec's crystallographic one beside it."""
    from .paths import resolve

    out: dict = {
        "is_a_diagnostic": True,
        "note": ("measured from this window's own g(r); it is NOT the m that produces "
                 "a quoted S_loc -- that m is the crystallographic first shell from "
                 "the system spec, shown beside it"),
        "spec_first_shell_cn": (None if spec is None or phase is None else
                                spec.first_shell_cn_for(phase, cache.element)),
    }
    # relative to the working directory, not the data root: the analysis step's npz
    named = config.get("traj_npz")
    probe = [Path(named)] if named else []
    if phase is not None:
        probe.append(Path(config.get("traj_root", "_traj")) / f"{phase}.npz")
    for cand in probe:
        if cand.is_file():
            cache = EncodeCache(config["run_dir"], traj_file=str(cand.resolve()),
                                element=config.get("element"))
            break
    try:
        positions = cache.positions[window]
        cell = cache.cell[window]
    except (FileNotFoundError, ValueError) as exc:
        out["cn_first_shell"] = None
        # a line for the summary, and the parser's long message apart
        out["unavailable"] = (
            "no positions npz. Geometry is not in an encode cache -- it holds "
            "probabilities only -- so name the npz the analysis step built "
            "(traj_npz:, a path relative to where you run this). Every other field "
            "is unaffected.")
        out["unavailable_detail"] = f"{exc} (data root in use: {resolve('.')})"
        return out
    out["cn_first_shell"] = first_shell_cn(positions, cell)
    return out


#: The keys a ``lag_scan`` block may carry; any other is refused, not ignored.
_LAG_SCAN_KEYS = ("lag_min", "lag_max", "n", "thresh", "tmax_ps", "dense_upto_frames")


def _lag_scan_settings(config: dict, spec) -> tuple[dict, float] | None:
    """The ``lag_scan`` block and the frame spacing in ps, or None without a block; checked
    before any cache is read. ``lag_min`` (frames) has no default; unknown keys are refused."""
    block = config.get("lag_scan")
    if block is None or block is False:
        return None
    block = {} if block is True else dict(block)
    unknown = sorted(set(block) - set(_LAG_SCAN_KEYS))
    if unknown:
        raise ValueError(f"lag_scan does not read {unknown}; its keys are "
                         f"{list(_LAG_SCAN_KEYS)}")
    if block.get("lag_min") is None:
        raise ValueError(
            "lag_scan needs lag_min: the shortest lag of the scan, in frames, which is "
            "normally the run's training lag (data.lag in its training config)")
    dense = block.get("dense_upto_frames")
    if dense is not None and (not isinstance(dense, int) or isinstance(dense, bool)
                              or dense < int(block["lag_min"])):
        raise ValueError(f"lag_scan's dense_upto_frames must be an integer lag in frames "
                         f">= lag_min = {block['lag_min']}, got {dense!r}")
    dt_ps = config.get("dt_ps")
    timestep_fs = None if spec is None else spec.timestep_fs
    if dt_ps is not None and timestep_fs is not None and (
            abs(float(dt_ps) * 1e3 - float(timestep_fs))
            > 1e-12 * max(1.0, abs(float(timestep_fs)))):
        raise ValueError(
            f"the config's dt_ps = {dt_ps} disagrees with the system spec's "
            f"timestep_fs = {timestep_fs}. The lags in picoseconds are built from it, "
            f"so the two must not drift apart")
    if dt_ps is None and timestep_fs is not None:
        dt_ps = timestep_fs * 1e-3
    if dt_ps is None:
        raise ValueError("lag_scan needs the frame spacing: set dt_ps in the config or "
                         "timestep_fs in the system spec")
    return block, float(dt_ps)


def _lag_scan(cache: EncodeCache, block: dict, dt_ps: float) -> dict:
    """Eigenvalues of the soft transition matrix against lag, on every cached frame, and the
    over-split verdict over every lag up to ``tmax_ps`` (``min_eig`` against ``thresh``).

    The grid is :func:`~entrovamp.states.transition.lag_grid`, with ``dense_upto_frames``
    capped at ``lag_max``. Several trajectories are scanned end to end, with a warning.
    """
    from .states.transition import (NEG_THRESH, NEG_TMAX_PS, is_oversplit, lag_scan,
                                    lag_grid, min_eig_upto, spectral_gaps)

    lengths = cache.traj_lengths
    n_traj = None if lengths is None else len(lengths)
    if n_traj is not None and n_traj > 1:
        warnings.warn(
            f"the encode cache holds {n_traj} trajectories end to end; the lag scan "
            f"treats them as one, so lagged pairs that cross a trajectory boundary "
            f"enter its transition matrices", stacklevel=3)
    n = cache.n_frames
    lag_max = block.get("lag_max")
    lags = lag_grid(int(block["lag_min"]),
                    int(n // 4 if lag_max is None else lag_max), int(block.get("n", 32)),
                    dense_upto=block.get("dense_upto_frames"))
    thresh = float(block.get("thresh", NEG_THRESH))
    tmax_ps = float(block.get("tmax_ps", NEG_TMAX_PS))
    eig = lag_scan(cache.probabilities, lags)
    lags_ps = lags * float(dt_ps)
    min_eig, min_eig_lag_ps = min_eig_upto(lags_ps, eig, tmax_ps)
    within = lags_ps <= tmax_ps
    return {
        "lags_frames": [int(x) for x in lags],
        "lags_ps": [float(x) for x in lags_ps],
        "eig": eig.tolist(),
        "min_eig": min_eig,
        "min_eig_lag_ps": min_eig_lag_ps,
        "oversplit": is_oversplit(lags_ps, eig, thresh, tmax_ps),
        "spectral_gaps": [float(x) if np.isfinite(x) else None
                          for x in spectral_gaps(eig[0])],
        "thresh": thresh,
        "tmax_ps": tmax_ps,
        "n_trajectories": n_traj,
        "dense_upto_frames": block.get("dense_upto_frames"),
        "dense_upto_frames_effective": (None if block.get("dense_upto_frames") is None
                                        else min(int(block["dense_upto_frames"]),
                                                 int(lags[-1]))),
        "n_lags_upto_tmax": int(within.sum()),
        "n_lags_below_thresh": int((eig[within, -1] < thresh).sum()),
    }


def _frame_spacing(config: dict, spec) -> float | None:
    """The frame spacing in ps (the config's ``dt_ps``, else the spec's ``timestep_fs``), or
    None."""
    if config.get("dt_ps") is not None:
        return float(config["dt_ps"])
    if spec is not None and spec.timestep_fs is not None:
        return float(spec.timestep_fs) * 1e-3
    return None


def _provenance() -> dict:
    """Package version, git commit when the package is a git checkout (else None), date."""
    import subprocess
    from datetime import datetime

    from . import __version__
    pkg = Path(__file__).resolve().parent
    commit = dirty = None
    try:
        done = subprocess.run(["git", "rev-parse", "--show-toplevel", "--short=12", "HEAD"],
                              cwd=pkg, capture_output=True, text=True, timeout=10)
        top, _, head = done.stdout.strip().partition("\n")
        # this repository's checkout only, never an enclosing git tree
        if done.returncode == 0 and (Path(top) / "src" / "entrovamp").resolve() == pkg:
            commit = head.strip() or None
            # tracked files only
            status = subprocess.run(["git", "status", "--porcelain",
                                     "--untracked-files=no"], cwd=pkg,
                                    capture_output=True, text=True, timeout=10)
            if status.returncode == 0:
                dirty = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"package": "entrovamp", "version": __version__, "git_commit": commit,
            "dirty": dirty,
            "date": datetime.now().astimezone().isoformat(timespec="seconds")}


def _trajectory(cache: EncodeCache, dt_ps: float | None) -> dict:
    """The trajectory the labels belong to: files, frames, atoms, the largest deviation of a
    cell entry from the mean cell, and ``mic_radius_A`` (where the minimum image is exact)."""
    from .geometry import as_cells, min_width

    out = {"files": None, "frames_per_file": None, "n_atoms": None,
           "n_frames": int(cache.n_frames), "traj_start": cache.traj_start,
           "dt_ps": dt_ps,
           "traj_lengths": cache.traj_lengths,
           "encoded_from": cache.recorded["traj_files"],
           "cell_max_deviation_A": None, "mic_radius_A": None}
    files = cache.trajectory_files
    if files is not None:
        out.update(files=[str(p) for p in files.paths], frames_per_file=files.lengths,
                   n_atoms=int(files.atomic_numbers.size))
        cells = cache.cell
        H, _ = as_cells(cells)
        out["cell_max_deviation_A"] = float(np.abs(cells - cells.mean(axis=0)).max())
        out["mic_radius_A"] = float(np.min(min_width(H))) / 2.0
    return out


def _windows(n: int, window: slice, sieve: dict, dt_ps: float | None) -> dict:
    """The report and decision windows as frame ranges ``[start, stop)``, with times."""
    rng = range(*window.indices(n))
    report = {"start": rng.start, "stop": rng.stop, "step": rng.step,
              "n_frames": len(rng)}
    if sieve["window"] == "separate":
        decision = {"start": 0, "stop": int(sieve["frames"]), "step": 1,
                    "n_frames": int(sieve["frames"]), "is_report_window": False}
    else:
        decision = {**report, "is_report_window": True}
    for w in (report, decision):
        w["ps"] = None if dt_ps is None else [w["start"] * dt_ps, w["stop"] * dt_ps]
    return {"report": report, "decision": decision}


#: VAMP covariance regulariser, the package's (models.vamp_scores) default.
_VAMP_EPS = 1e-6


def _pair_covariances(probs: np.ndarray, a: int, b: int, lag: int,
                      chunk: int = 20000) -> tuple:
    """``(C_00, C_01, C_11)`` of the pairs ``(t, t + lag)``, ``a <= t < b - lag``, atoms pooled,
    as :func:`entrovamp.models.vamp_scores.compute_covariances`, accumulated over chunks of
    frames in float64 so a long window is never copied whole."""
    K = probs.shape[-1]
    n, sx, sy = 0, np.zeros(K), np.zeros(K)
    sxx, sxy, syy = np.zeros((K, K)), np.zeros((K, K)), np.zeros((K, K))
    for s in range(a, b - lag, chunk):
        e = min(s + chunk, b - lag)
        x = np.asarray(probs[s:e], dtype=np.float64).reshape(-1, K)
        y = np.asarray(probs[s + lag:e + lag], dtype=np.float64).reshape(-1, K)
        n += x.shape[0]
        sx += x.sum(0)
        sy += y.sum(0)
        sxx += x.T @ x
        sxy += x.T @ y
        syy += y.T @ y
    mx, my, eye = sx / n, sy / n, _VAMP_EPS * np.eye(K)
    return (sxx / n - np.outer(mx, mx) + eye, sxy / n - np.outer(mx, my),
            syy / n - np.outer(my, my) + eye)


def _vampe_from_cov(cov_tr: tuple, cov_te: tuple) -> float:
    """VAMP-E: singular functions estimated from ``cov_tr``, scored on ``cov_te`` (as
    ``models.vamp_scores._vampe_single``, Wu & Noe 2020, eq. 24)."""
    from .models.vamp_scores import _sym_mat_sqrt_inv

    c00, c01, c11 = cov_tr
    t00, t01, t11 = cov_te
    c00_is, c11_is = _sym_mat_sqrt_inv(c00, _VAMP_EPS), _sym_mat_sqrt_inv(c11, _VAMP_EPS)
    u, s, vt = np.linalg.svd(c00_is @ c01 @ c11_is, full_matrices=False)
    U, V, S = c00_is @ u, c11_is @ vt.T, np.diag(s)
    return float(np.trace(2 * S @ (U.T @ t01 @ V)
                          - S @ (U.T @ t00 @ U) @ S @ (V.T @ t11 @ V)) + 1)


def _timescales(eig, lag: int) -> list:
    """Implied timescales ``-lag / ln|lambda|`` in frames; None for ``|lambda|`` outside
    ``(1e-12, 1 - 1e-6)``, the stationary eigenvalue included."""
    return [(-lag / np.log(abs(e))) if 1e-12 < abs(e) < 1 - 1e-6 else None
            for e in eig]


def _training_lag(cache: EncodeCache) -> tuple[int | None, str | None]:
    """``(data.lag of the run folder's training_config.yaml, problem)``: ``(None, None)``
    without it, ``(None, problem)`` (also logged) when it is not a positive integer."""
    import yaml

    from .runs import TRAINING_CONFIG
    path = run_folder(cache.run_dir) / TRAINING_CONFIG
    if not path.is_file():
        return None, None
    try:
        doc = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        problem = (f"{path} does not parse as YAML ({str(exc).splitlines()[0]}): "
                   f"training lag unknown")
        log.warning("diagnose: %s", problem)
        return None, problem
    data = doc.get("data") if isinstance(doc, dict) else None
    lag = data.get("lag") if isinstance(data, dict) else None
    if lag is None:
        return None, None
    ok = (isinstance(lag, (int, float)) and not isinstance(lag, bool)
          and float(lag).is_integer() and lag > 0)
    if not ok:
        problem = (f"data.lag = {lag!r} in {path} is not a positive integer: training "
                   f"lag unknown")
        log.warning("diagnose: %s", problem)
        return None, problem
    return int(lag), None


def _markov_by_window(cache: EncodeCache, windows: dict, lag: int,
                      dt_ps: float | None) -> dict:
    """VAMP-2, soft-matrix eigenvalues and implied timescales at ``lag`` on the decision
    window, the frames after it and the report window, and VAMP-E (estimated on the first,
    scored on the second). Every frame of a window is used (no stride); ``warning`` is set
    when ``lag`` is not the run's training lag."""
    from .models.vamp_scores import _vamp2_from_cov
    from .states.transition import lag_scan

    dec, rep = windows["decision"], windows["report"]
    spans = {"report": (rep["start"], rep["stop"])}
    if not dec["is_report_window"]:
        spans = {"decision": (0, dec["stop"]),
                 "after_decision": (dec["stop"], cache.n_frames), **spans}
    probs = cache.probabilities
    training_lag, warning = _training_lag(cache)
    if training_lag is not None and training_lag != int(lag):
        warning = (f"lag_scan.lag_min = {lag} is not the training lag {training_lag} "
                   f"(training_config.yaml): the Markov block is at lag_min {lag}")
    out: dict = {"lag_frames": int(lag),
                 "lag_ps": None if dt_ps is None else lag * dt_ps, "vampe": None,
                 "training_lag": training_lag, "warning": warning,
                 "stride_applied": False, "report_step": int(rep["step"])}
    covs = {}
    for name, (a, b) in spans.items():
        row = {"frames": [int(a), int(b)], "eig": None, "timescales_frames": None,
               "timescales_ps": None, "vamp2": None}
        if b - a > lag:
            eig = lag_scan(probs[a:b], [lag])[0]
            covs[name] = _pair_covariances(probs, a, b, lag)
            v2 = _vamp2_from_cov(*covs[name])[0]
            ts = _timescales(eig, lag)
            row.update(eig=eig.tolist(), timescales_frames=ts,
                       vamp2=None if not np.isfinite(v2) else float(v2),
                       timescales_ps=(None if dt_ps is None else
                                      [None if t is None else t * dt_ps for t in ts]))
        out[name] = row
    if "decision" in covs and "after_decision" in covs:
        out["vampe"] = {"estimate": "decision", "score": "after_decision",
                        "value": _vampe_from_cov(covs["decision"],
                                                 covs["after_decision"])}
    return out


#: The entropy report fields the diagnosis carries: the entropy report contract's keys.
_ENTROPY_FIELDS = ("S_pool", "S_atom", "S_loc", "S_config", "estimator", "m", "m_source",
                   "mm", "gated_out", "regime", "sieve_ratio", "sieve_thresh",
                   "sieve_floor_J", "sieve_frames", "sieve_window", "window", "T", "N",
                   "K", "m_scan", "units", "r_scan_max", "r_mic_exact", "probs_file",
                   "traj_start", "cn_first_shell")
#: How to have the entropy computed, quoted wherever it was not.
_ENABLE_ENTROPY = ("entrovamp diagnose computes it when the trajectory the labels pair "
                   "with is named (traj_file:, and traj_start when the encoding began "
                   "later) and, unless the sieve finds the element exchangeable, an m is "
                   "given (m: in the config, or first_shell_cn in the system spec); "
                   "entrovamp entropy -c <the same config> computes it alone")


def _check_entropy(value):
    """The ``entropy`` key: True (the default, also when absent or null), False, or
    ``"recompute"``."""
    if value is None:
        return True
    if value is True or value is False or value == "recompute":
        return value
    raise ValueError(f"entropy must be true, false or recompute, got {value!r}")


def _entropy_fields(data: dict, path) -> dict:
    """The contract's fields of an entropy report; ``S_loc``, ``mm`` and ``m_scan`` are null for
    an exchangeable element."""
    out = {"path": None if path is None else str(path),
           **{k: data.get(k) for k in _ENTROPY_FIELDS}}
    if data.get("regime") == "exchangeable":
        out.update(S_loc=None, mm=None, m_scan=None)
    return out


def _entropy_mismatch(data: dict, want: dict) -> str | None:
    """Why the entropy report ``data`` was not made from the labels and settings in ``want``,
    or None when it was; a report that does not record its labels or trajectory never matches."""
    if data.get("probs_file") is None:
        return "it does not record which labels file it was computed from"
    if Path(data["probs_file"]).name != want["probs_file"]:
        return f"it was computed from {data['probs_file']}, not {want['probs_file']}"
    if data.get("cache_key") != want["cache_key"]:
        return (f"its labels' cache_key is {data.get('cache_key')!r}, not "
                f"{want['cache_key']!r}")
    traj = data.get("trajectory")
    if not traj or traj.get("n_frames") is None:
        return "it does not record the trajectory it paired with the labels"
    names = (None if traj.get("files") is None else
             [Path(f).name for f in traj["files"]])
    if names != want["traj_files"]:
        return f"its trajectory is {names}, not {want['traj_files']}"
    if traj["n_frames"] != want["n_frames"]:
        return f"its trajectory has {traj['n_frames']} frames, not {want['n_frames']}"
    for key in ("traj_start", "window", "sieve_frames", "sieve_window", "sieve_thresh",
                "sieve_floor_J"):
        if data.get(key) != want[key]:
            return f"its {key} is {data.get(key)!r}, not {want[key]!r}"
    if data.get("regime") != want["regime"]:
        return f"its regime is {data.get('regime')}, not {want['regime']}"
    if want["regime"] != "exchangeable" and data.get("m") != want["m"]:
        return f"it reports S_loc at m = {data.get('m')}, not the given m = {want['m']}"
    return None


def _entropy(config: dict, spec, phase, cache: EncodeCache, report: dict, mode,
             m_given, m_source: str | None, may_write: bool) -> dict:
    """The entropy of the diagnosed labels by ``run_entropy`` on the same config, into the run
    folder's ``entropy/entropy_<El>.json`` (never ``out``); a matching report there is reused
    unless ``mode`` is ``"recompute"``. Returns :data:`_ENTROPY_FIELDS` with ``status``,
    ``path``, ``reason``, ``m_given`` and ``m_source``; a failure is reported, never raised.
    """
    from .entropy.pipeline import run_entropy
    from .runs import default_entropy_out

    base = {"status": "not computed", "path": None, "reason": None, "m_given": m_given,
            "m_source": m_source}
    if mode is False:
        return {**base, "reason": "entropy: false in the config; " + _ENABLE_ENTROPY}
    if not may_write:
        return {**base, "reason": "the diagnosis has no output location (diagnose_out, "
                                  "out, or the run folder's diagnose/)"}
    regime = report["sieve"]["regime"]
    if cache.trajectory_files is None:
        return {**base, "reason": "no geometry: the encode cache holds labels only. "
                                  + _ENABLE_ENTROPY}
    if regime != "exchangeable" and m_given is None:
        return {**base, "reason": "no m given: the sieve finds the element "
                                  "non-exchangeable, so S_loc is reported at a given "
                                  "neighbour count. " + _ENABLE_ENTROPY}
    rep_window = report["report_window"]
    sv = report["sieve"]
    files = cache.trajectory_files
    want = {"probs_file": Path(cache.probs_path).name,
            "cache_key": cache.recorded["cache_key"],
            "traj_files": [Path(f).name for f in files.paths],
            "traj_start": cache.traj_start, "window": list(rep_window),
            "sieve_frames": sv["frames"], "sieve_window": sv["window"],
            "sieve_thresh": sv["threshold"], "sieve_floor_J": sv["floor_J_per_K_mol"],
            "regime": regime, "m": m_given, "n_frames": int(cache.n_frames)}
    target = default_entropy_out(cache.run_dir, cache.element)
    stale = None
    if target is not None and Path(target).is_file() and mode != "recompute":
        try:
            data = json.loads(Path(target).read_text())
            stale = _entropy_mismatch(data, want)
        except (OSError, ValueError) as exc:
            stale = f"it does not read as JSON ({exc})"
        if stale is None:
            return {**base, **_entropy_fields(data, target), "status": "reused",
                    "m_given": m_given,
                    "m_source": m_source or data.get("m_source"),
                    "reason": "an entropy report for the same labels file and "
                              "cache_key, start, trajectory file names and frame "
                              "count, report window, m and sieve settings was there "
                              "(--recompute-entropy, or entropy: recompute, computes "
                              "it again)"}
    # without `out`, and without an m the spec supplies (so the report records m_source "spec")
    ent_cfg = {k: v for k, v in config.items() if k not in ("out", "m")}
    if m_source == "config":
        ent_cfg["m"] = m_given
    try:
        # the open cache: nothing is read a second time
        data = run_entropy(ent_cfg, spec=spec, phase=phase, cache=cache)
    except Exception as exc:
        log.warning("diagnose: the entropy was not computed: %s: %s",
                    type(exc).__name__, exc)
        return {**base, "status": "failed",
                "reason": f"run_entropy failed: {type(exc).__name__}: {exc}"}
    why = ("recomputed (--recompute-entropy / entropy: recompute)" if mode == "recompute"
           else None if stale is None else f"the report there was not reused: {stale}")
    if data.get("written_to") is None:
        why = ((why + "; ") if why else "") + (
            "not written: the run folder has no entropy/ folder")
    return {**base, **_entropy_fields(data, data.get("written_to")),
            "status": "computed", "m_given": m_given,
            # run_entropy saw the m as a config key; this is where it came from
            "m_source": m_source or data.get("m_source"), "reason": why}


#: How to switch the eigenvalue check on, quoted wherever it is reported as not run.
_ENABLE_LAG_SCAN = ("add lag_scan: {lag_min: <training lag in frames>} to the config "
                    "(with dt_ps, or timestep_fs in the system spec) to evaluate it")


#: Config keys that no longer exist, refused with where their information went.
_REMOVED_KEYS = {
    "dead_occupancy": ("renamed rare_occupancy (the argmax occupancy below which a state "
                       "is reported as rare in the state table)"),
    "dead_states_fail": ("removed: a rarely occupied state is information in the state "
                         "table (states.rare_states), never a gate check, so there is "
                         "nothing to make strict"),
    "gap_warn": ("renamed gap_max: the spectral-gap check now fails a run (a ratio of "
                 "consecutive implied timescales above gap_max, default 200) instead of "
                 "warning; 0 or null switches it off"),
}


def _refuse_removed_keys(config: dict) -> None:
    """``ValueError`` naming every removed key the config still carries."""
    found = [k for k in _REMOVED_KEYS if k in config]
    if found:
        raise ValueError("; ".join(f"{k} is no longer a diagnose key: {_REMOVED_KEYS[k]}"
                                   for k in found))


def _g(values) -> str:
    """One number as is, several as a bracketed list, so two lists in a row stay apart."""
    vals = [f"{x:.3g}" for x in values]
    return vals[0] if len(vals) == 1 else f"[{', '.join(vals)}]"


def _spectral_gap_check(report: dict, gap_max: float | None) -> dict:
    """The ``spectral_gap`` check: failed when a ratio of consecutive implied timescales on the
    lag scan's first row exceeds ``gap_max``
    (:func:`~entrovamp.states.transition.spectral_gap_test`).

    ``not run`` without a lag scan, ``not applicable`` when no ratio is defined (always at
    K <= 2), off with ``gap_max = None``. An infinite timescale is null in the JSON.
    """
    from .states.transition import implied_timescales, spectral_gap_test

    scan, K = report.get("lag_scan"), report["K"]
    if scan is None:
        return {"status": "not run", "gap_max": gap_max,
                "reason": f"no lag_scan block, so there are no eigenvalues at the "
                          f"training lag to read the implied timescales from; "
                          f"{_ENABLE_LAG_SCAN}"}
    row = np.asarray(scan["eig"][0], dtype=float)
    lag, lag_ps = int(scan["lags_frames"][0]), float(scan["lags_ps"][0])
    n = report.get("n_frames_cached")
    train = (report.get("markov_by_window") or {}).get("training_lag")
    # the scan does not start at the training lag, so neither does this test
    off_lag = ("" if train is None or int(train) == lag else
               f"; lag_min = {lag} frames is not the training lag {train} "
               f"(training_config.yaml), so the test reads lag_min")

    def listed(x):
        return [float(v) if np.isfinite(v) else None for v in x]

    t_ps = implied_timescales(row, lag_ps)
    test = spectral_gap_test(row, gap_max)
    left = test["n_left_out"]
    left_txt = ("" if not left else
                f"; {left} eigenvalue(s) at or below 0 (or not finite) have no "
                f"timescale and are left out (a negative one is the oversplit check's "
                f"business)")
    largest = test["largest_ratio"]
    out = {"gap_max": gap_max, "lag_frames": lag, "lag_ps": lag_ps,
           "training_lag": train, "frames": None if n is None else [0, int(n)],
           "eigenvalues": listed(row),
           "timescales_frames": listed(implied_timescales(row, lag)),
           "timescales_ps": listed(t_ps),
           "ratios": [None if x is None else listed([x])[0] for x in test["ratios"]],
           "largest_ratio": None if largest is None else listed([largest])[0],
           "gap_index": test["gap_index"], "n_left_out": left,
           "n_infinite": test["n_infinite"]}
    if test["why"] is not None:
        return {"status": "not applicable",
                "reason": f"{test['why']}; nothing to compare{off_lag}", **out}
    r, i = test["largest_ratio"], test["gap_index"]
    if gap_max is None:
        return {"status": "passed",
                "reason": (f"gap_max 0: check off (largest consecutive timescale ratio "
                           f"{r:.3g}){left_txt}{off_lag}"), **out}
    if test["passes"]:
        return {"status": "passed",
                "reason": (f"largest consecutive timescale ratio {r:.3g} <= gap_max "
                           f"{gap_max:g} (t_{i}/t_{i + 1} at lag {lag_ps:.3g} ps)"
                           f"{left_txt}{off_lag}"), **out}
    if np.isinf(r):
        return {"status": "failed",
                "reason": (f"t_{i} is infinite (lambda_{i} = {row[i - 1]:.6g} >= 1: a "
                           f"process that does not decay, the chain never crosses "
                           f"between some of its states) and t_{i + 1} = "
                           f"{t_ps[i - 1]:.3g} ps: an infinite ratio of consecutive "
                           f"timescales, above gap_max = {gap_max:g}; the eigenvalues "
                           f"above the gap support {i} states; use K <= {i}. gap_max: 0 "
                           f"switches this check off{left_txt}{off_lag}"),
                **out}
    # t_ps[0] is t_2, so t_i is t_ps[i - 2]
    return {"status": "failed",
            "reason": (f"a spectral gap of {r:.3g} between t_{i} = {t_ps[i - 2]:.3g} ps "
                       f"and t_{i + 1} = {t_ps[i - 1]:.3g} ps: the model resolves "
                       f"processes more than gap_max = {gap_max:g} times faster than its "
                       f"slow ones; the eigenvalues above the gap support {i} states; "
                       f"use K <= {i}. gap_max: 0 switches this check off"
                       f"{left_txt}{off_lag}"),
            **out}


def _gap_source(check: dict) -> str:
    """Where the timescales were read: the lag scan's first row, its frames and lag."""
    frames = ("every cached frame" if check.get("frames") is None else
              f"every cached frame [{check['frames'][0]}, {check['frames'][1]})")
    return (f"from the lag scan's first row: {frames}, lag = {check['lag_frames']} "
            f"frames = {check['lag_ps']:.3g} ps")


def _gap_summary(check: dict, K: int, fmt: str) -> str:
    """``t_2..t_K = [...] ps``, the ratios and the largest, or that there is nothing to compare."""
    names = "implied timescale t_2" if K == 2 else f"implied timescales t_2..t_{K}"
    # the JSON keeps an infinite timescale (lambda >= 1) as null: show it as inf
    lam = check["eigenvalues"][1:]
    inf = [x is not None and x >= 1 for x in lam]
    tl = ["inf" if i else "n/a" if t is None else format(t, fmt)
          for t, i in zip(check["timescales_ps"], inf)]
    ts = ", ".join(tl)
    if check["status"] == "not applicable":
        return f"{names} = [{ts}] ps, no ratio to judge (not applicable)"
    ratios = ", ".join(
        f"{x:.3g}" if x is not None else
        "inf" if inf[j] and tl[j + 1] not in ("inf", "n/a") else "n/a"
        for j, x in enumerate(check["ratios"]))
    largest = ("inf" if check["largest_ratio"] is None
               else f"{check['largest_ratio']:.3g}")
    limit = ("check off: gap_max 0" if check["gap_max"] is None
             else f"limit gap_max {check['gap_max']:g}")
    return (f"{names} = [{ts}] ps, ratios t_i/t_i+1 = [{ratios}], largest "
            f"{largest} after lambda_{check['gap_index']} ({limit})")


#: The own-motion check's defaults: the theta cut (the null 0.5 plus a caged atom's
#: libration), the share of atoms a Wyckoff site's committed owners reach, and the fewest
#: independent crossings for which a pair's theta is trusted.
OWN_MOTION_CUT = 0.55
OWN_MOTION_WYCKOFF_FRAC = 0.20
OWN_MOTION_N_MIN = 300
#: Atoms per block when the displacement is computed: bounds memory, changes nothing.
_OWN_MOTION_ATOM_BLOCK = 32
_OWN_MOTION_DISPLACEMENT = (
    "framework-frame net displacement |u(t + W) - u(t)| of each atom, u the path "
    "unwrapped from its frame-to-frame steps, each wrapped to the minimum image in the "
    "cell of the first frame; every cached frame, every atom of the element")
_ENABLE_OWN_MOTION = ("name the trajectory the labels were encoded from (traj_file: "
                      "its files in order, and traj_start when the encoding began "
                      "later) to run it")


def _number_in(value, lo: float, hi: float, what: str) -> float:
    """``value`` as a finite float in the open interval (lo, hi), or ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    v = float(value)
    if not (np.isfinite(v) and lo < v < hi):
        raise ValueError(f"{what} must lie in ({lo:g}, {hi:g}), got {value!r}")
    return v


def _check_own_motion_keys(config: dict) -> None:
    """Refuse a malformed own-motion key before any cache is read."""
    if config.get("own_motion_window_ps") not in (None, 0):
        _number_in(config["own_motion_window_ps"], 0.0, float("inf"),
                   "own_motion_window_ps")
    if config.get("own_motion_cut") is not None:
        _number_in(config["own_motion_cut"], 0.0, 1.0, "own_motion_cut")
    if config.get("own_motion_wyckoff_frac") is not None:
        _number_in(config["own_motion_wyckoff_frac"], 0.0, 1.0 + 1e-12,
                   "own_motion_wyckoff_frac")


def _own_motion_settings(config: dict, spec, phase: str | None, element: str,
                         dt_ps: float | None) -> dict:
    """Whether the own-motion check runs for ``element``, and with what: the window is the
    config's ``own_motion_window_ps`` when present, else the spec's (0 or absent: off),
    converted to frames with the frame spacing."""
    if "own_motion_window_ps" in config:
        window_ps = config["own_motion_window_ps"]
        why = "own_motion_window_ps is 0 or null in the config"
        source = "the config"
    else:
        window_ps = (None if spec is None
                     else spec.own_motion_window_ps_for(phase, element))
        why = (f"no own_motion_window_ps for {element} in the system spec"
               if window_ps is None else
               f"own_motion_window_ps for {element} is 0 in the system spec")
        source = "the system spec"
    out = {"element": element,
           "theta_cut": float(config.get("own_motion_cut") or OWN_MOTION_CUT),
           "wyckoff_frac": float(config.get("own_motion_wyckoff_frac")
                                 or OWN_MOTION_WYCKOFF_FRAC),
           "n_min": OWN_MOTION_N_MIN}
    if not window_ps:
        # switched off by a 0 or null, or never switched on
        return {**out, "off": True, "reason": why,
                "switched_off": source == "the config" or window_ps is not None}
    if dt_ps is None:
        raise ValueError("the own-motion check needs the frame spacing to turn "
                         "own_motion_window_ps into frames: set dt_ps in the config or "
                         "timestep_fs in the system spec")
    frames = int(round(float(window_ps) / float(dt_ps)))
    if frames < 2:
        raise ValueError(
            f"own_motion_window_ps = {window_ps:g} ps is {frames} frame(s) at a frame "
            f"spacing of {dt_ps:g} ps; the window must be at least 2 frames")
    return {**out, "off": False, "window_ps": float(window_ps),
            "window_frames": frames, "dt_ps": float(dt_ps), "window_from": source}


def _own_motion(cache: EncodeCache, settings: dict) -> dict:
    """The own-motion test (:mod:`entrovamp.states.own_motion`) on every cached frame, label
    row ``t`` paired with frame ``traj_start + t``. ``status`` is ``"ran"``, ``"not
    applicable"`` at K = 1, or ``"not run"`` without a trajectory or when the window does not
    fit in it (it is not clamped)."""
    import time

    from .states.own_motion import own_motion_from_displacement, window_displacement

    out = dict(settings)
    if settings.get("off"):
        return out
    n, W = int(cache.n_frames), int(settings["window_frames"])
    out.update(frames=[0, n], traj_start=cache.traj_start,
               displacement=_OWN_MOTION_DISPLACEMENT)
    if cache.K <= 1:
        out.update(status="not applicable", K=int(cache.K),
                   reason="K = 1: no pair of states")
        return out
    if cache.trajectory_files is None:
        out.update(status="not run",
                   reason=f"no trajectory: the encode cache holds labels only, and the "
                          f"test reads each atom's displacement; {_ENABLE_OWN_MOTION}")
        return out
    if not 2 <= W <= n - 2:
        out.update(status="not run",
                   reason=f"the window of {W} frames does not fit in the {n} cached "
                          f"frames")
        return out
    t0 = time.time()
    labels = cache.states
    if cache.K <= np.iinfo(np.int8).max:
        labels = labels.astype(np.int8)        # the same labels, an eighth of the bytes
    D = window_displacement(cache.element_positions(np.float32), cache.cell[:1], W,
                            atom_block=_OWN_MOTION_ATOM_BLOCK)
    res = own_motion_from_displacement(labels, D, W, theta_cut=settings["theta_cut"],
                                       n_min=settings["n_min"],
                                       wyckoff_frac=settings["wyckoff_frac"])
    del D

    def listed(m):
        return [[None if not np.isfinite(x) else float(x) for x in row] for row in m]

    out.update(status="ran", K=int(res["K"]), n_atoms=int(labels.shape[1]),
               theta=listed(res["theta"]),
               n_events=[[int(x) for x in row] for row in res["n_events"]],
               commit_thr=float(res["commit_thr"]), owners=res["owners"],
               is_wyckoff=[bool(x) for x in res["is_wyckoff"]],
               wyckoff_ids=res["wyckoff_ids"],
               merge_pairs=[[int(i), int(j), t] for i, j, t in res["merge_pairs"]],
               guard_pairs=[[int(i), int(j), t] for i, j, t in res["guard_pairs"]],
               components=[[int(x) for x in g] for g in res["blocks"]],
               M=int(res["M"]), wall_s=time.time() - t0)
    out.update(_deciding(out))
    return out


def _deciding(om: dict) -> dict:
    """The deciding pair with the smallest theta (neither guard-kept nor below ``n_min``
    crossings) as ``[i, j, theta, crossings]`` and its margin to the cut, or None."""
    K, th, nev, wy = om["K"], om["theta"], om["n_events"], set(om["wyckoff_ids"])
    cands = [(th[i][j], i, j, nev[i][j]) for i in range(K) for j in range(i + 1, K)
             if th[i][j] is not None and nev[i][j] >= om["n_min"]
             and not (i in wy and j in wy)]
    if not cands:
        return {"deciding_pair": None, "deciding_margin": None}
    t, i, j, n = min(cands)
    return {"deciding_pair": [i, j, t, n], "deciding_margin": t - om["theta_cut"]}


def own_motion_report(config: dict, spec=None, phase: str | None = None) -> dict:
    """The own-motion check alone for a diagnose config: ``{"own_motion": <block>, "check":
    <gate check>}``, as :func:`run_diagnose` would report them."""
    _check_own_motion_keys(config)
    cache = open_encode_cache(config)
    settings = _own_motion_settings(config, spec, phase, cache.element,
                                    _frame_spacing(config, spec))
    block = _own_motion(cache, settings)
    return {"own_motion": block, "check": _own_motion_check({"own_motion": block})}


def _pairs_text(pairs) -> str:
    return ", ".join(f"{i}-{j} (theta={t:.4f})" for i, j, t in pairs)


def _own_motion_check(report: dict) -> dict:
    """The ``own_motion`` check: failed when the test merges states into fewer than K.

    ``passed`` with ``off`` true where it is not switched on, ``not run`` without a
    trajectory, ``not applicable`` at K = 1.
    """
    om = report.get("own_motion")
    if om is None or om.get("off"):
        why = "not switched on" if om is None else om["reason"]
        return {"status": "passed", "off": True,
                "switched_off": bool(om and om.get("switched_off")),
                "reason": f"check off: {why}"}
    keep = {k: om[k] for k in ("window_ps", "window_frames", "theta_cut") if k in om}
    if om["status"] == "not run":
        return {"status": "not run", "reason": om["reason"], **keep}
    if om["status"] == "not applicable" or om["K"] <= 1:
        return {"status": "not applicable", "reason": "K = 1: no pair of states", **keep}
    K, M = om["K"], om["M"]
    dec = _deciding(om)
    keep.update(M=M, components=om["components"], merge_pairs=om["merge_pairs"],
                guard_pairs=om["guard_pairs"], **dec)
    cut = f"{om['theta_cut']:g}"
    blocks = ", ".join("{" + ",".join(map(str, g)) + "}" for g in om["components"])
    if M == 1:
        return {"status": "failed",
                "reason": (f"single state: all K={K} merge (merged theta<{cut}: "
                           f"{_pairs_text(om['merge_pairs'])}; no two of them are "
                           f"Wyckoff sites): no distinct site, no configurational "
                           f"entropy"), **keep}
    if M < K:
        return {"status": "failed",
                "reason": (f"over-split: K={K} -> {M} states {blocks} (merged "
                           f"theta<{cut}: {_pairs_text(om['merge_pairs'])}); try "
                           f"K={M}"), **keep}
    th, nev, n_min = om["theta"], om["n_events"], om["n_min"]
    thin = [(i, j, th[i][j]) for i in range(K) for j in range(i + 1, K)
            if th[i][j] is not None and th[i][j] < om["theta_cut"] and nev[i][j] < n_min]
    if not om["guard_pairs"] and not thin:
        why = f" (theta>={cut} on every pair with a theta)"
    else:
        why = ""
        if om["guard_pairs"]:
            why += (f"; theta<{cut} kept by the Wyckoff guard (both states Wyckoff "
                    f"sites): {_pairs_text(om['guard_pairs'])}")
        if thin:
            why += (f"; theta<{cut} on fewer than n_min = {n_min} crossings, not "
                    f"trusted: {_pairs_text(thin)}")
    if dec["deciding_pair"] is not None:
        i, j, t, n = dec["deciding_pair"]
        why += (f"; closest deciding pair {i}-{j} (theta={t:.4f}, "
                f"{dec['deciding_margin']:.4f} above the cut, {n} crossings)")
    return {"status": "passed",
            "reason": f"K={K}: {K} distinct states, no over-split{why}", **keep}


def _gate(report: dict, gap_max: float | None = GAP_MAX) -> dict:
    """Every check behind ``usable`` (``oversplit``, ``confidence``, ``spectral_gap``,
    ``own_motion``), each ``passed``, ``failed``, ``not run`` or ``not applicable`` with a
    reason; the run passes when no check that ran failed. Without a ``lag_scan`` block the
    eigenvalue checks are ``not run``, never ``passed``.
    """
    conf, scan = report["confidence"], report.get("lag_scan")
    checks: dict = {}
    if scan is None:
        checks["oversplit"] = {
            "status": "not run",
            "reason": f"no lag_scan block, so the eigenvalue rule was not evaluated; "
                      f"{_ENABLE_LAG_SCAN}"}
    else:
        where = (f"{scan['n_lags_below_thresh']} of the {scan['n_lags_upto_tmax']} "
                 f"scanned lags <= {scan['tmax_ps']:.3g} ps")
        if scan["oversplit"]:
            checks["oversplit"] = {
                "status": "failed",
                "reason": (f"lambda_K falls below {scan['thresh']:.3g} at {where}, "
                           f"reaching {scan['min_eig']:.3f} at "
                           f"{scan['min_eig_lag_ps']:.3g} ps: a smaller K is indicated")}
        else:
            checks["oversplit"] = {
                "status": "passed",
                "reason": (f"lambda_K stays >= {scan['thresh']:.3g} at all "
                           f"{scan['n_lags_upto_tmax']} scanned lags <= "
                           f"{scan['tmax_ps']:.3g} ps (min {scan['min_eig']:.3f})")}
    if conf["passes"]:
        if report["K"] <= 1:
            why = "K = 1: nothing to commit to"
        elif conf["conf_thresh"] == 0:
            why = f"conf_thresh 0: check off (c_norm {conf['c_norm']:.3f})"
        else:
            why = f"c_norm {conf['c_norm']:.3f} >= conf_thresh {conf['conf_thresh']:.3g}"
        checks["confidence"] = {"status": "passed", "reason": why}
    else:
        checks["confidence"] = {"status": "failed", "reason": conf["reason"]}
    checks["spectral_gap"] = _spectral_gap_check(report, gap_max)
    checks["own_motion"] = _own_motion_check(report)
    failed = [name for name, c in checks.items() if c["status"] == "failed"]
    not_run = [name for name, c in checks.items() if c["status"] == "not run"]
    return {"passes": not failed, "failed": failed, "not_run": not_run,
            "checks": checks}


def _check_figures(value, key: str = "figures") -> bool:
    """A boolean switch (``figures``, ``log``): True when absent or null."""
    if value is None:
        return True
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false, got {value!r}")
    return value


def _ck_test(report: dict, cache: EncodeCache) -> dict:
    """The Chapman-Kolmogorov test of the soft transition matrix on every frame of the report
    window, for the CK figure, at the training lag, else the lag scan's ``lag_min``."""
    from .states.transition import CK_N_MAX, chapman_kolmogorov

    scan = report.get("lag_scan")
    lag, _ = _training_lag(cache)
    source = "the training lag (data.lag of training_config.yaml)"
    if lag is None and scan is not None:
        lag, source = int(scan["lags_frames"][0]), "lag_scan.lag_min"
    if lag is None:
        return {"status": "not run",
                "reason": "no lag: the config has no lag_scan block and the run folder "
                          "no training_config.yaml with data.lag"}
    rep = report["windows"]["report"]
    a, b = int(rep["start"]), int(rep["stop"])
    ck = chapman_kolmogorov(cache.probabilities[a:b], lag, CK_N_MAX)
    if len(ck["ns"]) == 0:
        return {"status": "not run", "lag_frames": lag,
                "reason": f"the report window's {b - a} frames are not longer than the "
                          f"lag ({lag} frames)"}
    dt_ps = (report.get("trajectory") or {}).get("dt_ps")
    est, pred = ck["estimated"], ck["predicted"]
    # as the lag scan warns: several trajectories end to end are read as one
    lengths = cache.traj_lengths
    warning = None
    if lengths is not None and len(lengths) > 1:
        warning = (f"the encode cache holds {len(lengths)} trajectories end to end; the "
                   f"CK test treats them as one, so lagged pairs that cross a trajectory "
                   f"boundary enter T(n tau) and T(tau)")
        warnings.warn(warning, stacklevel=2)
    return {"status": "ran", "lag_frames": lag, "lag_from": source, "dt_ps": dt_ps,
            "warning": warning,
            "lag_ps": None if dt_ps is None else lag * dt_ps,
            "window": "report", "frames": [a, b], "stride_applied": False,
            "ns": [int(n) for n in ck["ns"]],
            "lags_frames": [int(n) * lag for n in ck["ns"]],
            "estimated": est.tolist(), "predicted": pred.tolist(),
            "max_abs_difference": float(np.abs(est - pred).max()),
            "note": "soft T(n tau) estimated on the window against T(tau)^n predicted "
                    "from the Markov model at tau, n = 1 .. CK_N_MAX"}


def figure_data(report: dict, cache: EncodeCache, only=None) -> tuple[dict, dict | None,
                                                                      dict]:
    """``(json_keys, per_atom, skipped)``: what the figures read that the diagnosis does not
    otherwise hold (``per_atom_states``, ``populations_by_time``, ``ck_test``), the per-atom
    image, and the reasons of failed computations; never raises. ``only`` restricts the keys.
    """
    from . import diagnose_figures as df

    want = only or ("per_atom_states", "populations_by_time", "ck_test")
    out, skipped, pa = {}, {}, None

    def failed(exc):
        return f"its data could not be computed: {type(exc).__name__}: {exc}"
    if "per_atom_states" in want:
        try:
            pa = df.per_atom_states(cache.states, cache.K)
            out["per_atom_states"] = df.per_atom_summary(pa)
        except Exception as exc:
            pa, skipped["per_atom_states"] = None, failed(exc)
    if "populations_by_time" in want:
        try:
            out["populations_by_time"] = df.populations_by_time(
                cache.states, cache.probabilities, cache.K)
        except Exception as exc:
            skipped["state_populations"] = failed(exc)
    if "ck_test" in want:
        try:
            out["ck_test"] = _ck_test(report, cache)
        except Exception as exc:
            skipped["ck_test"] = failed(exc)
    return out, pa, skipped


def _figures(report: dict, cache: EncodeCache, out: Path) -> dict:
    """Compute the figures' data into ``report`` and draw them beside ``out``; never raises."""
    try:
        from . import diagnose_figures as df
        extra, pa, skipped = figure_data(report, cache)
        report.update(extra)
        return df.draw_figures(report, out, per_atom=pa, skipped=skipped)
    except Exception as exc:
        log.warning("diagnose: no figures: %s: %s", type(exc).__name__, exc)
        return {"written": [], "skipped": {"all": f"figures failed: "
                                                  f"{type(exc).__name__}: {exc}"}}


def run_diagnose(config: dict, spec=None, phase: str | None = None) -> dict:
    """Read an encode cache and report whether its states are usable.

    Takes the same config as ``entropy`` plus the diagnose keys (``rare_occupancy``,
    ``diagnose_out``, ``traj_npz``/``traj_root``, ``lag_scan`` with ``dt_ps``, ``conf_thresh``,
    ``gap_max``, the own-motion keys, ``figures``, ``log``, ``entropy``; docs/contract.md,
    "diagnose").
    ``usable`` is ``gate.passes`` (:func:`_gate`). The output is ``diagnose_out``, else
    ``diagnose/<basename of out>``, else the run folder's ``diagnose/diagnosis.json`` when it has
    ``diagnose/``, else none; never ``out`` itself. ``diagnosis.log`` and the figures go beside it.
    """
    from .states.transition import check_conf_thresh, check_gap_max, check_rare_occupancy

    if config.get("run_dir") is None:
        raise ConfigKeyError("diagnose config must specify run_dir")
    # refused before the cache is read, as run_entropy does
    sieve_thresholds(config.get("sieve_thresh"), config.get("sieve_floor_J"))
    _refuse_removed_keys(config)
    conf_thresh = check_conf_thresh(config.get("conf_thresh"))
    # absent: the default; 0 or null: off
    gap_max = check_gap_max(config.get("gap_max", GAP_MAX))
    rare_occupancy = check_rare_occupancy(config.get("rare_occupancy"))
    _check_own_motion_keys(config)
    figures = _check_figures(config.get("figures"))
    write_log = _check_figures(config.get("log"), "log")
    entropy_mode = _check_entropy(config.get("entropy"))
    scan_settings = _lag_scan_settings(config, spec)
    cache = open_encode_cache(config)
    defaults = spec_defaults(spec, phase, cache.element)
    if "sieve_frac" in config:
        defaults.pop("sieve_frames", None)
    if "start_frac" in config or "skip_frames" in config:
        defaults.pop("start_frac", None)
        defaults.pop("skip_frames", None)
    # m as run_entropy reads it: the config's, else the spec's first shell (`m: null` states none)
    if config.get("m") is not None:
        m_given, m_source = config["m"], "config"
    elif defaults.get("m") is not None:
        m_given, m_source = defaults["m"], "spec"
    else:
        m_given, m_source = None, None
    config = {**defaults, **config}

    n = cache.n_frames
    window = select_window(n, start_frac=config.get("start_frac", 0.3),
                           stride=config.get("stride", 1),
                           skip_frames=config.get("skip_frames"))
    states = cache.states[window]
    probs = cache.probabilities[window]

    sieve_frames = config.get("sieve_frames")
    if sieve_frames is None and config.get("sieve_frac") is not None:
        sieve_frames = max(1, int(round(float(config["sieve_frac"]) * n)))
    if sieve_frames is None:
        # no default decision window, as in run_entropy: judged on the report window, and said
        sieve = _sieve(states, cache.K, config.get("sieve_thresh"),
                       config.get("sieve_floor_J"))
        sieve["window"] = "report"
        sieve["warning"] = ("no sieve_frames/sieve_frac in the config and none in the "
                            "system spec, so the verdict below was made on the REPORT "
                            "window, which is not the published protocol")
    else:
        count = int(sieve_frames)
        if not 0 < count <= n:
            raise ValueError(
                f"sieve_frames={count} must be within 1..{n} (the cache holds {n} "
                f"frames); the decision window cannot exceed the trajectory")
        sieve = _sieve(cache.states[:count], cache.K, config.get("sieve_thresh"),
                       config.get("sieve_floor_J"))
        sieve["window"] = "separate"

    report = {
        "run_dir": str(config["run_dir"]),
        "probs_file": str(cache.probs_path),
        "element": cache.element,
        "frozen_elements": cache.frozen_elements,
        "K": cache.K,
        "N": int(states.shape[1]),
        "n_frames_cached": n,
        "report_window": [window.start, window.stop, window.step],
        "n_frames_reported": int(len(range(*window.indices(n)))),
        "checkpoint": _checkpoint(Path(cache.run_dir), cache.recorded["checkpoint"],
                                  config.get("checkpoint")),
        "states": _occupancy(states, probs, cache.K,
                             rare_occupancy),
        "confidence": _confidence(states, probs, cache.K, conf_thresh),
        "sieve": sieve,
        "cn": _cn_diagnostic(cache, window, config, phase, spec),
    }
    dt_ps = scan_settings[1] if scan_settings is not None else _frame_spacing(config,
                                                                              spec)
    report["run_folder"] = str(run_folder(cache.run_dir))
    report["provenance"] = _provenance()
    report["trajectory"] = _trajectory(cache, dt_ps)
    report["model"] = {
        "elements": {el: {"N": nk[0], "K": nk[1]}
                     for el, nk in cache.element_shapes.items()},
        "encoded_with": cache.recorded["checkpoint"]}
    report["windows"] = _windows(n, window, sieve, dt_ps)
    if scan_settings is not None:
        report["lag_scan"] = _lag_scan(cache, *scan_settings)
        report["markov_by_window"] = _markov_by_window(
            cache, report["windows"], int(scan_settings[0]["lag_min"]), dt_ps)
        # at the scan's first lag, on every frame of the report window (no stride)
        span = list(window.indices(n)[:2])
        report["states"]["persistence"] = _persistence(
            cache.states[span[0]:span[1]], cache.K, int(scan_settings[0]["lag_min"]),
            dt_ps, span, cache.traj_lengths)
    report["own_motion"] = _own_motion(
        cache, _own_motion_settings(config, spec, phase, cache.element, dt_ps))
    report["gate"] = _gate(report, gap_max)
    if report["own_motion"].get("off"):
        # off: its reason is in gate.checks.own_motion
        del report["own_motion"]
    report["usable"] = report["gate"]["passes"]

    out = config.get("diagnose_out")
    if out is None and config.get("out"):
        # never config["out"] itself, the entropy report a figure reads; only its basename
        out = Path("diagnose") / Path(config["out"]).name
    if out is None:
        # the run folder's diagnose/, when the run has one (an archive's does not)
        out = default_diagnose_out(cache.run_dir)
    report["entropy"] = _entropy(config, spec, phase, cache, report, entropy_mode,
                                 m_given, m_source,
                                 may_write=bool(out))
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # beside the JSON, before it is written, so that it lists them
        report["figures"] = (_figures(report, cache, out) if figures else
                             {"off": True, "written": [], "skipped": {}})
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        report["written_to"] = str(out)
        # rendered from the same dict as the JSON
        if write_log:
            report["log_written_to"] = str(out.with_suffix(".log"))
            out.with_suffix(".log").write_text(format_diagnosis_log(report) + "\n")
    return report


def _not_run(gate: dict) -> list:
    return [k for k, c in gate["checks"].items() if c["status"] == "not run"]


def _undecided(report: dict) -> tuple[list, list]:
    """``(off, not_applicable)``: the checks that passed without deciding. Off: switched off by
    a 0 or null (``own_motion`` never switched on is not listed); not applicable: the
    spectral gap at K >= 3 with no ratio."""
    checks = report["gate"]["checks"]
    conf, gap, K = report.get("confidence") or {}, checks.get("spectral_gap") or {}, report["K"]
    off = []
    if K > 1 and conf.get("conf_thresh") == 0:
        off.append("confidence")
    if gap.get("status") == "passed" and gap.get("gap_max", 0) is None:
        off.append("spectral_gap")
    na = ["spectral_gap"] if gap.get("status") == "not applicable" and K >= 3 else []
    # own_motion: named only where a 0 or null switched it off
    if (checks.get("own_motion") or {}).get("switched_off"):
        off.append("own_motion")
    return off, na


def verdict_line(report: dict, short: bool = True) -> str:
    """The verdict in one line, naming every check that did not decide (not run, off, not
    applicable); ``short`` is the command's form, else the one ``diagnosis.log`` prints."""
    gate = report["gate"]
    skipped = _not_run(gate)
    off, na = _undecided(report)
    notes = [f"{label}: {', '.join(names)}" for label, names in
             (("not run", skipped), ("off", off), ("not applicable", na)) if names]
    # the checks whose absence the verdict states in words, not only in the note
    missing = [words for name, words in (("oversplit", "over-splitting"),
                                         ("own_motion", "own motion")) if name in skipped]
    unchecked = " and ".join(missing)
    was = "was" if len(missing) == 1 else "were"
    if gate["passes"]:
        if unchecked:
            head = (f"usable, but {unchecked} {was} NOT checked" if short
                    else f"USABLE, {unchecked} NOT CHECKED")
        else:
            head = ("usable: every check that ran passed" if short
                    else "USABLE -- every check that ran passed")
    else:
        failed = ", ".join(gate["failed"])
        head = (f"NOT USABLE: failed {failed}" if short
                else f"NOT USABLE -- failed: {failed}")
        if unchecked:
            head += (f", and {unchecked} {was} NOT checked" if short
                     else f"; {unchecked} NOT CHECKED")
    return head + (f" ({'; '.join(notes)})" if notes else "")


def _gap_lines(report: dict, indent: str = "  ") -> list[str]:
    """The ``spectral_gap`` check's timescales and ratios, and its reason when it fails."""
    check = ((report.get("gate") or {}).get("checks") or {}).get("spectral_gap")
    K = report["K"]
    if not check or check["status"] == "not run" or K <= 1:
        return []
    out = [f"{indent}spectral gap {_gap_source(check)} (the Markov block is on the "
           f"report window and can differ): {_gap_summary(check, K, '.3g')}"]
    if check["status"] == "failed":
        out.append(f"  SPECTRAL GAP: {check['reason']}.")
    return out


def format_diagnosis(report: dict) -> str:
    """The short human-readable form -- what a user reads before the JSON."""
    st, sv, cn = report["states"], report["sieve"], report["cn"]
    lines = [
        (f"element {report['element']}  K = {report['K']}  N = {report['N']}  "
         f"frames {report['n_frames_reported']} of {report['n_frames_cached']} "
         f"(report window {report['report_window']})"),
        (f"checkpoint: {report['checkpoint']['name']} "
         f"loss {report['checkpoint']['loss']}"),
        "state occupancy (argmax | soft"
        + (" | stay@lag" if st.get("persistence") else "") + "):",
    ]
    pers = (st.get("persistence") or {}).get("values")
    for k in range(report["K"]):
        soft = st["soft_weight"][k] if st["soft_weight"] else float("nan")
        flag = "  <-- rare" if k in st["rare_states"] else ""
        stay = "" if pers is None else f" | {_stay(pers[k]):>8s}"
        lines.append(f"  state {k}: {st['occupancy'][k]:8.5f} | {soft:8.5f}{stay}{flag}")
    if pers is not None:
        p = st["persistence"]
        lines.append(f"  (stay@lag: the fraction of a state's atoms in the same state "
                     f"{p['lag_frames']} frames later, the lag scan's first lag)")
    lines += [f"  {line}" for line in _rare_lines(st)]
    if not st["rare_states"]:
        lines.append(f"all {report['K']} states occupied above "
                     f"{st['rare_threshold']:.3g} (min {st['min_occupancy']:.5f})")
    conf = report.get("confidence")
    if conf:
        if conf["conf_thresh"] == 0:
            gate = "check off: conf_thresh 0"
        else:
            gate = (f"{'passes' if conf['passes'] else 'FAILS'} conf_thresh "
                    f"{conf['conf_thresh']:.3g}"
                    f"{' (default)' if conf['default'] else ''}")
        lead = "confidence" if conf["passes"] else "LOW CONFIDENCE"
        lines.append(f"{lead}: c_norm {conf['c_norm']:.3f} (raw median max-probability "
                     f"{conf['conf_med']:.3f}) on {conf['n_mobile']} mobile atom(s), "
                     f"{gate}")
        if conf["reason"]:
            lines.append(f"  {conf['reason']}")
            lines.append("  to fix: more frames or epochs, or a smaller K; to switch the "
                         "check off: conf_thresh: 0 in the config, or entrovamp diagnose "
                         "--conf-thresh 0")

    def times(margin):
        return "gate at 0" if margin is None else f"{margin:.3f}x"

    if sv["binding_gate"] is None:
        binding = ("both are at 0, so neither gate is binding: any gap above zero "
                   "passes both")
    else:
        binding = f"the {sv['binding_gate']} one is binding here"
    lines += [
        (f"sieve on the {sv['window']} decision window ({sv['frames']} frames): "
         f"{sv['regime']}"),
        (f"  relative: ratio {sv['ratio']:.6f} vs threshold {sv['threshold']:.6f} "
         f"({times(sv['ratio_over_threshold'])})"),
        (f"  absolute: delta {sv['delta_J_per_K_mol']:.6f} vs floor "
         f"{sv['floor_J_per_K_mol']:.6f} J/(K mol) "
         f"({times(sv['delta_over_floor'])})"),
        f"  both gates must pass for the conditioned estimator; {binding}",
    ]
    if not sv.get("thresholds_default", True):
        lines.append("  thresholds set by the config or spec: not the package defaults")
    if sv.get("warning"):
        lines.append(f"  WARNING: {sv['warning']}")
    lines.append(
        f"first-shell CN (DIAGNOSTIC, not the quoted m): measured "
        f"{cn['cn_first_shell']}, spec says {cn['spec_first_shell_cn']}")
    if cn.get("unavailable"):
        lines.append(f"  (not measured: {cn['unavailable']})")
    scan = report.get("lag_scan")
    if scan:
        lines.append(
            f"lag scan of T(tau), {len(scan['lags_frames'])} lags "
            f"{scan['lags_ps'][0]:.3g} to {scan['lags_ps'][-1]:.3g} ps: smallest "
            f"eigenvalue lambda_K reaches {scan['min_eig']:.3f} at "
            f"{scan['min_eig_lag_ps']:.3g} ps (lags <= {scan['tmax_ps']:.3g} ps)")
        if scan["oversplit"]:
            lines.append(f"  OVER-SPLIT: lambda_K falls below {scan['thresh']:.3g} at "
                         f"{scan['n_lags_below_thresh']} of the "
                         f"{scan['n_lags_upto_tmax']} lags <= {scan['tmax_ps']:.3g} ps; "
                         f"a smaller K is indicated")
        else:
            lines.append(f"  not over-split: lambda_K stays above {scan['thresh']:.3g} at "
                         f"all {scan['n_lags_upto_tmax']} lags <= "
                         f"{scan['tmax_ps']:.3g} ps")
        gaps = ", ".join("n/a" if x is None else f"{x:.4f}" for x in scan["spectral_gaps"])
        lines.append(f"  spectral gaps lambda_k/lambda_k+1 at {scan['lags_ps'][0]:.3g} ps: "
                     f"{gaps} (eigenvalue ratios, for reading; the spectral_gap check "
                     f"reads timescale ratios, below)")
    lines += _gap_lines(report)
    om = report.get("own_motion")
    check = ((report.get("gate") or {}).get("checks") or {}).get("own_motion")
    if om and not om.get("off") and check:
        where = ("" if om["status"] != "ran" else
                 f" (window {om['window_frames']} frames = {om['window_ps']:g} ps, "
                 f"frames [{om['frames'][0]}, {om['frames'][1]}))")
        lines.append(f"own motion{where}: {check['status']} -- {check['reason']}")
    ent = report.get("entropy") or {}
    if ent.get("status") in ("computed", "reused"):
        where = ent.get("path") or "not written"
        lines.append(f"entropy ({ent['status']}): {_reported(ent)} J/(K mol), regime "
                     f"{ent.get('regime')} -> {where}")
    elif ent and not (ent.get("reason") or "").startswith("the diagnosis has no output"):
        lines.append(f"entropy {ent.get('status')}: {ent.get('reason')}")
    gate = report.get("gate")
    if gate:
        if gate["checks"]["oversplit"]["status"] == "not run":
            lines.append(f"eigenvalue gate NOT evaluated (no lag_scan block): "
                         f"{_ENABLE_LAG_SCAN}")
        lines.append(verdict_line(report))
        if "oversplit" in _not_run(gate):
            lines.append(f"  to check over-splitting: {_ENABLE_LAG_SCAN}")
    if report.get("written_to"):
        lines.append(f"wrote {report['written_to']}")
    if report.get("log_written_to"):
        lines.append(f"wrote {report['log_written_to']} (the full record, to read)")
    figs = report.get("figures")
    if figs and not figs.get("off"):
        skipped = (f"; skipped: {', '.join(figs['skipped'])} (diagnosis.log says why)"
                   if figs["skipped"] else "")
        where = Path(report["written_to"]).parent
        lines.append(f"figures: {len(figs['written'])} written to {where}/{skipped}")
    return "\n".join(lines)




#: Width of the log's banners and wrapped text.
_LOG_WIDTH = 78
_BANNER = 64


def _rule(char: str = "═", width: int = _BANNER) -> str:
    return char * width


def _section(title: str) -> str:
    """``─── title ────``, a sub-section rule of the research log."""
    head = f"─── {title} "
    return head + "─" * max(_BANNER - len(head), 3)


def _banner(title: str) -> str:
    """``══════  title  ══════``, a section banner of the research log."""
    side = max((_BANNER - len(title) - 4) // 2, 4)
    return f"{'═' * side}  {title}  {'═' * side}"


def _ps(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f} ps"


def _eigs(row) -> str:
    return "  ".join(f"{e:+.6f}" for e in row)


def _val(x) -> str:
    return "null" if x is None else f"{x:.6f}"


def _wrap(head: str, text: str) -> list[str]:
    """``head + text`` wrapped at the log width, continuations indented; words never split."""
    import textwrap
    return textwrap.wrap(text, width=_LOG_WIDTH, initial_indent=head,
                         subsequent_indent=" " * len(head), break_long_words=False,
                         break_on_hyphens=False) or [head.rstrip()]


def _log_header(rep: dict) -> list[str]:
    """The run: folder, checkpoint and its provenance, the package, the date."""
    ck, prov = rep["checkpoint"], rep.get("provenance") or {}
    out = [_rule(), f"  ENTROVAMP DIAGNOSIS -- are the learned states of "
                    f"{rep['element']} usable?", _rule(),
           f"  run folder   : {rep.get('run_folder', rep['run_dir'])}"]
    loss = "" if ck.get("loss") is None else f"  (loss {ck['loss']:+.4f})"
    out.append(f"  checkpoint   : {ck.get('name')}{loss}")
    if ck.get("chosen_by") == "config":
        out.append("                 named by the config (checkpoint: / --checkpoint)")
    elif ck.get("tied"):
        out += _wrap("                 ", f"tied with: {', '.join(ck['tied'])}; "
                                          f"{ck.get('tie_rule') or ''}")
    if ck.get("warning"):
        out += _wrap("  WARNING      : ", ck["warning"])
    if prov:
        dirty = {True: ", with uncommitted changes", False: ", clean",
                 None: ""}[prov.get("dirty")]
        out.append(f"  package      : {prov.get('package')} {prov.get('version')}, "
                   f"commit {prov.get('git_commit') or 'unknown'}{dirty}")
        out.append(f"  date         : {prov.get('date')}")
    if rep.get("written_to"):
        out.append(f"  json         : {rep['written_to']}")
    return out


def _log_encoding(rep: dict) -> list[str]:
    """Where the labels came from, the elements, the probabilities' shape, the
    trajectory they pair with."""
    traj, model = rep.get("trajectory") or {}, rep.get("model") or {}
    out = ["", _section("Encoding")]
    if rep.get("probs_file"):
        out.append(f"  labels from {rep['probs_file']}")
    encoded = rep["checkpoint"].get("encoded_with") or model.get("encoded_with")
    out.append(f"  encoded with {encoded} (recorded in the cache)" if encoded else
               "  encoded with: not recorded in the cache")
    elements = model.get("elements") or {rep["element"]: {"N": rep["N"], "K": rep["K"]}}
    out.append("  elements: " + ", ".join(
        f"{el} (N={nk['N']}, K={nk['K']}"
        + (", diagnosed" if el == rep["element"] else
           ": no configurational entropy" if nk["K"] == 1 else "") + ")"
        for el, nk in elements.items()))
    out.append(f"  {rep['element']}  probs shape = ({rep['n_frames_cached']}, "
               f"{rep['N']}, {rep['K']})")
    if traj.get("files"):
        out.append("  trajectory, in order:")
        for i, (f, k) in enumerate(zip(traj["files"], traj["frames_per_file"]), 1):
            out.append(f"    {i:2d}  {k:>9d} frames  {f}")
    else:
        out.append("  trajectory: none found (labels only; no geometry)")
    if traj.get("traj_start"):
        out.append(f"  labels start at trajectory frame {traj['traj_start']} "
                   f"(traj_start); the frames below are counted from there")
    what = "(labels and geometry)" if traj.get("files") else "(labels only)"
    atoms = "" if traj.get("n_atoms") is None else f", {traj['n_atoms']} atoms"
    dt = traj.get("dt_ps")
    spacing = ("frame spacing not stated (dt_ps / timestep_fs)" if dt is None
               else f"{dt:g} ps between frames")
    out.append(f"  frames: {traj.get('n_frames', rep['n_frames_cached'])} {what}"
               f"{atoms}, {spacing}")
    if traj.get("traj_lengths") and len(traj["traj_lengths"]) > 1:
        out.append(f"  trajectories: {len(traj['traj_lengths'])} end to end "
                   f"{traj['traj_lengths']}")
    return out


def _log_windows(rep: dict) -> list[str]:
    win, sv = rep.get("windows") or {}, rep["sieve"]
    out = ["", _section("Windows")]
    for name, label in (("decision", "decision window"), ("report", "report window  ")):
        w = win.get(name)
        if not w:
            continue
        times = "" if w.get("ps") is None else (
            f", {_ps(w['ps'][0])} to {_ps(w['ps'][1])}")
        same = " (= the report window)" if w.get("is_report_window") else ""
        use = ("the sieve's verdict" if name == "decision" else
               "every reported number")
        out += _wrap(f"  {label}: ", f"frames [{w['start']}, {w['stop']}) "
                                         f"{w['n_frames']:,} frames{times}{same}; {use}")
    if sv.get("warning"):
        out += _wrap("  WARNING: ", sv["warning"])
    return out


def _log_element(rep: dict) -> list[str]:
    sv = rep["sieve"]
    return [_rule(), f"  ELEMENT: {rep['element']}   (N={rep['N']}, K={rep['K']}, "
                     f"T={rep['n_frames_cached']:,})  sieve_thresh={sv['threshold']:g}, "
                     f"sieve_floor_J={sv['floor_J_per_K_mol']:g}", _rule()]


def _ts(x, fmt: str) -> str:
    return "inf" if x is None else format(x, fmt)


def _log_markov(mk: dict | None) -> list[str]:
    """The research log's "VAMP / Markov-quality statistics", per window."""
    out = ["", _banner("VAMP / Markov-quality statistics")]
    if not mk:
        out.append(f"  not computed: no lag_scan block. {_ENABLE_LAG_SCAN}")
        return out
    n = mk["lag_frames"]
    ps = "" if mk.get("lag_ps") is None else f" = {mk['lag_ps']:g} ps"
    train = mk.get("training_lag")
    if train is not None and train == n:
        head = f"Markov statistics at the training lag ({n} frames{ps}), by window:"
    elif train is not None:
        head = (f"Markov statistics at lag_min = {n} frames{ps} (training lag {train}), "
                f"by window:")
    elif mk.get("warning"):
        # a training_config.yaml whose data.lag is not one (the warning says why)
        head = (f"Markov statistics at lag_min = {n} frames{ps} (training lag unknown), "
                f"by window:")
    else:
        head = (f"Markov statistics at lag_min = {n} frames{ps} (no training_config.yaml: "
                f"training lag unknown), by window:")
    out += _wrap("  ", head)
    if mk.get("warning"):
        out += _wrap("  ", f"WARNING: {mk['warning']}")
    step = mk.get("report_step", 1)
    out += _wrap("  ", "each window uses every frame of [start, stop)"
                       + (f"; the report window's stride {step} is not applied to "
                          f"lagged pairs" if step and step != 1 else ""))
    for name, label in (("decision", "decision"), ("after_decision", "after decision"),
                        ("report", "report")):
        w = mk.get(name)
        if not w:
            continue
        a, b = w["frames"]
        tag = f"[{label:<14s}]"
        if w["eig"] is None:
            out.append(f"  {tag}  [{a}, {b}): shorter than the lag")
            continue
        v2 = "null" if w["vamp2"] is None else f"{w['vamp2']:.6f}"
        out.append(f"  {tag}  frames [{a}, {b}): VAMP-2 = {v2}")
        pad = " " * (len(tag) + 4)
        out.append(f"{pad}{'eigenvalues':<12s}" + "".join(f"{e:>12.6f}" for e in w["eig"]))
        out.append(f"{pad}{'t_i frames':<12s}"
                   + "".join(f"{_ts(t, '.1f'):>12s}" for t in w["timescales_frames"]))
        if w.get("timescales_ps") is not None:
            out.append(f"{pad}{'t_i ps':<12s}"
                       + "".join(f"{_ts(t, '.3f'):>12s}" for t in w["timescales_ps"]))
    if mk.get("vampe"):
        out.append(f"  VAMP-E (estimated on the decision window, scored on the frames "
                   f"after it): {mk['vampe']['value']:.6f}")
    return out


def _log_gate(rep: dict) -> list[str]:
    out = ["  state checks (each decisive):"]
    for name, c in rep["gate"]["checks"].items():
        label = "N/A" if c["status"] == "not applicable" else c["status"].upper()
        out += _wrap(f"    {name:<12s} {label:<8s} ", c["reason"])
    return out


def _log_lag_scan(rep: dict) -> list[str]:
    scan, gate = rep.get("lag_scan"), rep["gate"]
    if scan is None:
        return ["  eigenvalue check: NOT RUN -- the config has no lag_scan block, so "
                "over-splitting",
                "    was not tested. To run it, add to the config",
                "      lag_scan: {lag_min: <training lag in frames>}",
                "    with dt_ps, or timestep_fs in the system spec."]
    out = [f"  eigenvalue check (soft T(tau)): {len(scan['lags_frames'])} lags scanned, "
           f"{scan['n_lags_upto_tmax']} at or below tmax_ps = {scan['tmax_ps']:g} ps,",
           f"    {scan['n_lags_below_thresh']} of them with lambda_K < {scan['thresh']:g}",
           f"    {'lag':>7s} {'ps':>9s}  eigenvalues lambda_1 .. lambda_K"]
    for lag, ps, row in zip(scan["lags_frames"], scan["lags_ps"], scan["eig"]):
        if ps > scan["tmax_ps"]:
            flag = "  (beyond tmax, not read)"
        elif row[-1] < scan["thresh"]:
            flag = "  <- BELOW"
        else:
            flag = ""
        out.append(f"    {lag:>7d} {ps:>9.3f}  {_eigs(row)}{flag}")
    out.append(f"    smallest lambda_K up to tmax: {scan['min_eig']:+.6f} at "
               f"{scan['min_eig_lag_ps']:g} ps")
    gap = gate["checks"].get("spectral_gap")
    if gap and gap["status"] != "not run" and rep["K"] > 1:
        out += _wrap("    ", f"spectral gap {_gap_source(gap)} (the Markov block above "
                             f"is on the report window and can differ): "
                             f"{_gap_summary(gap, rep['K'], '.4g')}")
    return out


def _log_occupancy(rep: dict) -> list[str]:
    st, conf = rep["states"], rep["confidence"]
    out = [f"  occupancy on the report window, rare below {st['rare_threshold']:g} "
           f"(information, not a check):"]
    pers = st.get("persistence")
    out.append(f"    {'state':>5s} {'argmax':>9s} {'soft':>9s} {'frames x atoms':>15s}"
               + ("" if pers is None else f" {'stay@lag':>9s}"))
    for k in range(rep["K"]):
        soft = "n/a" if not st.get("soft_weight") else f"{st['soft_weight'][k]:.5f}"
        rare = "  <- rare" if k in st["rare_states"] else ""
        stay = "" if pers is None else f" {_stay(pers['values'][k]):>9s}"
        out.append(f"    {k:>5d} {st['occupancy'][k]:>9.5f} {soft:>9s} "
                   f"{st['counts'][k]:>15d}{stay}{rare}")
    for line in _rare_lines(st):
        out += _wrap("    ", line)
    if pers is not None:
        ps = "" if pers.get("lag_ps") is None else f" = {pers['lag_ps']:g} ps"
        out += _wrap("    ", f"stay@lag: persistence at lag {pers['lag_frames']} frames"
                             f"{ps} (the lag scan's first lag): of the atoms in a state, "
                             f"the fraction in the same state one lag later, on frames "
                             f"[{pers['frames'][0]}, {pers['frames'][1]}) of the report "
                             f"window, unstrided")
        if pers.get("pairs_across_trajectories_left_out"):
            out += _wrap("    ", f"{pers['pairs_across_trajectories_left_out']} frame "
                                 f"pair(s) across a boundary between the cache's "
                                 f"{pers['n_trajectories']} trajectories left out")
    out += _wrap("  ", f"confidence: c_norm {conf['c_norm']:.5f} (raw median "
                       f"max-probability {conf['conf_med']:.5f}) on {conf['n_mobile']} "
                       f"mobile atom(s), {conf['n_locked']} locked; conf_thresh "
                       f"{conf['conf_thresh']:g}")
    return out


def _log_own_motion(rep: dict) -> list[str]:
    """The own-motion block: theta and crossings per pair, the Wyckoff states, the verdict."""
    om = rep.get("own_motion")
    if not om or om.get("off"):
        return []
    if om["status"] != "ran":
        return _wrap("  ", f"own-motion check [{om['element']}]: "
                           f"{om['status'].upper()} -- {om['reason']}")
    K, cut = om["K"], om["theta_cut"]
    out = _wrap("  ", f"own-motion check [{om['element']}]: K={K}, window W = "
                      f"{om['window_frames']} frames = {om['window_ps']:g} ps, frames "
                      f"[{om['frames'][0]}, {om['frames'][1]}) of the encoding "
                      f"(trajectory from frame {om['traj_start']})")
    out += _wrap("    ", "theta = P(displacement over W at a state change > displacement "
                         "over W at a stay); 0.5 = the atom did not move when its label "
                         f"changed. Displacement: {om['displacement']}")
    head = "          " + " ".join(f"{j:>7d}" for j in range(K))
    out += [f"    theta (upper triangle; below {cut:g} on >= {om['n_min']} crossings = no "
            f"own motion = mergeable):", head]
    for i in range(K):
        out.append(f"    {i:>4d} : " + " ".join(
            "      ." if j <= i or om["theta"][i][j] is None
            else f"{om['theta'][i][j]:>7.3f}" for j in range(K)))
    out += ["    n_events (independent adjacent crossings):", head]
    for i in range(K):
        out.append(f"    {i:>4d} : " + " ".join(
            "      ." if j <= i else f"{om['n_events'][i][j]:>7d}" for j in range(K)))
    wy = om["wyckoff_ids"]
    owners = ", ".join(f"{k}:{om['owners'][k]}" for k in wy) or "none"
    out += _wrap("    ", f"Wyckoff states (>= {om['commit_thr']:.0%}-committed owners, at "
                         f"least {om['wyckoff_frac']:.0%} of the {om['n_atoms']} atoms): "
                         f"{{{','.join(map(str, wy))}}} (owners {owners})")
    if om.get("deciding_pair") is None:
        out.append("    deciding pairs (neither both Wyckoff nor under n_min crossings): "
                   "none")
    else:
        i, j, t, n = om["deciding_pair"]
        out += _wrap("    ", f"closest deciding pair (neither both Wyckoff nor under "
                             f"n_min crossings): {i}-{j}, theta {t:.4f}, "
                             f"{om['deciding_margin']:+.4f} from the cut, {n} crossings")
    return out


def _log_sieve(rep: dict) -> list[str]:
    sv = rep["sieve"]

    def times(margin):
        return "gate at 0" if margin is None else f"{margin:.2f}x"

    where = ("decision window" if sv["window"] == "separate"
             else "REPORT window (no decision window given)")
    out = ["", f"  exchangeability decision on the {where}, {sv['frames']:,} frames:",
           f"    sieve (S_pool - S_atom) / S_pool = {sv['ratio']:.6f} vs threshold "
           f"{sv['threshold']:g} ({times(sv['ratio_over_threshold'])})",
           f"    gap {sv['delta_J_per_K_mol']:.6f} J/(K mol) vs floor "
           f"{sv['floor_J_per_K_mol']:g} ({times(sv['delta_over_floor'])})",
           "    non-exchangeable iff ratio > threshold AND gap > floor; binding: "
           + (sv["binding_gate"] or "neither (both gates at 0)")
           + ("" if sv.get("thresholds_default", True)
              else "; thresholds set by the config or spec")]
    est = ("S_atom (S_loc is not evaluated)" if sv["regime"] == "exchangeable" else
           "S_loc at the given m")
    out.append(f"  regime: {sv['regime'].upper()} -- S_config = {est}")
    return out


def _log_regime(rep: dict) -> list[str]:
    """The research log's "Regime": the state checks with their numbers, then the
    sieve, then the verdict."""
    out = ["", _banner("Regime  (state checks -> sieve -> verdict)")]
    out += _log_gate(rep)
    out += _log_lag_scan(rep)
    out += _log_own_motion(rep)
    out += _log_occupancy(rep)
    out += _log_sieve(rep)
    out.append(f"  verdict: {verdict_line(rep, short=False)}")
    if "oversplit" in _not_run(rep["gate"]):
        out += _wrap("    ", f"to check over-splitting: {_ENABLE_LAG_SCAN}")
    return out


def _log_geometry(rep: dict) -> list[str]:
    traj, cn = rep.get("trajectory") or {}, rep.get("cn") or {}
    out = ["", _banner("Geometry")]
    dev = traj.get("cell_max_deviation_A")
    if dev is not None:
        out += _wrap("  ", f"NPT: the cell varies over the frames (max dev {dev:.3f} A); "
                           f"the estimators take the per-frame cell" if dev > 1e-6 else
                           "cell fixed over the frames")
    if traj.get("mic_radius_A") is not None:
        out.append(f"  exact minimum-image radius over all frames (min cell width / 2): "
                   f"{traj['mic_radius_A']:.3f} A")
    out.append(f"  first-shell CN (DIAGNOSTIC, not the m S_loc is reported at): measured "
               f"{cn.get('cn_first_shell')}, spec {cn.get('spec_first_shell_cn')}")
    if cn.get("unavailable"):
        out += _wrap("    ", f"not measured: {cn['unavailable']}")
    return out


def _m_given_text(ent: dict) -> str:
    m = ent.get("m_given")
    if m is None:
        return "no m given"
    src = {"config": "the config's m", "spec": "the system spec's first_shell_cn"
           }.get(ent.get("m_source"), ent.get("m_source"))
    return f"m = {m} given" + ("" if not src else f" by {src}")


def _log_sloc(rep: dict) -> list[str]:
    """S_loc: the m-table as information, the given m marked; or why there is none."""
    from .entropy.conditional import MM_GATE

    ent = rep.get("entropy") or {}
    out = ["", _banner("S_loc  (at the given m; the m-table is information)")]
    status = ent.get("status", "not computed")
    if status in ("not computed", "failed"):
        out += _wrap("  ", f"{status.upper()}: {ent.get('reason')}")
        return out
    where = ent.get("path") or "not written"
    out.append(f"  {status} -> {where}")
    if ent.get("reason"):
        out += _wrap("    ", ent["reason"])
    out += _wrap("  ", f"window {ent.get('window')}, T = {ent.get('T')}; "
                       f"{_m_given_text(ent)}")
    if ent.get("regime") == "exchangeable":
        out += _wrap("  ", "exchangeable: identity carries no information, S_config = "
                           "S_atom and S_loc is not evaluated")
        return out
    r, r_mic = ent.get("r_scan_max"), ent.get("r_mic_exact")
    if r is not None and r_mic is not None:
        if r > r_mic:
            out += _wrap("  ", f"WARNING: the m-scan reaches {r:.3f} A, beyond the exact "
                               f"minimum-image radius {r_mic:.3f} A over the report "
                               f"window (min cell width / 2): past it, neighbour ranking "
                               f"is not guaranteed to be the nearest image")
        else:
            out += _wrap("  ", f"m-scan radius {r:.3f} A, within the exact "
                               f"minimum-image radius {r_mic:.3f} A over the report window")
    rows = ent.get("m_scan") or []
    if rows:
        out += ["  ┌───────┬────────────┬────────────┬────────┬───────────────────────┐",
                "  │   m   │   S_loc    │  mm(runs)  │  gate  │  note                 │",
                "  ├───────┼────────────┼────────────┼────────┼───────────────────────┤"]
        for row in rows:
            mm = row.get("mm")
            gate = "n/a" if mm is None else ("ok" if mm <= MM_GATE else "over")
            note = "<- reported (m given)" if row["m"] == ent.get("m") else ""
            mm_t = "null" if mm is None else f"{mm:.2e}"
            out.append(f"  │ {row['m']:>5d} │ {_val(row.get('S_loc')):>10s} │ "
                       f"{mm_t:>10s} │ {gate:<6s} │ {note:<21s} │")
        out.append("  └───────┴────────────┴────────────┴────────┴───────────────────────┘")
    mm = ent.get("mm")
    out.append(f"  S_loc at m = {ent.get('m')}: {_val(ent.get('S_loc'))} "
               f"{ent.get('units') or 'J/(K mol)'}, mm(runs) = "
               + ("null" if mm is None else f"{mm:.2e}")
               + (f" (above the gate {MM_GATE:g}: undersampled)" if ent.get("gated_out")
                  else ""))
    return out


def _reported(ent: dict) -> str:
    est = ent.get("estimator")
    if est == "S_loc":
        what = f"S_loc at m = {ent.get('m')}"
    else:
        what = est or "?"
    return f"S_config = {_val(ent.get('S_config'))} ({what})"


def _log_summary(rep: dict) -> list[str]:
    ent, sv, pa = rep.get("entropy") or {}, rep["sieve"], rep.get("per_atom_states")
    w = rep.get("windows", {}).get("report") or {}
    span = "" if not w else f" [{w['start']}, {w['stop']})"
    out = ["", _banner("Summary  (report window)"),
           f"┌── report window{span}  " + "─" * 30]
    out.append(f"│  N={rep['N']}, K={rep['K']}, T={rep['n_frames_reported']:,}")
    conf = rep.get("confidence")
    if conf:
        # two different "locked" counts: say each one's rule and window
        lf = conf.get("locked_frac", core.LOCKED_FRAC)
        out += _box_wrap(f"locked/mobile = {conf['n_locked']}/{conf['n_mobile']} "
                         f"(H_a < {lf:g} ln K on the report window, the estimators' "
                         f"rule)")
    if pa:
        out += _box_wrap(f"per atom: locked/partial/full = {pa['n_locked']}/"
                         f"{pa['n_partial']}/{pa['n_full']}, mean H_a = "
                         f"{pa['H_a_mean']:.3f} nats ({pa.get('classes', 'every frame')})")
    out.append(f"│  states: {verdict_line(rep)}")
    if ent.get("status") in ("computed", "reused"):
        units = ent.get("units") or "J/(K mol)"
        where = _sieve_window(ent.get("sieve_window"), ent.get("sieve_frames"))
        out.append(f"│  sieve on {where}:")
        out.append(f"│    ratio {_val(ent.get('sieve_ratio'))}, threshold "
                   f"{ent.get('sieve_thresh', sv['threshold']):g} -> {ent.get('regime')}")
        out.append(f"│  estimator (per atom)          {units}")
        out.append("│  " + "─" * 41)
        out.append(f"│  S_pool                    {_val(ent.get('S_pool')):>12s}")
        out.append(f"│  S_atom                    {_val(ent.get('S_atom')):>12s}")
        if ent.get("regime") != "exchangeable":
            mm = ent.get("mm")
            out.append(f"│  S_loc (m = {ent.get('m')})" + " " * max(14 - len(str(ent.get('m'))), 1)
                       + f"{_val(ent.get('S_loc')):>12s}   mm(runs) = "
                       + ("null" if mm is None else f"{mm:.2e}"))
        out.append("│  " + "─" * 41)
        out.append(f"│  reported: {_reported(ent)}")
    else:
        out.append(f"│  sieve on {_sieve_window(sv.get('window'), sv.get('frames'))}:")
        out.append(f"│    ratio {sv['ratio']:.6f}, threshold {sv['threshold']:g} -> "
                   f"{sv['regime']}")
        out += _box_wrap(f"entropy {ent.get('status', 'not computed')}: "
                         f"{ent.get('reason')}")
    out.append("└" + "─" * (_BANNER - 1))
    return out


def _box_wrap(text: str) -> list[str]:
    """One Summary-box line, wrapped, with the box's left border on every line."""
    lines = _wrap("│  ", text)
    return lines[:1] + ["│" + line[1:] for line in lines[1:]]


def _sieve_window(window: str | None, frames) -> str:
    """Which window a sieve ratio was taken on, for a box titled "report window"."""
    n = "" if frames is None else f" ({int(frames):,} frames)"
    return ("the report window" if window == "report" else "the decision window") + n


def _log_figures(rep: dict) -> list[str]:
    """The figures written beside the JSON, and why any was not."""
    figs = rep.get("figures")
    out = ["", _banner("Plots")]
    if figs is None:
        out.append("  none (this report has no figures record)")
        return out
    if figs.get("off"):
        out.append("  off (figures: false in the config, or --no-figures)")
        return out
    where = Path(rep["written_to"]).parent if rep.get("written_to") else None
    if where is not None:
        out.append(f"  output dir: {where}")
    out += [f"  {name}" for name in figs["written"]]
    for kind, why in figs["skipped"].items():
        out += _wrap("  ", f"skipped {kind}: {why}")
    out += _log_ck(rep.get("ck_test"))
    return out


def _log_ck(ck: dict | None) -> list[str]:
    """The CK test's lag, its largest estimated-predicted difference and any warning."""
    if not ck:
        return []
    if ck.get("status") != "ran":
        return _wrap("  ", f"CK test not run: {ck.get('reason')}")
    ps = "" if ck.get("lag_ps") is None else f" ({ck['lag_ps']:g} ps)"
    out = _wrap("  ", f"CK test: lag {ck['lag_frames']} frames{ps}, from "
                      f"{ck.get('lag_from')}; n = {ck['ns'][0]}..{ck['ns'][-1]} on the "
                      f"report window; max |estimated - predicted| = "
                      f"{ck['max_abs_difference']:.4g}")
    if ck.get("warning"):
        out += _wrap("  ", f"WARNING: {ck['warning']}")
    return out


def format_diagnosis_log(report: dict) -> str:
    """``diagnosis.log``, in the form of the research pipeline's ``run.log``, rendered from
    ``report`` alone: header, Encoding, Windows, the element banner, VAMP / Markov-quality
    statistics, Regime, Geometry, S_loc, Summary, Plots, Done.
    """
    lines: list[str] = []
    for part in (_log_header, _log_encoding, _log_windows, _log_element,
                 lambda r: _log_markov(r.get("markov_by_window")), _log_regime,
                 _log_geometry, _log_sloc, _log_summary, _log_figures):
        lines += part(report)
    lines += ["", _banner("Done"),
              f"VERDICT: {verdict_line(report, short=False)}"]
    if report.get("log_written_to"):
        lines.append(f"  log saved to {report['log_written_to']}")
    lines.append(_rule())
    return "\n".join(lines)
