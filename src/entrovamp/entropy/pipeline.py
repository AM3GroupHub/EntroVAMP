"""The estimator pipeline: an encode cache in, S_config out (:func:`run_entropy`, :func:`entropy_report`).
The exchangeability verdict is made on the decision window (the training portion, ``sieve_frames``) and every
quoted number on the report window (``skip_frames``/``start_frac``). S_loc is quoted at the given m (config,
else the spec's ``first_shell_cn``), with the fixed m grid as information (``m_scan``). Per-system values come
from ``system.yaml`` through :func:`spec_defaults`; a config key wins. Reports are in J/(K mol)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .._refusal import ConfigKeyError
from ..constants import R_GAS
from ..geometry import as_cells, min_width
from ..data import EncodeCache, select_window
from ..runs import default_entropy_out
from . import assembly, conditional, core

log = logging.getLogger(__name__)


def _jsonable(x: float | None, scale: float = 1.0) -> float | None:
    """None or NaN/inf -> None (JSON has no NaN); anything else -> ``float(x) * scale``."""
    if x is None or not np.isfinite(x):
        return None
    return float(x) * scale


def sieve_thresholds(sieve_thresh=None, sieve_floor_J=None) -> tuple[float, float]:
    """The sieve's ``(relative, absolute J/(K mol))`` thresholds, each a finite number >= 0; None is the default.
    Zero passes any positive gap; a negative value is refused."""
    out = []
    for value, default, what in ((sieve_thresh, core.SIEVE_THRESH, "sieve_thresh"),
                                 (sieve_floor_J, core.SIEVE_FLOOR_J, "sieve_floor_J")):
        if value is None:
            out.append(float(default))
            continue
        try:
            x = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{what} must be a number, got {value!r}") from None
        if not (np.isfinite(x) and x >= 0.0):
            raise ValueError(f"{what} must be a finite number >= 0, got {value!r}")
        out.append(x)
    return out[0], out[1]


def thresholds_are_default(thresh: float, floor_J: float) -> bool:
    """Whether both sieve gates are the paper's."""
    return thresh == core.SIEVE_THRESH and floor_J == core.SIEVE_FLOOR_J


#: What to do when the sieve needs S_loc and no m was given, quoted by the error.
_GIVE_M = ("give the neighbour count S_loc is quoted at: `m: <count>` in the analysis "
           "config, or `first_shell_cn: {<element>: <count>}` for this phase in the "
           "system spec (system.yaml)")


def neighbour_count(m) -> int:
    """``m`` as an integer >= 0 (an integral float is accepted); booleans, fractions and negatives are refused."""
    if isinstance(m, (bool, np.bool_)):
        raise ValueError(f"m must be a neighbour count (an integer >= 0), got the "
                         f"boolean {m!r}")
    if isinstance(m, (int, np.integer)):
        value = int(m)
    elif isinstance(m, (float, np.floating)) and np.isfinite(m) and float(m).is_integer():
        value = int(m)
    else:
        raise ValueError(f"m must be a neighbour count (an integer >= 0), got {m!r}")
    if value < 0:
        raise ValueError(f"m must be a neighbour count >= 0, got {m!r}")
    return value


def s_loc_scan(positions: np.ndarray, states: np.ndarray, cell: np.ndarray,
               K: int, m: int, scan: bool = True, device: str | None = None) -> dict:
    """S_loc (nats) at ``m`` >= 1, and with ``scan`` over the fixed grid too (the row for m is the same).
    Returns S_loc_nats, m_used, mm, gated_out (missing mass above MM_GATE: still reported, with a warning),
    scan rows ``(m, S_loc_nats, mm)`` and r_scan_max."""
    n_atoms = states.shape[1]
    want = neighbour_count(m)
    if want < 1:
        raise ValueError(f"s_loc_scan needs m >= 1, got {m!r}")
    m_grid = conditional.sloc_scan_grid(n_atoms) if scan else [want]
    out = conditional.s_loc_sitefree(positions, states, cell, K, want,
                                     m_grid=m_grid, stride=1, device=device)
    rows = out["scan"]
    row = next(((mi, hi, mmi) for (mi, hi, mmi) in rows if int(mi) == want), None)
    if row is None:
        raise ValueError(
            f"m={want} is not in the scan: it must satisfy 1 <= m <= N-1 with "
            f"N={n_atoms} same-type atoms, and must have survived the int64 "
            f"packing limit at K={K} (dropped: {out.get('dropped')})")
    _, h, mm_val = row
    gated = not (np.isfinite(h) and np.isfinite(mm_val) and mm_val <= conditional.MM_GATE)
    if gated:
        log.warning(
            "S_loc is reported at the given m=%d whose missing mass is %.3g "
            "(gate %.3g): the conditioned estimate is undersampled there.",
            want, mm_val, conditional.MM_GATE)
    return {"S_loc_nats": float(h), "m_used": want, "mm": float(mm_val),
            "gated_out": bool(gated), "scan": rows,
            "r_scan_max": out.get("r_scan_max")}


def entropy_report(states: np.ndarray, positions: np.ndarray, cell: np.ndarray,
                   K: int, sieve_states: np.ndarray | None = None,
                   m: int | None = None,
                   probabilities: np.ndarray | None = None,
                   device: str | None = None,
                   sieve_thresh: float | None = None,
                   sieve_floor_J: float | None = None,
                   m_scan: bool = True,
                   m_source: str | None = None) -> dict:
    """One element's report: S_pool, S_atom, the sieve, S_loc at ``m`` and S_config, in J/(K mol).

    states, positions, cell are the report window; sieve_states the decision window's labels (None: the
    verdict is made on the report window). ``m`` is required on the non-exchangeable branch; ``m = 0`` gives
    S_atom. Both sieve thresholds at 0 keep S_loc on any positive gap.
    """
    thresh, floor_J = sieve_thresholds(sieve_thresh, sieve_floor_J)
    if m is not None:
        m = neighbour_count(m)
        if m_source is None:
            m_source = "argument"
    else:
        m_source = None
    base = core.estimators(states, K, probs=probabilities)
    decision = core.estimators(sieve_states, K) if sieve_states is not None else base
    exchangeable, ratio = core.sieve_regime(decision["Sa"], decision["Spool"],
                                            thresh=thresh, floor_J=floor_J)

    if exchangeable:
        # S_loc is not evaluated and no m-scan runs; the given m is still recorded
        s_loc, mm, gated, rows, r_scan = None, None, False, None, None
    elif m is None:
        raise ValueError(
            f"the sieve calls this element non-exchangeable (ratio {ratio:.4g} on the "
            f"decision window), so S_config is S_loc at a neighbour count, and none "
            f"was given: {_GIVE_M}")
    elif m == 0:
        # no neighbour: H(s_i | identity_i) is S_atom, with nothing unseen
        s_loc, mm, gated, r_scan = base["Sa"], 0.0, False, None
        rows = [(0, base["Sa"], 0.0)]
        grid = conditional.sloc_scan_grid(states.shape[1])
        if m_scan and grid:
            sl = s_loc_scan(positions, states, cell, K, m=grid[0], device=device)
            rows += sl["scan"]
            r_scan = sl["r_scan_max"]
    else:
        sl = s_loc_scan(positions, states, cell, K, m=m, scan=m_scan, device=device)
        s_loc, mm, gated = sl["S_loc_nats"], sl["mm"], sl["gated_out"]
        rows, r_scan = sl["scan"], sl["r_scan_max"]
        log.info("S_loc at the given m=%d (%s) = %.4f nats", m, m_source, s_loc)

    verdict = assembly.s_config_element(
        base["Sa"], base["Spool"], base["Sa"] if s_loc is None else s_loc,
        thresh=thresh, floor_J=floor_J,
        decision=(decision["Sa"], decision["Spool"]))

    return {
        "N": base["N"], "K": base["K"], "T": base["T"],
        "regime": "exchangeable" if exchangeable else "non-exchangeable",
        "sieve_ratio": ratio,
        "sieve_window": "separate" if sieve_states is not None else "report",
        "sieve_thresh": thresh,
        "sieve_floor_J": floor_J,
        "sieve_thresholds_default": thresholds_are_default(thresh, floor_J),
        "m": m,
        "m_source": m_source,
        "mm": _jsonable(mm),
        "gated_out": bool(gated),
        "S_pool": _jsonable(base["Spool"], R_GAS),
        "S_atom": _jsonable(base["Sa"], R_GAS),
        "S_loc": _jsonable(s_loc, R_GAS),
        "S_config": _jsonable(verdict["S_config_nats"], R_GAS),
        "estimator": verdict["estimator"],
        # null on the exchangeable branch
        "m_scan": (None if rows is None else
                   [{"m": int(mi), "S_loc": _jsonable(hi, R_GAS), "mm": _jsonable(mmi)}
                    for mi, hi, mmi in rows]),
        # the scan's largest neighbour distance beside the radius where the minimum image is exact
        "r_scan_max": _jsonable(r_scan),
        "r_mic_exact": (None if cell is None else
                        float(np.min(min_width(as_cells(cell)[0]))) / 2.0),
        "units": "J/(K mol)",
    }


def first_shell_cn(positions: np.ndarray, cell: np.ndarray) -> int | None:
    """Coordination number within the first g(r) minimum, or None; a diagnostic (``cn_first_shell``).
    Not the m S_loc is quoted at: that is the spec's crystallographic ``PhaseSpec.first_shell_cn``."""
    r1 = conditional.first_shell_rmin(positions, cell)
    if r1 is None:
        return None
    return conditional.m_from_r(positions, cell, r1)


def spec_defaults(spec, phase: str | None, element: str | None) -> dict:
    """What the system spec states for (phase, element): ``m`` (first_shell_cn), ``sieve_frames``, the report
    window (``skip_frames`` or ``start_frac``) and the sieve thresholds. No first_shell_cn entry gives no ``m``
    (not ``m = 0``)."""
    if spec is None:
        return {}
    if phase is None:
        raise ValueError(
            "a system spec was given without a phase, so its first_shell_cn and "
            "decision window cannot be looked up. Pass phase=, or drop the spec.")
    out: dict = dict(spec.report_window(phase))
    frames = spec.decision_frames(phase)
    if frames is not None:
        out["sieve_frames"] = frames
    if element is not None:
        cn = spec.first_shell_cn_for(phase, element)
        if cn is not None:
            out["m"] = cn
        out.update(spec.sieve_thresholds_for(phase, element))
    return out


def open_encode_cache(config: dict) -> EncodeCache:
    """The :class:`EncodeCache` a config names (``run_dir``, ``traj_file``, ``element``, ``traj_start``).
    A relative ``probs_file`` is looked up in the run folder's ``encode_cache/``, then under the data root;
    without one the newest ``*.npz`` of the run folder is read."""
    from ..paths import resolve
    from ..runs import ENCODE_CACHE, run_folder

    probs = config.get("probs_file")
    if probs is not None and not Path(probs).is_absolute():
        local = run_folder(Path(resolve(config["run_dir"]))) / ENCODE_CACHE / probs
        under_root = Path(resolve(probs))
        if local.is_file():
            probs = local
        elif under_root.is_file():
            probs = under_root
        else:
            raise FileNotFoundError(
                f"probs_file {config['probs_file']!r} is neither in the run folder's "
                f"encode cache ({local}) nor under the data root ({under_root})")
    return EncodeCache(config["run_dir"], probs_file=probs,
                       traj_file=config.get("traj_file"),
                       traj_start=config.get("traj_start"),
                       element=config.get("element"))


def run_entropy(config: dict, spec=None, phase: str | None = None,
                cache: EncodeCache | None = None) -> dict:
    """Read an encode cache, compute one element's report, and write it as JSON.

    Required ``run_dir``; optional ``m``, ``m_scan`` (true), ``skip_frames`` or ``start_frac`` (0.3),
    ``stride`` (1), ``sieve_frames`` or ``sieve_frac`` (from the start of the run), ``sieve_thresh``,
    ``sieve_floor_J``, ``device``, ``out`` and the :func:`open_encode_cache` keys. ``spec`` and ``phase``
    supply what the config omits; a config's window key replaces the spec's whole window. ``cache``: an
    already opened cache. Files are recorded by name only. Written to ``out``, else to the run folder's
    ``entropy/`` when it has one.
    """
    if config.get("run_dir") is None:
        raise ConfigKeyError("entropy config must specify run_dir")
    # refused before the cache is read
    sieve_thresholds(config.get("sieve_thresh"), config.get("sieve_floor_J"))
    scan = config.get("m_scan", True)
    if not isinstance(scan, bool):
        raise ValueError(f"m_scan must be true or false, got {scan!r}")
    if config.get("m") is not None:
        neighbour_count(config["m"])
    if cache is None:
        cache = open_encode_cache(config)
    defaults = spec_defaults(spec, phase, cache.element)
    # a config `m: null` states no m of its own, so the spec's applies
    if config.get("m") is not None:
        m, m_source = config["m"], "config"
    elif defaults.get("m") is not None:
        m, m_source = defaults["m"], "spec"
    else:
        m, m_source = None, None
    defaults.pop("m", None)
    if "sieve_frac" in config:
        defaults.pop("sieve_frames", None)
    if "skip_frames" in config or "start_frac" in config:
        defaults.pop("skip_frames", None)
        defaults.pop("start_frac", None)
    config = {**defaults, **config}
    n = cache.n_frames
    # skip_frames, an absolute leading cut, wins over start_frac
    window = select_window(n, start_frac=config.get("start_frac", 0.3),
                           stride=config.get("stride", 1),
                           skip_frames=config.get("skip_frames"))

    # The decision window is the leading portion of the run, before the report window's cut.
    # sieve_frames (exact) wins over sieve_frac; no package default: it is the run's training split.
    sieve_frames = config.get("sieve_frames")
    if sieve_frames is not None:
        count = int(sieve_frames)
        if not 0 < count <= n:
            raise ValueError(
                f"sieve_frames={count} must be within 1..{n} (the cache holds {n} "
                f"frames); the decision window cannot exceed the trajectory")
        sieve_states = cache.states[:count]
    else:
        sieve_frac = config.get("sieve_frac")
        if sieve_frac is None:
            log.warning(
                "no sieve_frac or sieve_frames given: the exchangeability verdict "
                "will be made on the REPORT window, which is not the published "
                "protocol. Set it from the run's training split (train_ratio + "
                "val_ratio in its training_config.yaml).")
            sieve_states = None
        else:
            sieve_states = cache.states[:max(1, int(round(float(sieve_frac) * n)))]

    report = entropy_report(
        states=cache.states[window], positions=cache.positions[window],
        cell=cache.cell[window], K=cache.K, sieve_states=sieve_states,
        m=m, m_source=m_source, m_scan=scan,
        probabilities=cache.probabilities[window],
        device=config.get("device"), sieve_thresh=config.get("sieve_thresh"),
        sieve_floor_J=config.get("sieve_floor_J"),
    )
    report["element"] = cache.element
    # inputs by file name only: committed reports name no machine or user
    files = cache.trajectory_files
    report["probs_file"] = Path(cache.probs_path).name
    report["cache_key"] = cache.recorded["cache_key"]
    report["traj_start"] = cache.traj_start
    report["trajectory"] = {"files": None if files is None else
                            [Path(f).name for f in files.paths],
                            "n_frames": int(cache.n_frames)}
    report["window"] = [window.start, window.stop, window.step]
    # without a decision window, the frames of the report window the verdict was made on
    report["sieve_frames"] = (len(sieve_states) if sieve_states is not None
                              else len(range(*window.indices(n))))
    report["cn_first_shell"] = first_shell_cn(cache.positions[window],
                                              cache.cell[window])

    # an archive's run directory has no entropy/ and gets nothing
    out = config.get("out") or default_entropy_out(cache.run_dir, cache.element)
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        report["written_to"] = str(out)
    return report
