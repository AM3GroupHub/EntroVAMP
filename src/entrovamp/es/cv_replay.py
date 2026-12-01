"""Replay an exported CV on the dumped frames of an archived biased run: the system-independent tools.
Frames and COLVAR rows, statistics of ``replay - recorded``, the dump's print rounding and the pairs it can
move across a hard graph cutoff, and float64 CPU evaluation (:func:`evaluate`) with two controls,
:func:`flip_test` and :func:`rounding_model`. torch is imported only inside the functions that use it."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .colvar import half_unit

#: The fields :func:`deviation_stats` returns.
STAT_KEYS = ("n_frames", "max_abs_dev", "frame_of_max", "step_of_max", "rms_dev",
             "median_abs_dev", "p90_abs_dev", "p99_abs_dev", "mean_dev")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replay_frames(n_frames: int, stride: int) -> list[int]:
    """Dump frame indices 0, stride, 2 stride, ... below ``n_frames``."""
    if stride < 1:
        raise ValueError(f"stride_frames must be >= 1, got {stride}")
    return list(range(0, int(n_frames), int(stride)))


def colvar_rows(steps, times_ps, timestep_fs: float) -> np.ndarray:
    """The COLVAR row whose time is ``step * timestep`` for each dump step; a step without a row at that
    time (within 1e-6 ps) is refused."""
    times_ps = np.asarray(times_ps, float)
    want = np.asarray(steps, float) * float(timestep_fs) / 1000.0
    rows = np.searchsorted(times_ps, want - 5e-7)
    bad = (rows >= times_ps.size) | (np.abs(times_ps[np.minimum(rows, times_ps.size - 1)]
                                            - want) > 1e-6)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"dump step {int(steps[i])} (t = {want[i]:.6f} ps) has no COLVAR "
                         f"row at that time; the replay compares a frame only with the "
                         f"row printed at its own step")
    return rows


def deviation_stats(replay, recorded, frames, steps) -> dict:
    """Signed ``replay - recorded`` summarised: max |.| with its frame, rms, quantiles."""
    replay, recorded = np.asarray(replay, float), np.asarray(recorded, float)
    dev = replay - recorded
    a = np.abs(dev)
    i = int(np.argmax(a))
    return {"n_frames": int(dev.size),
            "max_abs_dev": float(a[i]),
            "frame_of_max": int(frames[i]),
            "step_of_max": int(steps[i]),
            "rms_dev": float(np.sqrt(np.mean(dev ** 2))),
            "median_abs_dev": float(np.median(a)),
            "p90_abs_dev": float(np.quantile(a, 0.9)),
            "p99_abs_dev": float(np.quantile(a, 0.99)),
            "mean_dev": float(np.mean(dev))}


def _pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    den = math.sqrt(float(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / den) if den > 0 else 0.0


def trend(replay, recorded, steps, timestep_fs: float) -> dict:
    """Slope (per ns) and correlation of |dev| with time, its correlation with the recorded value, and
    max and rms of |dev| over each half of the frames."""
    replay, recorded = np.asarray(replay, float), np.asarray(recorded, float)
    a = np.abs(replay - recorded)
    t_ns = np.asarray(steps, float) * float(timestep_fs) * 1e-6
    slope = float(np.polyfit(t_ns, a, 1)[0]) if a.size > 1 else 0.0
    h = a.size // 2
    return {"abs_dev_slope_per_ns": slope,
            "abs_dev_r_time": _pearson(t_ns, a),
            "abs_dev_r_value": _pearson(recorded, a),
            "halves": {"first": {"max": float(a[:h].max()),
                                 "rms": float(np.sqrt(np.mean(a[:h] ** 2)))},
                       "second": {"max": float(a[h:].max()),
                                  "rms": float(np.sqrt(np.mean(a[h:] ** 2)))}}}


def offset_by_one_stride(replay, colvar_col, rows) -> dict:
    """max |replay - COLVAR| with the COLVAR read one print stride early / late."""
    replay, colvar_col = np.asarray(replay, float), np.asarray(colvar_col, float)
    rows = np.asarray(rows)
    out = {}
    for name, shift in (("row_minus_1", -1), ("row_plus_1", 1)):
        r = rows + shift
        ok = (r >= 0) & (r < colvar_col.size)
        out[name] = float(np.max(np.abs(replay[ok] - colvar_col[r[ok]])))
    return out


def rounding_unit(x) -> np.ndarray:
    """Half a unit in the 6th significant digit of each value (LAMMPS ``%g``); 0.5e-6 at exactly 0,
    as the committed rounding records were drawn."""
    x = np.abs(np.asarray(x, float))
    return np.where(x > 0, half_unit("%g", x), 0.5e-6)


def near_cutoff_pairs(x, cell, cutoff: float) -> int:
    """Number of pairs with |d - cutoff| <= |h_i| + |h_j| (h the print rounding of each position), whose
    edge under a hard graph cutoff may differ between the run's positions and the dump's."""
    return len(near_cutoff_pair_list(x, cell, cutoff))


def near_cutoff_pair_list(x, cell, cutoff: float) -> list:
    """``[(i, j, d, r_ij)]`` for the pairs :func:`near_cutoff_pairs` counts (``r_ij`` the
    minimum-image vector from i to j, ``d`` its length)."""
    x = np.asarray(x, float)
    cell = np.asarray(cell, float)
    inv = np.linalg.inv(cell)
    w = np.linalg.norm(rounding_unit(x), axis=1)
    out = []
    for i in range(x.shape[0] - 1):
        f = (x[i + 1:] - x[i]) @ inv
        f -= np.round(f)
        r = f @ cell
        d = np.linalg.norm(r, axis=1)
        for k in np.flatnonzero(np.abs(d - cutoff) <= w[i] + w[i + 1:]):
            out.append((i, i + 1 + int(k), float(d[k]), r[k]))
    return out


_MODELS: dict = {}
_CUTOFF: list = []
_LOADED: list = []          # what _MODELS holds: [(paths, threads)] or empty

#: The most near-cutoff pairs :func:`flip_test` takes at one frame (it evaluates every
#: non-empty subset: 2**n - 1 forwards).
MAX_FLIP_PAIRS = 10


#: The ``kind`` of a :func:`_load` entry that is a metatomic model (its ``module.cv`` is
#: the CV); "campaign" is the name the experiments' replays use for it.
METATOMIC_KINDS = ("metatomic", "campaign")


def _labels(paths: dict, unique: bool) -> list:
    """The labels of ``{"<kind>:<label>": ...}`` keys, refusing any other key; with
    ``unique`` also two kinds of one label (the flip test and the rounding model key
    their results by the label alone, so the second would overwrite the first)."""
    labels = []
    for key in paths:
        kind, sep, label = str(key).partition(":")
        if not sep or not kind or not label:
            raise ValueError(f"a CV key is '<kind>:<label>', got {key!r}")
        labels.append(label)
    if unique and len(set(labels)) != len(labels):
        raise ValueError(f"two CVs share a label (the part after ':'): {sorted(paths)}; "
                         f"their results would overwrite each other")
    return labels


def _load(paths: dict, threads: int) -> None:
    """Load ``{"<kind>:<label>": (kind, path)}`` once per process; a kind in :data:`METATOMIC_KINDS`
    is a metatomic model whose ``module.cv`` is the CV, any other a plain TorchScript CV."""
    _labels(paths, unique=False)
    import torch
    want = (tuple((k, kind, str(p)) for k, (kind, p) in paths.items()), int(threads))
    if _LOADED and _LOADED[0] == want:
        return
    _LOADED.clear()
    torch.set_num_threads(int(threads))
    if any(kind in METATOMIC_KINDS for kind, _ in paths.values()):
        try:
            import metatomic.torch  # noqa: F401  (registers the classes the files use)
        except ImportError as exc:                    # pragma: no cover - env dependent
            raise SystemExit("metatomic CV files need metatomic-torch; the "
                             "control needs metatomic-torch (docs/env_es.md)") from exc
    _MODELS.clear()
    _CUTOFF.clear()
    for key, (kind, path) in paths.items():
        m = torch.jit.load(str(path), map_location="cpu")
        _MODELS[key] = (m.module.cv if kind in METATOMIC_KINDS else m).eval()
    cut = {float(m.encoder_logits.cutoff) for m in _MODELS.values()}
    if len(cut) != 1:
        raise ValueError(f"the CV files disagree on the graph cutoff: {sorted(cut)}")
    _CUTOFF.append(cut.pop())
    _LOADED.append(want)


def _eval(positions, cell) -> dict:
    import torch
    x = torch.as_tensor(np.asarray(positions, dtype=np.float64))
    c = torch.as_tensor(np.asarray(cell, dtype=np.float64))
    with torch.no_grad():
        return {k: float(m(x, c)) for k, m in _MODELS.items()}


def _eval_frame(job) -> tuple:
    from . import lammps_frames as lf
    dump, off = job
    fr = lf.read_frame_at(dump, off)
    if fr is None:
        raise RuntimeError(f"{dump}: torn frame at byte {off}")
    step, cell, _types, x = fr
    return int(step), _eval(x, cell), near_cutoff_pairs(x, cell, _CUTOFF[0])


def evaluate(dump, offsets, paths: dict, threads: int, workers: int) -> list:
    """``[(step, {model key: value}, near-cutoff pairs)]`` per frame offset, in order."""
    jobs = [(str(dump), int(o)) for o in offsets]
    if workers <= 1:
        _load(paths, threads)
        return [_eval_frame(j) for j in jobs]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_load, initargs=(paths, threads)) as pool:
        return pool.map(_eval_frame, jobs, chunksize=4)


def flip_test(dump, offset, frame: int, dev: dict, paths: dict, threads: int) -> dict:
    """At one frame, each CV's jump when every non-empty subset of the near-cutoff pairs is moved 1e-6 A
    across the cutoff, and the subset that best explains ``dev = replay - COLVAR`` (dev + jump smallest).
    More than :data:`MAX_FLIP_PAIRS` pairs is refused."""
    from . import lammps_frames as lf
    _labels(paths, unique=True)
    _load(paths, threads)
    _step, cell, _types, x = lf.read_frame_at(dump, offset)
    rc = _CUTOFF[0]
    import itertools
    near = near_cutoff_pair_list(x, cell, rc)
    if len(near) > MAX_FLIP_PAIRS:
        raise ValueError(f"{dump}: frame {frame} has {len(near)} pairs within rounding of "
                         f"the cutoff; the flip test tries all 2**n - 1 subsets and takes "
                         f"at most MAX_FLIP_PAIRS = {MAX_FLIP_PAIRS}")
    base = _eval(x, cell)
    pairs = []
    for i, j, d, _r in near:
        pairs.append({"i": int(i), "j": int(j), "d_dumped_minus_cutoff": d - rc})
    # every non-empty set of near pairs flipped together (a frame can have two)
    flips = []
    for n in range(1, len(near) + 1):
        for subset in itertools.combinations(range(len(near)), n):
            y = x.copy()
            for s in subset:
                i, j, d, r = near[s]
                target = rc + (1e-6 if d < rc else -1e-6)
                y[j] += r / d * (target - d)
            v = _eval(y, cell)
            flips.append({"pairs": list(subset),
                          "jump": {k.split(":", 1)[1]: v[k] - base[k] for k in paths}})
    out = {"frame": int(frame), "n_near_cutoff_pairs": len(pairs), "pairs": pairs,
           "flips": flips, "dev": {k: float(v) for k, v in dev.items()}}
    # the one set of flips that explains every CV at once: smallest max residual
    best = min(flips, key=lambda f: max(abs(dev[k] + f["jump"][k]) for k in dev),
               default=None)
    out["best_flip"] = None if best is None else {
        "pairs": best["pairs"],
        "residual": {k: abs(dev[k] + best["jump"][k]) for k in dev}}
    return out


def rounding_model(dump, offset, paths: dict, n_draws: int, seed: int,
                   threads: int, frame: int = 0) -> dict:
    """Spread of each CV when one frame's coordinates move within their print rounding."""
    from . import lammps_frames as lf
    _labels(paths, unique=True)
    _load(paths, threads)
    _step, cell, _types, x = lf.read_frame_at(dump, offset)
    base = _eval(x, cell)
    half = rounding_unit(x)
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in paths}
    for _ in range(n_draws):
        y = x + rng.uniform(-1.0, 1.0, size=x.shape) * half
        v = _eval(y, cell)
        for k in paths:
            diffs[k].append(v[k] - base[k])
    out = {"frame": int(frame), "n_draws": int(n_draws), "seed": int(seed),
           "move": "each coordinate uniform within +-half a unit of its 6th significant digit"}
    for k, d in diffs.items():
        d = np.asarray(d)
        # "sd" is the standard deviation over the draws (exempt in test_package_invariants.py)
        out[k.split(":", 1)[1]] = {"sd": float(np.std(d, ddof=1)) if d.size > 1 else 0.0,
                                   "max_abs": float(np.max(np.abs(d)))}
    return out


__all__ = ["STAT_KEYS", "colvar_rows", "deviation_stats", "evaluate", "flip_test",
           "near_cutoff_pair_list", "near_cutoff_pairs", "offset_by_one_stride",
           "replay_frames", "rounding_model", "rounding_unit", "sha256", "trend"]
