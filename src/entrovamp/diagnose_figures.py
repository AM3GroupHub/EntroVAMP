"""The figures ``entrovamp diagnose`` writes beside ``diagnosis.json``, one ``<kind>_<El>.png``
per kind of :data:`KINDS`, each drawn from numbers the diagnosis holds or records in its JSON.

Only ``per_atom_states`` needs the encode cache to be redrawn (:func:`redraw_figures`). State k has
the same colour in every figure (:data:`STATE_COLORS`). Drawing uses the Agg canvas; no global
backend is changed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

#: The figures, in the order they are drawn; each file is ``<kind>_<element>.png``.
KINDS = ("per_atom_states", "lag_scan_eigenvalues", "implied_timescales",
         "state_populations", "ck_test", "own_motion")
#: The figures that need the encode cache to be redrawn; the others need the JSON only.
NEEDS_CACHE = ("per_atom_states",)
#: Frames the per-atom image shows at most; a longer trajectory is subsampled.
MAX_FRAMES_SHOWN = 20000
#: Blocks of frames the populations are averaged over against time.
POPULATION_BLOCKS = 100
#: Per-atom label entropy, as a share of ln K, below which an atom is "locked" and at or
#: above which it is "full".
LOCKED_FRAC, FULL_FRAC = 0.1, 0.9

#: State k's colour in every figure: Okabe-Ito, then Paul Tol's muted set for K > 8.
STATE_COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
                "#F0E442", "#000000", "#332288", "#88CCEE", "#44AA99", "#117733",
                "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499")
_DPI = 150


def state_color(k: int) -> str:
    return STATE_COLORS[k % len(STATE_COLORS)]


def figure_path(out_json: str | Path, kind: str, element: str) -> Path:
    """``<kind>_<El>.png`` beside ``diagnosis.json``; beside any other JSON, prefixed with
    its stem."""
    out_json = Path(out_json)
    prefix = "" if out_json.name == "diagnosis.json" else f"{out_json.stem}_"
    return out_json.parent / f"{prefix}{kind}_{element}.png"


def per_atom_states(states: np.ndarray, K: int, n_show: int = MAX_FRAMES_SHOWN,
                    chunk: int = 20000) -> dict:
    """The per-atom image and its summary from ``(T, N)`` argmax labels.

    Per atom: label entropy ``H_a`` in nats and dominant state; atoms sorted by dominant
    state, then ``H_a``. The image holds every ``stride``-th frame, ``stride = max(1,
    T // n_show)``, as int8 (N x ceil(T / stride)); ``n_locked``, ``n_partial``, ``n_full``
    count atoms by :data:`LOCKED_FRAC` and :data:`FULL_FRAC`.
    """
    states = np.asarray(states)
    T, N = states.shape
    counts = np.zeros((N, K), dtype=np.int64)
    for s in range(0, T, chunk):
        blk = states[s:s + chunk]
        for k in range(K):
            counts[:, k] += (blk == k).sum(axis=0)
    freq = counts / max(T, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.sum(np.where(freq > 0, freq * np.log(freq), 0.0), axis=1)
    dominant = np.argmax(freq, axis=1)
    order = np.lexsort((H, dominant))
    stride = max(1, T // int(n_show))
    raster = states[::stride].T[order].astype(np.int8 if K <= 127 else np.int16)
    h_max = np.log(K) if K > 1 else 1.0
    n_locked = int((H < LOCKED_FRAC * h_max).sum())
    n_full = int((H >= FULL_FRAC * h_max).sum())
    return {"frames": [0, int(T)], "stride": int(stride), "n_show": int(n_show),
            "H_a": H, "order": order, "dominant": dominant, "raster": raster,
            "H_a_mean": float(H.mean()) if N else 0.0, "n_locked": n_locked,
            "n_full": n_full, "n_partial": int(N - n_locked - n_full)}


def per_atom_summary(pa: dict) -> dict:
    """The JSON part of :func:`per_atom_states`: no per-atom array."""
    return {"frames": pa["frames"], "stride": pa["stride"], "n_show": pa["n_show"],
            "H_a_mean": pa["H_a_mean"], "n_locked": pa["n_locked"],
            "n_partial": pa["n_partial"], "n_full": pa["n_full"],
            "classes": (f"H_a in nats per atom over every frame: locked below "
                        f"{LOCKED_FRAC:g} ln K, full at or above {FULL_FRAC:g} ln K, "
                        f"partial in between"),
            "order": "dominant state, then H_a"}


def populations_by_time(states: np.ndarray, probs: np.ndarray, K: int,
                        n_blocks: int = POPULATION_BLOCKS) -> dict:
    """Argmax share and mean soft weight of each state in ``n_blocks`` consecutive
    blocks of every cached frame (all atoms pooled; the soft mean in float64)."""
    T = int(states.shape[0])
    edges = np.unique(np.linspace(0, T, min(int(n_blocks), T) + 1).astype(int))
    hard, soft = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        c = np.bincount(np.asarray(states[a:b]).reshape(-1), minlength=K)[:K]
        hard.append(c / max(c.sum(), 1))
        soft.append(np.asarray(probs[a:b]).reshape(-1, K).mean(axis=0, dtype=np.float64))

    def rounded(m):
        return [[float(f"{x:.6g}") for x in row] for row in m]
    return {"block_edges_frames": [int(e) for e in edges], "hard": rounded(hard),
            "soft": rounded(soft), "frames": [0, T]}


class _Skip(Exception):
    """A figure that cannot be drawn from what the report holds; the message is why."""


def _canvas(figsize):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=_DPI, bbox_inches="tight", facecolor="white")


def _time_axis(report: dict) -> tuple[float, str]:
    """``(scale, unit)``: frames times ``scale`` is the time in ``unit`` (ns past 1 ns
    of trajectory, else ps), or frames when the frame spacing is unknown."""
    dt = (report.get("trajectory") or {}).get("dt_ps")
    if dt is None:
        return 1.0, "frames"
    total = float(report["n_frames_cached"]) * float(dt)
    return (float(dt) * 1e-3, "ns") if total >= 1000.0 else (float(dt), "ps")


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _windows(report: dict) -> list[tuple[str, int, int]]:
    """``(label, start, stop)`` of the decision and report windows, in frames."""
    win = report.get("windows") or {}
    out = []
    dec, rep = win.get("decision"), win.get("report")
    if dec and not dec.get("is_report_window"):
        out.append(("decision window", int(dec["start"]), int(dec["stop"])))
    if rep:
        label = "report window" + (" = decision window" if dec and
                                   dec.get("is_report_window") else "")
        out.append((label, int(rep["start"]), int(rep["stop"])))
    return out


def _report_span(report: dict) -> str:
    """`` [start, stop)`` of the report window, with its step when it is not 1; empty
    without one."""
    rw = (report.get("windows") or {}).get("report") or {}
    if not rw:
        return ""
    step = int(rw.get("step", 1) or 1)
    return (f" [{rw['start']}, {rw['stop']})"
            + ("" if step == 1 else f", every {_ordinal(step)} frame"))


def _check_line(report: dict, name: str, label: str) -> str:
    c = ((report.get("gate") or {}).get("checks") or {}).get(name)
    if not c:
        return f"{label}: not in this report"
    status = "N/A" if c["status"] == "not applicable" else c["status"].upper()
    return f"{label}: {status}"


def _training_lag(report: dict) -> tuple[int | None, str]:
    mk = report.get("markov_by_window") or {}
    if mk.get("training_lag") is not None:
        return int(mk["training_lag"]), "training lag"
    scan = report.get("lag_scan")
    if scan:
        return int(scan["lags_frames"][0]), "lag_min"
    return None, ""


def _log_x(ax) -> None:
    """A log lag axis with labels on the decades only (minor labels collide)."""
    from matplotlib.ticker import NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())


def _eig_colors(K: int) -> list:
    from matplotlib import colormaps
    seq = colormaps["viridis"]
    rest = [seq(x) for x in np.linspace(0.0, 0.8, max(K - 1, 1))]
    return ["0.55"] + rest[:K - 1]


def plot_per_atom_states(report: dict, pa: dict, path: Path):
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    K, el = int(report["K"]), report["element"]
    raster = pa["raster"]
    N = raster.shape[0]
    stride, T = pa["stride"], pa["frames"][1]
    scale, unit = _time_axis(report)
    rare = set((report.get("states") or {}).get("rare_states") or [])
    cmap = ListedColormap([state_color(k) for k in range(K)])
    norm = BoundaryNorm(np.arange(-0.5, K + 0.5, 1.0), cmap.N)
    h_max = np.log(K) if K > 1 else 1.0
    h_cmap, h_norm = colormaps["magma"], Normalize(vmin=0.0, vmax=h_max)

    fig = _canvas((14.5, 5.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 10], width_ratios=[25, 0.4, 2.6,
                                                                       0.6, 0.4],
                          hspace=0.04, wspace=0.05)
    ax = fig.add_subplot(gs[1, 0])
    top = fig.add_subplot(gs[0, 0], sharex=ax)
    t_end = raster.shape[1] * stride * scale
    im = ax.imshow(raster, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm,
                   extent=[0.0, t_end, N, 0])
    wins = _windows(report)
    for i, (label, a, b) in enumerate(wins):
        y = len(wins) - 1 - i
        top.barh(y, (b - a) * scale, left=a * scale, height=0.8,
                 color="0.35" if "decision" in label else "0.6")
        top.text((a + b) / 2 * scale, y, f"{label} [{a}, {b})", ha="center",
                 va="center", color="white", fontsize=7.5, fontweight="bold")
        for x in (a, b):
            if 0 < x < T:
                ax.axvline(x * scale, color="white", ls="--", lw=1.3)
    top.set_ylim(-0.5, max(len(wins), 1) - 0.5)
    top.set_axis_off()
    shown = "every frame shown" if stride == 1 else f"every {_ordinal(stride)} frame shown"
    ax.set_xlabel(f"time ({unit}); {shown}")
    ax.set_ylabel("atom (sorted by dominant state, then $H_a$)")
    ax.set_xlim(0.0, t_end)
    top.set_title(f"{el}: per-atom hard-state trajectory   N = {N}, K = {K}   |   "
                  f"locked / partial / full = {pa['n_locked']} / {pa['n_partial']} / "
                  f"{pa['n_full']}\nargmax (hard) labels of every cached frame "
                  f"[0, {T}); $H_a$ and the classes from all of them", fontsize=10.5)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 1]), ticks=range(K))
    cb.ax.set_yticklabels([f"{k} (rare)" if k in rare else str(k) for k in range(K)])
    cb.set_label("state (argmax)")
    fig.add_subplot(gs[1, 2]).set_axis_off()
    ax_h = fig.add_subplot(gs[1, 3])
    ax_h.imshow(pa["H_a"][pa["order"]].reshape(-1, 1), aspect="auto", cmap=h_cmap,
                norm=h_norm, extent=[0, 1, N, 0], interpolation="nearest")
    ax_h.set_xticks([])
    ax_h.set_yticks([])
    ax_h.set_title(f"$H_a$\nmean {pa['H_a_mean']:.3f}", fontsize=9)
    ticks = [0.0] + ([np.log(2)] if K > 2 else []) + [h_max]
    labels = ["0"] + (["ln 2"] if K > 2 else []) + [f"ln {K}" if K > 1 else "1"]
    cb_h = fig.colorbar(ScalarMappable(cmap=h_cmap, norm=h_norm),
                        cax=fig.add_subplot(gs[1, 4]), ticks=ticks)
    cb_h.ax.set_yticklabels(labels, fontsize=8)
    cb_h.set_label("$H_a$, label entropy per atom (nats)", fontsize=9)
    _save(fig, path)
    return fig


def plot_lag_scan_eigenvalues(report: dict, path: Path):
    scan, K, el = report["lag_scan"], int(report["K"]), report["element"]
    x = np.asarray(scan["lags_ps"], dtype=float)
    eig = np.asarray(scan["eig"], dtype=float)
    thresh, tmax = float(scan["thresh"]), float(scan["tmax_ps"])
    within = x <= tmax
    colors = _eig_colors(K)
    fig = _canvas((9.4, 5.8))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.1, right=0.72, top=0.76, bottom=0.1)
    for k in range(K):
        dashed = k == K - 1 and K > 1 and bool((eig[within, k] < thresh).any())
        if k == 0:
            # stationary eigenvalue dashed on top, so a slow lambda_2 near 1 stays visible
            ax.plot(x, eig[:, 0], ls=(0, (4, 3)), lw=1.3, color=colors[0],
                    label=r"$\lambda_1$ (stationary)", zorder=8)
            continue
        ax.plot(x, eig[:, k], "--" if dashed else "-", lw=2.2, color=colors[k],
                marker="o", ms=3, label=rf"$\lambda_{{{k + 1}}}$"
                + ("  (below the tolerance)" if dashed else ""),
                zorder=6 if dashed else 5)
    ax.axhline(0.0, color="k", lw=0.8, ls=":")
    ax.axhline(thresh, color="0.25", lw=1.0, ls="--",
               label=f"tolerance {thresh:g}")
    if tmax < x[-1]:
        ax.axvspan(tmax, x[-1] * 1.05, color="0.85", zorder=0,
                   label=f"lag > tmax = {tmax:g} ps (not read)")
        ax.axvline(tmax, color="0.4", lw=1.0)
    lag, what = _training_lag(report)
    dt = (report.get("trajectory") or {}).get("dt_ps")
    if lag is not None and dt is not None:
        ax.axvline(lag * float(dt), color="0.1", lw=1.2, ls="-.",
                   label=f"{what} {lag} frames = {lag * float(dt):.3g} ps")
    _log_x(ax)
    ax.set_xlim(x[0] * 0.8, x[-1] * 1.05)
    ax.set_ylim(min(-0.25, float(np.nanmin(eig)) - 0.05), 1.05)
    ax.set_xlabel(r"lag $\tau$ (ps)")
    ax.set_ylabel(r"eigenvalue of the soft $T(\tau)$")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    over = (f"{_check_line(report, 'oversplit', 'over-split check')}: "
            f"min $\\lambda_K$ = {scan['min_eig']:.3f} at {scan['min_eig_lag_ps']:.3g} ps "
            f"({scan['n_lags_below_thresh']} of {scan['n_lags_upto_tmax']} lags "
            f"$\\leq$ {tmax:g} ps below {thresh:g})")
    gap = _gap_text(report)
    ax.set_title(f"{el}: eigenvalues against the lag, of the {_scan_source(report)}\n"
                 f"{over}\n{gap}", fontsize=9, loc="left")
    _save(fig, path)
    return fig


def _gap_text(report: dict) -> str:
    c = ((report.get("gate") or {}).get("checks") or {}).get("spectral_gap") or {}
    head = _check_line(report, "spectral_gap", "spectral-gap check")
    if c.get("status") in ("passed", "failed") and c.get("gap_index") is not None:
        i = int(c["gap_index"])
        r = c.get("largest_ratio")
        ratio = r"$\infty$" if r is None else f"{r:.3g}"
        limit = "off" if c.get("gap_max") is None else f"gap_max {c['gap_max']:g}"
        return (f"{head}: largest $t_{{{i}}}/t_{{{i + 1}}}$ = {ratio} at the first lag "
                f"({limit})")
    if c.get("status") == "not applicable":
        return f"{head}: no ratio of timescales to judge"
    return head


def _scan_source(report: dict) -> str:
    """The subtitle: the lag scan is the soft T(tau) on every cached frame, then, on a
    second line, the windows' ranges for comparison."""
    n = int(report["n_frames_cached"])
    wins = ", ".join(f"{label.replace(' window', '')} [{a}, {b})"
                     for label, a, b in _windows(report))
    head = (f"soft $T(\\tau)$ estimated on every cached frame [0, {n}), all "
            f"{report['N']} atoms pooled")
    return head if not wins else (f"{head}\n(not on a window alone; for reference the "
                                  f"windows are {wins})")


def plot_implied_timescales(report: dict, path: Path):
    """The implied timescales at the lags the gate reads (lag <= tmax; beyond it the
    eigenvalues are noise), or at the first lag alone when none is at or below tmax."""
    from .states.transition import implied_timescales

    scan, K, el = report["lag_scan"], int(report["K"]), report["element"]
    x_all = np.asarray(scan["lags_ps"], dtype=float)
    tmax = float(scan["tmax_ps"])
    keep = x_all <= tmax
    first_only = not keep.any()
    if first_only:
        keep = np.arange(len(x_all)) == 0
    x = x_all[keep]
    eig = np.asarray(scan["eig"], dtype=float)[keep]
    ts = np.array([implied_timescales(row, lag) for row, lag in zip(eig, x)])  # (n, K-1)
    ts[~np.isfinite(ts)] = np.nan
    colors = _eig_colors(K)
    fig = _canvas((9.4, 5.6))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.1, right=0.74, top=0.8, bottom=0.11)
    for j in range(K - 1):
        ax.plot(x, ts[:, j], "-", marker="o", ms=3, lw=2.0, color=colors[j + 1],
                label=f"$t_{{{j + 2}}}$")
    # a lone first lag beyond tmax sits inside the axis, not on its right edge
    lo_x, hi_x = 0.0, max(tmax, x[-1]) * (1.3 if first_only else 1.02)
    # positive x only: the y axis is logarithmic
    ref = np.linspace(hi_x / 400.0, hi_x, 400)
    ax.plot(ref, ref, "k--", lw=1.0, alpha=0.6, label=r"$t = \tau$")
    finite = ts[np.isfinite(ts)]
    y_lo = min(x[0], finite.min() if finite.size else x[0]) * 0.5
    # the highest point any curve reaches (the t = tau line ends at hi_x)
    top = max(hi_x, finite.max() if finite.size else hi_x)
    ax.fill_between(ref, y_lo, ref, color="0.85", zorder=0,
                    label=r"unresolved ($t < \tau$)")
    lag, what = _training_lag(report)
    dt = (report.get("trajectory") or {}).get("dt_ps")
    if lag is not None and dt is not None:
        ax.axvline(lag * float(dt), color="0.1", lw=1.2, ls="-.",
                   label=f"{what} {lag} frames = {lag * float(dt):.3g} ps")
    c = ((report.get("gate") or {}).get("checks") or {}).get("spectral_gap") or {}
    box = None
    if c.get("status") in ("passed", "failed") and c.get("gap_index") is not None:
        i = int(c["gap_index"])
        t_ps = c["timescales_ps"]
        lam = c.get("eigenvalues") or []
        hi = t_ps[i - 2] if i - 2 < len(t_ps) else None
        if hi is None and i - 1 < len(lam) and lam[i - 1] is not None and lam[i - 1] >= 1:
            hi = top = top * 3.0                  # an infinite t_i: drawn above all
        low = t_ps[i - 1] if i - 1 < len(t_ps) else None
        if hi is not None and low is not None:
            x0 = float(c["lag_ps"])
            if hi / low >= 3.0:
                # a double arrow only where it is long enough to read as one
                ax.annotate("", xy=(x0, low), xytext=(x0, hi),
                            arrowprops={"arrowstyle": "<->", "color": "k", "lw": 1.4})
            r = c.get("largest_ratio")
            ratio = "infinite" if r is None else f"{r:.3g}"
            limit = ("check off" if c.get("gap_max") is None
                     else f"gap_max {c['gap_max']:g}")
            box = ax.text(0.03, 0.97, f"at the first lag ({x0:.3g} ps):\n"
                                f"$t_{{{i}}}/t_{{{i + 1}}}$ = {ratio} ({limit}: "
                                f"{c['status']})",
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"boxstyle": "round", "fc": "white", "ec": "0.6",
                          "alpha": 0.95}, zorder=10)
    ax.set_yscale("log")
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(y_lo, top * 3.0)
    ax.set_xlabel(r"lag $\tau$ (ps)")
    ax.set_ylabel(r"implied timescale $t_i = -\tau / \ln \lambda_i$ (ps)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    n_all = len(x_all)
    if first_only:
        shown = (f"no scanned lag is $\\leq$ tmax = {tmax:g} ps: only the first of "
                 f"the {n_all}, {x[0]:.3g} ps, which the spectral-gap check reads")
    else:
        shown = (f"{len(x)} of the {n_all} scanned lags shown: lag $\\leq$ tmax = "
                 f"{tmax:g} ps, the lags the gate reads"
                 + ("" if len(x) == n_all else "; longer lags are not drawn"))
    ax.set_title(f"{el}: implied timescales against the lag, from the "
                 f"{_scan_source(report)}\n{shown}\n{_gap_text(report)}",
                 fontsize=9, loc="left")
    if box is not None:
        _clear_box(fig, ax, box, y_lo, top)
    _save(fig, path)
    return fig


def _clear_box(fig, ax, box, y_lo: float, top: float, margin: float = 0.03) -> None:
    """Raise the top of the log y axis so that no curve (none reaches above ``top``)
    passes under the text box ``box`` at the top of the axes."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    edge = box.get_bbox_patch().get_window_extent(r).y0
    ab = ax.get_window_extent(r)
    frac = (edge - ab.y0) / ab.height - margin
    if frac <= 0.1:              # a box filling the axes: keep the default headroom
        return
    span = (np.log(top) - np.log(y_lo)) / frac
    ax.set_ylim(y_lo, max(float(np.exp(np.log(y_lo) + span)), top * 1.5))


def plot_state_populations(report: dict, path: Path):
    pops, st = report["populations_by_time"], report["states"]
    K, el = int(report["K"]), report["element"]
    edges = np.asarray(pops["block_edges_frames"], dtype=float)
    scale, unit = _time_axis(report)
    t = (edges[:-1] + edges[1:]) / 2 * scale
    rare = set(st.get("rare_states") or [])
    # the legend gets a row of its own under both panels, sized to its entries
    n_entries = K + 2
    ncol = min(n_entries, 5)
    leg_rows = -(-n_entries // ncol)
    fig = _canvas((13.0, 7.0 + 0.25 * leg_rows))
    gs = fig.add_gridspec(3, 2, width_ratios=[3.2, 1],
                          height_ratios=[1, 1, 0.09 * leg_rows + 0.03],
                          hspace=0.5, wspace=0.18)
    rows = (("hard", "occupancy", "argmax (hard) share"),
            ("soft", "soft_weight", "mean soft weight"))
    # a share of 0 is a gap on the log axis; a state with a gap in either panel gets
    # markers in both, so isolated blocks stay visible and the one legend matches
    sparse = np.zeros(K, dtype=bool)
    for key, _, _ in rows:
        sparse |= (np.asarray(pops[key], dtype=float) <= 0).any(axis=0)
    for r, (key, st_key, what) in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0])
        series = np.asarray(pops[key], dtype=float)
        for k in range(K):
            y = np.where(series[:, k] > 0, series[:, k], np.nan)
            ax.plot(t, y, color=state_color(k), lw=1.6,
                    ls="--" if k in rare else "-", marker="o" if sparse[k] else None,
                    ms=2.5, label=f"state {k}" + (" (rare)" if k in rare else ""))
        ax.axhline(1.0 / K, color="0.5", ls=":", lw=1.0, label=f"uniform 1/K = {1 / K:.3g}")
        if key == "hard":
            ax.axhline(st["rare_threshold"], color="0.3", ls="-.", lw=0.9,
                       label=f"rare below {st['rare_threshold']:g}")
        for label, a, b in _windows(report):
            for x in (a, b):
                if 0 < x < edges[-1]:
                    ax.axvline(x * scale, color="0.3", ls="--", lw=0.9)
        # log: a rare state sits decades below the others
        ax.set_yscale("log")
        # floor: the smallest positive value of the series and of the report-window bars
        bar_vals = np.asarray(st.get(st_key) or [], dtype=float)
        pos = np.concatenate([series[series > 0], bar_vals[bar_vals > 0]])
        lo = min(float(pos.min()) if pos.size else 1e-3, st["rare_threshold"]) / 2.0
        ax.set_ylim(max(lo, 1e-6), 1.5)
        ax.set_xlim(edges[0] * scale, edges[-1] * scale)
        ax.set_xlabel(f"time ({unit})")
        ax.set_ylabel(f"{what} (log scale)")
        ax.set_title(f"{what} per state against time (dashed lines: window edges)",
                     fontsize=9.5, loc="left")
        if r == 0:
            handles, labels = ax.get_legend_handles_labels()
        bx = fig.add_subplot(gs[r, 1])
        vals = st.get(st_key)
        if vals is None:
            bx.set_axis_off()
            continue
        # the time series' floor; top 6, headroom for a value printed over a bar near 1
        bx.set_yscale("log")
        y_lo, y_hi = ax.get_ylim()
        bx.set_ylim(y_lo, max(y_hi, 6.0))
        bars = bx.bar(range(K), [max(v, y_lo) for v in vals],
                      color=[state_color(k) for k in range(K)], edgecolor="black",
                      lw=0.5)
        for k, bar in enumerate(bars):
            if k in rare:
                bar.set_hatch("///")
            # vertical beyond five bars; a white ground keeps a value on the 1/K line legible
            bx.text(k, max(vals[k], y_lo) * 1.15, f"{vals[k]:.3g}", ha="center",
                    va="bottom", fontsize=8 if K <= 5 else 7,
                    rotation=0 if K <= 5 else 90, zorder=4,
                    bbox={"fc": "white", "ec": "none", "pad": 0.6})
        bx.axhline(1.0 / K, color="0.5", ls=":", lw=1.0, zorder=3)
        bx.set_xticks(range(K))
        bx.set_xticklabels([f"{k}\nrare" if k in rare else str(k) for k in range(K)])
        if r == 1:          # once, under the lower panel
            bx.set_xlabel("state")
        bx.set_title("report window" + _report_span(report), fontsize=9.5)
    lax = fig.add_subplot(gs[2, :])
    lax.set_axis_off()
    lax.legend(handles, labels, loc="center", ncol=ncol, fontsize=8.5, frameon=False)
    bs = int(np.median(np.diff(edges)))
    fig.suptitle(f"{el}: state populations (K = {K}). Against time: every cached frame "
                 f"[0, {int(edges[-1])}) in blocks of {bs} frames, all atoms; argmax "
                 f"(hard) labels above, soft weights below.\nBars: the report window"
                 + _report_span(report) + ", as in the state table of diagnosis.log.",
                 fontsize=11, x=0.06, ha="left")
    _save(fig, path)
    return fig


def plot_ck_test(report: dict, path: Path):
    ck, K, el = report["ck_test"], int(report["K"]), report["element"]
    est = np.asarray(ck["estimated"], dtype=float)
    pred = np.asarray(ck["predicted"], dtype=float)
    lags = np.asarray(ck["lags_frames"], dtype=float)
    dt = ck.get("dt_ps")
    x, unit = (lags * dt, "ps") if dt is not None else (lags, "frames")
    active = [i for i in range(K) if est[0][i, i] > 0.01]
    if not active:
        raise _Skip("no state holds its atoms over one lag (every T_ii <= 0.01)")
    dropped = [i for i in range(K) if i not in active]
    tau = (f"{ck['lag_frames']} frames" + ("" if dt is None else
                                           f" = {ck['lag_frames'] * dt:.3g} ps"))
    note = ("" if not dropped else
            f"; not shown (T_ii <= 0.01 at one lag): state(s) {dropped}")
    a, b = ck["frames"]
    # two lines: one would be wider than the figure at small K
    head = (f"{el}: Chapman-Kolmogorov test of the soft $T(\\tau)$, $\\tau$ = {tau}\n"
            f"estimated on the report window, frames [{a}, {b}), all atoms pooled{note}")
    if len(active) <= 8:
        n = len(active)
        fig = _canvas((2.7 * n + 0.8, 2.3 * n + 0.9))
        axes = fig.subplots(n, n, squeeze=False, sharex=True, sharey=True)
        for ri, si in enumerate(active):
            for ci, sj in enumerate(active):
                ax = axes[ri, ci]
                ax.plot(x, est[:, si, sj], "o-", color="k", ms=4, lw=1.4,
                        label="estimated $T(n\\tau)$")
                ax.plot(x, pred[:, si, sj], "s--", color="0.55", ms=4, lw=1.4,
                        label="predicted $T(\\tau)^n$")
                ax.set_ylim(-0.05, 1.05)
                ax.grid(True, alpha=0.3)
                if si == sj:
                    ax.set_facecolor(_tint(state_color(si)))
                if ri == 0:
                    ax.set_title(f"to {sj}", fontsize=10, color=state_color(sj),
                                 fontweight="bold")
                if ci == 0:
                    ax.set_ylabel(f"from {si}\n$T_{{ij}}$", fontsize=10)
                    ax.yaxis.label.set_color(state_color(si))
                if ri == n - 1:
                    ax.set_xlabel(f"lag ({unit})", fontsize=9)
        axes[0, n - 1].legend(fontsize=7.5, loc="best")
        fig.suptitle(head, fontsize=10.5, x=0.02, ha="left")
        fig.subplots_adjust(top=1.0 - 1.1 / (2.3 * n + 0.9) - 0.02)
    else:
        n_cols = 4
        n_rows = math.ceil(len(active) / n_cols)
        fig = _canvas((4.0 * n_cols, 3.0 * n_rows + 0.6))
        axes = fig.subplots(n_rows, n_cols, squeeze=False)
        for idx, s in enumerate(active):
            ax = axes[divmod(idx, n_cols)]
            ax.plot(x, est[:, s, s], "o-", color="k", ms=4, label="estimated")
            ax.plot(x, pred[:, s, s], "s--", color="0.55", ms=4, label="predicted")
            ax.set_facecolor(_tint(state_color(s)))
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"state {s}: $T_{{{s}{s}}}$", color=state_color(s))
            ax.set_xlabel(f"lag ({unit})")
            if idx == 0:
                ax.legend(fontsize=8)
        for idx in range(len(active), n_rows * n_cols):
            axes[divmod(idx, n_cols)].set_axis_off()
        fig.suptitle(head + " (K > 8: diagonal only)", fontsize=10.5, x=0.02, ha="left")
    _save(fig, path)
    return fig


def _tint(color: str, alpha: float = 0.13):
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def plot_own_motion(report: dict, path: Path):
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.transforms import ScaledTranslation

    om, el = report["own_motion"], report["element"]
    K, cut, n_min = int(om["K"]), float(om["theta_cut"]), int(om["n_min"])
    th = np.full((K, K), np.nan)
    nev = np.zeros((K, K), dtype=np.int64)
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            a, b = min(i, j), max(i, j)
            v = om["theta"][a][b]
            th[i, j] = np.nan if v is None else v
            nev[i, j] = om["n_events"][a][b]
    wy = set(om.get("wyckoff_ids") or [])
    merged = {(min(i, j), max(i, j)) for i, j, _ in om.get("merge_pairs") or []}
    guard = {(min(i, j), max(i, j)) for i, j, _ in om.get("guard_pairs") or []}
    size = max(4.5, 1.25 * K + 2.5)
    # height: the square matrix plus three title lines and three legend lines
    fig = _canvas((size + 1.6, size + 1.5))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(bottom=1.25 / (size + 1.5), top=1.0 - 0.95 / (size + 1.5),
                        left=0.08, right=0.86)
    norm = TwoSlopeNorm(vmin=0.0, vcenter=cut, vmax=1.0)
    im = ax.imshow(np.ma.masked_invalid(th), cmap="PuOr", norm=norm)
    ax.set_facecolor("0.9")
    for i in range(K):
        for j in range(K):
            if i == j:
                ax.text(j, i, "-", ha="center", va="center", color="0.5")
                continue
            v = th[i, j]
            pair = (min(i, j), max(i, j))
            thin = nev[i, j] < n_min
            txt = ("n/a" if not np.isfinite(v) else f"{v:.3f}") + f"\n{nev[i, j]} x"
            dark = np.isfinite(v) and abs(v - cut) > 0.3
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if dark else "black",
                    style="italic" if thin else "normal")
            if pair in merged:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k",
                                       lw=3.0))
            elif pair in guard:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k",
                                       lw=2.0, ls="--"))
            if thin:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.4",
                                       lw=0.0, hatch="..."))
    labels = [f"{k} W" if k in wy else str(k) for k in range(K)]
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for tick_set in (ax.get_xticklabels(), ax.get_yticklabels()):
        for k, tl in enumerate(tick_set):
            tl.set_color(state_color(k))
            if k in wy:
                tl.set_fontweight("bold")
    ax.set_xlabel("state")
    ax.set_ylabel("state")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\theta$ = P(displacement at a change > at a stay)")
    cb.ax.axhline(cut, color="k", lw=1.5)
    ticks = [v for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if abs(v - cut) > 0.08] + [cut]
    cb.set_ticks(sorted(ticks))
    cb.set_ticklabels([f"cut {v:g}" if v == cut else f"{v:g}" for v in sorted(ticks)])
    handles = [Patch(fill=False, ec="k", lw=3.0, label=f"merged: $\\theta$ < {cut:g} "
                                                        f"on $\\geq$ {n_min} crossings"),
               Patch(fill=False, ec="k", lw=2.0, ls="--",
                     label="below the cut, kept: both Wyckoff sites"),
               Patch(fc="white", ec="0.4", hatch="...",
                     label=f"thin: < {n_min} crossings (italic)")]
    # the legend hangs a fixed 0.6 in under the matrix; the saved figure is cropped
    ax.legend(handles=handles, fontsize=8, loc="upper center", ncol=1, frameon=False,
              bbox_to_anchor=(0.5, 0.0),
              bbox_transform=ax.transAxes + ScaledTranslation(0.0, -0.6,
                                                              fig.dpi_scale_trans))
    check = ((report.get("gate") or {}).get("checks") or {}).get("own_motion") or {}
    comps = ", ".join("{" + ",".join(map(str, g)) + "}" for g in om.get("components", []))
    status = check.get("status", "").upper()
    wy_txt = ",".join(map(str, sorted(wy))) or "none"
    fr = om.get("frames")
    span = "" if not fr else f" on every cached frame [{fr[0]}, {fr[1]})"
    ax.set_title(f"{el}: own-motion test, argmax (hard) labels and displacements{span}\n"
                 f"W = {om['window_frames']} frames = {om['window_ps']:g} ps; cell: "
                 f"$\\theta$ and crossings\n"
                 f"{status}: K = {K} -> {om.get('M', K)} distinct state(s) {comps}; "
                 f"Wyckoff states (W): {wy_txt}", fontsize=9.5, loc="left")
    _save(fig, path)
    return fig


def _why_not(kind: str, report: dict, pa: dict | None) -> str | None:
    """Why ``kind`` cannot be drawn from ``report`` (and ``pa``), or None."""
    K = int(report["K"])
    if kind == "per_atom_states":
        return None if pa is not None else "needs the encode cache's labels"
    if kind in ("lag_scan_eigenvalues", "implied_timescales"):
        if report.get("lag_scan") is None:
            return ("no lag_scan block in the config, so there are no eigenvalues "
                    "against the lag (add lag_scan: {lag_min: <training lag in "
                    "frames>})")
        if K < 2:
            return "K = 1: no eigenvalue but the stationary one"
        return None
    if kind == "state_populations":
        return (None if report.get("populations_by_time") else
                "no populations_by_time in the report: it needs the encode cache")
    if kind == "ck_test":
        ck = report.get("ck_test")
        if ck is None:
            return "no ck_test in the report: it needs the encode cache"
        if ck.get("status") == "not run":
            return ck["reason"]
        return None
    if kind == "own_motion":
        om = report.get("own_motion")
        if om is None:
            check = ((report.get("gate") or {}).get("checks") or {}).get("own_motion")
            why = (check or {}).get("reason", "no own_motion block in the report")
            return f"the own-motion check did not run ({why})"
        if om.get("status") != "ran":
            return f"the own-motion check {om.get('status')}: {om.get('reason')}"
        return None
    raise ValueError(f"unknown figure {kind!r}")


def draw_figures(report: dict, out_json: str | Path, per_atom: dict | None = None,
                 skipped: dict | None = None, kinds=KINDS) -> dict:
    """Draw every figure of ``kinds`` the report allows, beside ``out_json``; never raises.

    ``per_atom`` is :func:`per_atom_states` of the cache's labels (None skips that figure);
    ``skipped`` carries reasons already known. Returns ``{"written": [file names],
    "skipped": {kind: reason}}``.
    """
    skipped = dict(skipped or {})
    written: list[str] = []
    try:
        import matplotlib  # noqa: F401  (the dependency; nothing global is set)
    except Exception as exc:                                   # pragma: no cover
        for kind in kinds:
            skipped.setdefault(kind, f"matplotlib could not be imported: {exc}")
        return {"written": written, "skipped": skipped}
    for kind in kinds:
        if kind in skipped:
            continue
        why = _why_not(kind, report, per_atom)
        if why is not None:
            skipped[kind] = why
            continue
        path = figure_path(out_json, kind, report["element"])
        fn = globals()[f"plot_{kind}"]
        try:
            if kind == "per_atom_states":
                fn(report, per_atom, path)
            else:
                fn(report, path)
        except _Skip as exc:
            skipped[kind] = str(exc)
            continue
        except Exception as exc:
            skipped[kind] = f"plotting failed: {type(exc).__name__}: {exc}"
            continue
        written.append(path.name)
    return {"written": written, "skipped": {k: skipped[k] for k in kinds if k in skipped}}


def redraw_figures(json_path: str | Path) -> dict:
    """Redraw the figures of an existing ``diagnosis.json`` beside it, without rewriting it.

    Figures the JSON cannot supply (``per_atom_states``; populations and CK test of an older
    report) read the encode cache it names, or are skipped with the reason. Returns
    ``{"written", "skipped"}`` as :func:`draw_figures` does.
    """
    from .diagnose import figure_data
    from .entropy.pipeline import open_encode_cache

    json_path = Path(json_path)
    report = json.loads(json_path.read_text())
    skipped: dict = {}
    pa = None
    try:
        cache = open_encode_cache({"run_dir": report["run_dir"],
                                   "probs_file": report["probs_file"],
                                   "element": report["element"]})
        cache.n_frames
    except Exception as exc:
        why = (f"needs the encode cache ({report.get('probs_file')}), which could not "
               f"be opened: {type(exc).__name__}: {exc}")
        skipped["per_atom_states"] = why
        for kind, key in (("state_populations", "populations_by_time"),
                          ("ck_test", "ck_test")):
            if key not in report:
                skipped[kind] = why
    else:
        missing = [k for k in ("populations_by_time", "ck_test") if k not in report]
        extra, pa, why = figure_data(report, cache, only=("per_atom_states", *missing))
        report.update(extra)
        skipped.update(why)
    return draw_figures(report, json_path, per_atom=pa, skipped=skipped)
