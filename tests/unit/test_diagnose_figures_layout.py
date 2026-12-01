"""The diagnose figures' layout: no text sits on other text, every legend is inside.

Each figure is drawn from a synthetic diagnosis at K = 2, 5 and 8 (the K = 5 and 8
chains have a rare state, so its "(rare)" labels are in the legends and ticks), with
matplotlib's Agg renderer, and the window extents of every text-bearing artist --
axes titles (centre, left and right), the suptitle, axis labels, legends, the tick
labels drawn (ticks in view only), ``ax.text`` (a value over a bar, a cell's text)
and figure texts -- are compared pairwise. A pair that overlaps is a defect a reader
sees (a legend entry on a panel title was the first one reported; a bar value on
its panel title and a "k / rare" tick on the title below came next); so is a legend
that runs off the figure.
"""
import numpy as np
import pytest

from entrovamp import diagnose_figures as df
from entrovamp.diagnose import run_diagnose


def _matrix(K, rare):
    """A sticky chain; with ``rare`` the last state is entered rarely and left fast."""
    T = np.full((K, K), 0.04 / max(K - 1, 1))
    np.fill_diagonal(T, 0.96)
    if rare:
        T[:-1, -1] = 0.0008
        T[-1, :] = 0.3 / (K - 1)
        T[-1, -1] = 0.7
    return T / T.sum(axis=1, keepdims=True)


def _labels(T, n_frames, n_atoms, seed=0):
    rng = np.random.default_rng(seed)
    K = T.shape[0]
    cum = np.cumsum(T, axis=1)
    lab = np.empty((n_frames, n_atoms), dtype=np.int64)
    lab[0] = rng.integers(0, K - 1 if K > 2 else K, n_atoms)
    for t in range(1, n_frames):
        lab[t] = (rng.random(n_atoms)[:, None] > cum[lab[t - 1]]).sum(axis=1)
    return lab


def _report(tmp_path, K, rare):
    lab = _labels(_matrix(K, rare), 1500, 24)
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(K), size=lab.shape) * 0.3
    np.put_along_axis(probs, lab[..., None],
                      np.take_along_axis(probs, lab[..., None], -1) + 0.7, -1)
    run = tmp_path / f"run{K}"
    run.mkdir()
    np.savez(run / "probs.npz", probs__Ag=probs.astype(np.float32),
             traj_lengths=np.array([1500]), element_symbols=np.array(["Ag"]),
             n_per_e_keys=np.array(["Ag"]), n_per_e_values=np.array([24]))
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "start_frac": 0.3,
                        "sieve_frames": 1000, "dt_ps": 0.01,
                        "lag_scan": {"lag_min": 2, "n": 12},
                        "diagnose_out": str(tmp_path / f"d{K}" / "diagnosis.json")})
    rep["own_motion"] = _own_motion(K)
    return rep, df.per_atom_states(lab, K)


def _own_motion(K):
    """A synthetic own-motion block: pair (0, 1) merged, the rest kept."""
    th = [[None] * K for _ in range(K)]
    nev = [[0] * K for _ in range(K)]
    for i in range(K):
        for j in range(i + 1, K):
            th[i][j] = 0.5 if (i, j) == (0, 1) else 0.8
            nev[i][j] = 1000 if j < K - 1 else 40
    return {"status": "ran", "element": "Ag", "K": K, "theta_cut": 0.55, "n_min": 300,
            "theta": th, "n_events": nev, "wyckoff_ids": [K - 1],
            "merge_pairs": [[0, 1, 0.5]], "guard_pairs": [],
            "components": [[0, 1]] + [[k] for k in range(2, K)], "M": K - 1,
            "window_frames": 20, "window_ps": 0.2}


def _shown(t):
    return t.get_visible() and t.get_text().strip()


def _drawn_tick_labels(axis):
    """The tick labels ``axis`` draws: major and minor, only ticks in view (a label
    of a tick outside the view keeps its text but is not drawn). ``_update_ticks`` is
    what ``Axis.draw`` itself calls to choose them; call it after a draw."""
    return [t for tick in axis._update_ticks() for t in (tick.label1, tick.label2)
            if _shown(t)]


def _texts(fig):
    """(name, artist) for every non-empty title, suptitle, axis label, legend, drawn
    tick label, ``ax.text`` and figure text."""
    out = []
    sup = fig._suptitle
    if sup is not None and sup.get_text():
        out.append(("suptitle", sup))
    out += [(f"figure text {t.get_text()[:20]!r}", t) for t in fig.texts
            if t is not sup and _shown(t)]
    for i, ax in enumerate(fig.axes):
        for name, t in (("title", ax.title), ("left title", ax._left_title),
                        ("right title", ax._right_title),
                        ("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label)):
            if _shown(t):
                out.append((f"axes {i} {name} {t.get_text()[:30]!r}", t))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            out.append((f"axes {i} legend", leg))
        # a value printed over a bar, a cell's text, a box of numbers
        out += [(f"axes {i} text {t.get_text()[:20]!r}", t) for t in ax.texts
                if _shown(t)]
        if ax.axison:
            for name, axis in (("xtick", ax.xaxis), ("ytick", ax.yaxis)):
                out += [(f"axes {i} {name} {t.get_text()[:20]!r}", t)
                        for t in _drawn_tick_labels(axis)]
    out += [(f"figure legend {i}", leg) for i, leg in enumerate(fig.legends)]
    return out


def _overlap(a, b, pad=1.0):
    return (a.x0 + pad < b.x1 and b.x0 + pad < a.x1 and a.y0 + pad < b.y1
            and b.y0 + pad < a.y1)


def _layout_defects(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(name, art.get_window_extent(r)) for name, art in _texts(fig)]
    bad = [f"{n1} overlaps {n2}" for i, (n1, b1) in enumerate(boxes)
           for n2, b2 in boxes[i + 1:] if _overlap(b1, b2)]
    fb = fig.bbox
    bad += [f"{n} leaves the figure" for n, b in boxes
            if "legend" in n and (b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1
                                  or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1)]
    return bad


@pytest.fixture(scope="module", params=[(2, False), (5, True), (8, True)],
                ids=["K2", "K5-rare", "K8-rare"])
def diagnosis(request, tmp_path_factory):
    K, rare = request.param
    return _report(tmp_path_factory.mktemp(f"K{K}"), K, rare)


@pytest.mark.parametrize("kind", df.KINDS)
def test_no_text_overlaps_and_every_legend_is_inside(diagnosis, kind, tmp_path):
    rep, pa = diagnosis
    path = tmp_path / f"{kind}.png"
    fn = getattr(df, f"plot_{kind}")
    fig = fn(rep, pa, path) if kind == "per_atom_states" else fn(rep, path)
    assert path.is_file()
    assert _layout_defects(fig) == []


def _points_under_box(fig):
    """The curve points of the timescale figure that lie under its text box."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    box = [t for t in ax.texts if t.get_text().startswith("at the first lag")]
    assert len(box) == 1
    bb = box[0].get_bbox_patch().get_window_extent(r)
    hits = []
    for ln in ax.get_lines():
        if ln.get_transform() != ax.transData:
            continue              # a vertical marker line (the training lag), not a curve
        xy = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
        xy = xy[np.isfinite(xy).all(axis=1)]
        inside = ((xy[:, 0] >= bb.x0) & (xy[:, 0] <= bb.x1) & (xy[:, 1] >= bb.y0))
        hits += [(ln.get_label(), tuple(p)) for p in xy[inside]]
    return hits


def test_no_timescale_curve_runs_under_the_ratio_box(diagnosis, tmp_path):
    rep, _ = diagnosis
    fig = df.plot_implied_timescales(rep, tmp_path / "ts.png")
    if rep["gate"]["checks"]["spectral_gap"].get("gap_index") is None:
        # K = 2: one timescale, no ratio, no box
        assert not any(t.get_text().startswith("at the first lag")
                       for t in fig.axes[0].texts)
        return
    assert _points_under_box(fig) == []


def test_a_slow_flat_timescale_stays_under_the_box(tmp_path):
    """lambda_2 = exp(-tau / 1e4 ps) at every lag: t_2 is flat at the top of the data,
    where a fixed headroom put it under the box."""
    import copy
    rep, _ = _report(tmp_path, 5, True)
    rep = copy.deepcopy(rep)
    scan = rep["lag_scan"]
    eig = np.asarray(scan["eig"], dtype=float)
    eig[:, 1] = np.exp(-np.asarray(scan["lags_ps"]) / 1e4)
    scan["eig"] = eig.tolist()
    rep["gate"]["checks"]["spectral_gap"].update(
        {"status": "failed", "gap_index": 2, "largest_ratio": 5e3,
         "timescales_ps": [1e4, 2.0], "lag_ps": scan["lags_ps"][0]})
    fig = df.plot_implied_timescales(rep, tmp_path / "ts.png")
    assert _points_under_box(fig) == []
    assert _layout_defects(fig) == []


def test_the_own_motion_legend_sits_under_the_matrix_and_theta_is_typeset(diagnosis,
                                                                          tmp_path):
    """No empty band between the matrix's axis label and its legend (there was one
    of ~150 px at K = 8), and theta is mathtext, not a Unicode character."""
    rep, _ = diagnosis
    fig = df.plot_own_motion(rep, tmp_path / "om.png")
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    leg = ax.get_legend()
    assert leg is not None and not fig.legends
    gap_in = (ax.xaxis.label.get_window_extent(r).y0
              - leg.get_window_extent(r).y1) / fig.dpi
    assert 0.0 < gap_in < 0.3, gap_in
    entries = [t.get_text() for t in leg.get_texts()]
    texts = [t.get_text() for name, t in _texts(fig) if "legend" not in name]
    assert not any("θ" in t for t in texts + entries)
    assert any(r"$\theta$" in t for t in entries)
    assert r"$\theta$" in ax.get_title(loc="left")


def _figure(figsize=(4, 3)):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def test_the_checker_sees_an_overlap():
    fig = _figure()
    ax = fig.add_subplot(111)
    ax.set_title("a title")
    ax.plot([0, 1], label="an entry")
    ax.legend(loc="lower left", bbox_to_anchor=(0.3, 1.0))
    assert any("overlaps" in d for d in _layout_defects(fig))


def test_the_checker_sees_a_bar_value_in_the_panel_title():
    """A bar panel without headroom: the value 0.979 printed above its bar, at the
    top of the axis, runs into the panel title (the hcp-AgI populations bar)."""
    fig = _figure()
    bx = fig.add_subplot(111)
    bx.set_yscale("log")
    bx.set_ylim(1e-3, 1.0)
    bx.bar([0, 1], [0.979, 0.02])
    for k, v in enumerate([0.979, 0.02]):
        bx.text(k, v * 1.15, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
    bx.set_title("report window [60000, 200001)", fontsize=9.5)
    bad = _layout_defects(fig)
    assert any("text '0.979'" in d and "title" in d for d in bad), bad


def test_the_checker_sees_a_tick_label_on_the_title_below():
    """A two-line "k / rare" tick of an upper panel against the lower panel's title."""
    fig = _figure((4, 4))
    up, low = fig.subplots(2, 1, gridspec_kw={"hspace": 0.15})
    up.set_xlim(0.0, 1.0)
    up.set_xticks([0.3, 0.5])           # under the centre of the title below
    up.set_xticklabels(["0", "1\nrare"])
    low.set_title("report window [60000, 200001)")
    bad = _layout_defects(fig)
    assert any("xtick '1\\nrare'" in d and "title" in d for d in bad), bad


def test_a_tick_outside_the_view_is_not_counted():
    fig = _figure()
    ax = fig.add_subplot(111)
    ax.set_xticks([0.0, 0.5, 5.0])
    ax.set_xticklabels(["0", "half", "far"])
    ax.set_xlim(0.0, 1.0)
    fig.canvas.draw()
    names = [n for n, _ in _texts(fig)]
    assert "axes 0 xtick 'half'" in names and "axes 0 xtick 'far'" not in names
