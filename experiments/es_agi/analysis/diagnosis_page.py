"""The diagnosis page of one AgI metadynamics run, drawn from analysis/diagnosis.py's data.

The header states the census's verdict in the record's words; the panels below show the evidence
in the paper's AgI palette and blocks (figures/common/es_blocks.py). A panel without its data says why.
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import numpy as np

W_IN = 16.0
L_IN, R_IN = 0.95, 0.35
FS = 10.0
#: Colours of the per-sample a-CNA classes (census.py classify) and of the Ag order.
SD_COLOUR = "#9DA35A"
MUTED = "#6B6B6B"
AG_DISORDERED = "#BFD7EA"


def _setup():
    """pyplot on the Agg backend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _diagnosis():
    """The sibling analysis/diagnosis.py, which loads the shared blocks."""
    import importlib.util
    import sys
    name = "_es_analysis.diagnosis"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("diagnosis.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def verdict_line(r: dict) -> str:
    """The header's verdict, in the record's own terms."""
    conv, st = r["first_conversion_ps"], r["stacking"]
    if conv is None:
        return f"no conversion: {r['product']}"
    parts = [f"first conversion at {conv:g} ps"]
    if st is not None and r["window_complete"]:
        if st["unit"]:
            part = (f"stacking unit {st['unit']} ({st['ramsdell']}) in {st['frames_agreeing']} "
                    "window frames" + (", mode tied" if r["stacking_mode_tied"] else ""))
            parts.append(part + (f" (call {st['call']})" if st["call"] != "ok" else ""))
        elif st["call"] != "ok":
            parts.append(f"stacking call {st['call']}")
    names = {"sd": "sd (stacking-disordered)", "beta": "beta", "gamma": "gamma"}
    parts.append(f"product: {names.get(r['product'], r['product'])}")
    return "   |   ".join(parts)


_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ"}


def _phase_colours(eb) -> dict:
    """Paper phase -> colour (alpha bcc, beta hcp, gamma fcc)."""
    return {"alpha": eb.C_ALPHA, "beta": eb.C_HCP, "gamma": eb.C_CUBIC}


def _smooth(t, y) -> np.ndarray:
    """es_blocks.running_mean of ``y`` over diagnosis.SMOOTH_PS (an odd number of samples)."""
    if len(t) < 2:
        return np.asarray(y, float)
    n = max(1, int(round(_diagnosis().SMOOTH_PS / float(np.median(np.diff(t))))))
    return _diagnosis().es_blocks().running_mean(y, n + 1 - n % 2)


def _cv_unit(cv) -> str:
    """The unit of a COLVAR CV: nats for the floored-KL CVs, none for a path coordinate."""
    return " [nats]" if cv in ("s_alpha", "s_hcp", "s_cubic") else " (path coordinate, no unit)"


class Page:
    """A figure laid out in inches from the top-left corner."""

    def __init__(self, plt, height: float):
        self.plt = plt
        self.h = height
        self.fig = plt.figure(figsize=(W_IN, height))
        self.fig.patch.set_facecolor("white")

    def ax(self, x, top, w, h, **kw):
        """An axes at ``x`` from the left and ``top`` from the top, ``w`` x ``h`` inches."""
        return self.fig.add_axes([x / W_IN, (self.h - top - h) / self.h, w / W_IN, h / self.h], **kw)

    def text(self, x, top, s, **kw):
        """Text whose top-left corner is ``x``, ``top`` inches from the page's top-left."""
        kw.setdefault("va", "top")
        return self.fig.text(x / W_IN, (self.h - top) / self.h, s, **kw)


def _letter(page, x, top, letter, title):
    """A panel letter and its title."""
    page.text(x - 0.45, top - 0.02, letter, fontsize=FS + 3, fontweight="bold")
    page.text(x, top, title, fontsize=FS + 0.5)


def _wrap_keeping_numbers(text: str, width: int) -> list[str]:
    """``text`` wrapped to ``width`` characters, a number never alone at a line's start or
    end: each number is bound to the words on both sides of it."""
    nb = "\u00a0"                       # textwrap does not break at a no-break space
    glued = re.sub(r"(\S+) (?=\d)", rf"\1{nb}", text)
    glued = re.sub(r"(?<=\d)([\w.%]*) (\S)", rf"\1{nb}\2", glued)
    return [w.replace(nb, " ") for w in textwrap.wrap(glued, width)]


def _not_drawn(ax, why: str):
    """The panel's place, saying what is missing."""
    ax.set_axis_off()
    width_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    lines = textwrap.wrap("not drawn: " + why, max(20, int(11 * width_in)))
    ax.text(0.5, 0.5, "\n".join(lines), ha="center",
            va="center", transform=ax.transAxes, fontsize=FS, color=MUTED, gid="not_drawn")


def _events(ax, d, t_max, label: bool = False, shade: bool = True):
    """The first conversion, the product window and the stacking frames, on a time axis."""
    r = d["record"]
    conv = r["first_conversion_ps"]
    st = d["es"]["stacking"]
    if conv is not None:
        if shade:
            ax.axvspan(conv + float(st["window_start_ps"]),
                       min(conv + float(st["window_end_ps"]), t_max), color="#E9E4F2", lw=0,
                       zorder=0)
        ax.axvline(conv, color="#1A1A1A", lw=1.0, ls="--", zorder=4)
        if label:
            right = conv > 0.7 * t_max
            ax.text(conv, 1.07, (f"first conversion {conv:g} ps " if right else
                                 f" first conversion {conv:g} ps"),
                    transform=ax.get_xaxis_transform(), fontsize=FS - 1, va="bottom",
                    ha="right" if right else "left")
    for t in (r["stacking_window"] or {}).get("frames_read_ps", []):
        ax.plot([t], [1.0], marker="v", ms=5, color="#1A1A1A", transform=ax.get_xaxis_transform(),
                clip_on=False, zorder=5)


def _time_axis(ax, t_max, last: bool):
    """The shared time axis; tick labels on the last panel only."""
    ax.set_xlim(0, t_max)
    ax.grid(axis="x", color="#EEEEEE", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if last:
        ax.set_xlabel("time [ps] (from the first biased step)")
    else:
        ax.tick_params(labelbottom=False)


def _plane(ax, d, eb):
    """Panel a: the run in the (s_alpha, s_hcp) plane, Fig. 4's axes and basin markers."""
    from matplotlib.collections import LineCollection
    col = d["colvar"]
    t, x, y = col["time"], col["s_alpha"], col["s_hcp"]
    dt_cv = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    every = max(1, int(round(1.0 / dt_cv)))
    ax.scatter(x[::every], y[::every], s=2, color="#C8C8C8", lw=0, zorder=1, rasterized=True)
    xs, ys = _smooth(t, x), _smooth(t, y)
    seg = np.stack([np.c_[xs[:-1], ys[:-1]], np.c_[xs[1:], ys[1:]]], axis=1)
    lc = LineCollection(seg, cmap="viridis", lw=1.6, zorder=3)
    lc.set_array(t[:-1])
    ax.add_collection(lc)
    ax.plot(xs[0], ys[0], "o", ms=6, mfc="#1A1A1A", mec="white", zorder=7)
    ax.plot(xs[-1], ys[-1], "o", ms=6, mfc="white", mec="#1A1A1A", mew=1.0, zorder=7)
    deck = d["deck"]
    _tube(ax, deck)
    a = d["anchors"]
    eb.basin_markers(ax, {"anchors": [[a[p]["mean"]["s_alpha"], a[p]["mean"]["s_hcp"]]
                                      for p in ("alpha", "beta", "gamma")]}, s=70)
    for p, dx, dy in (("alpha", 0.12, 0.25), ("beta", 0.15, -0.55), ("gamma", -0.25, 0.45)):
        m = a[p]["mean"]
        ax.text(m["s_alpha"] + dx, m["s_hcp"] + dy, {"alpha": r"$\alpha$", "beta": r"$\beta$",
                                                     "gamma": r"$\gamma$"}[p],
                fontsize=FS + 2, color=_phase_colours(eb)[p], fontweight="bold", zorder=8)
    ax.set_xlim(-0.15, 4.85)
    ax.set_ylim(0.0, 9.55)
    ax.set_xlabel(r"$h_\alpha$ = COLVAR s_alpha [nats]")
    ax.set_ylabel(r"$h_\beta$ = COLVAR s_hcp [nats]")
    cb = ax.figure.colorbar(lc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("time [ps]")
    ax.text(0.02, 0.02, f"grey: every {every * dt_cv:g} ps; line: "
            f"{_diagnosis().SMOOTH_PS:g} ps mean; filled dot start, open dot end",
            transform=ax.transAxes, fontsize=FS - 2, color=MUTED)


def _tube(ax, deck):
    """The path and its walls in the plane, when the deck biases a linear COMBINE of s_alpha, s_hcp."""
    cb = deck["combine"].get(deck.get("biased") or "")
    walls = deck["walls"]
    if cb is None or not walls or cb["arg"] != ["s_alpha", "s_hcp"] or any(w != 1 for w in cb["pow"]):
        return
    perp = deck["combine"].get(walls[0]["arg"])
    if perp is None or perp["arg"] != ["s_alpha", "s_hcp"] or perp["par"] != cb["par"]:
        return
    m_inv = np.linalg.inv(np.array([cb["coef"], perp["coef"]]))
    p0 = np.array(cb["par"])
    s = np.linspace(-0.1, 1.15, 2)
    for off, style in [(0.0, "-")] + [(w["at"], "--") for w in walls]:
        xy = np.array([m_inv @ [si, off] for si in s]) + p0
        ax.plot(xy[:, 0], xy[:, 1], style, color="#1A1A1A", lw=1.0 if off == 0 else 0.7,
                zorder=2)
    ax.text(0.98, 0.98, f"line: the biased path ({deck['biased']} along it); dashed: the walls on "
            f"{walls[0]['arg']}", transform=ax.transAxes, fontsize=FS - 2, ha="right", va="top",
            color=MUTED)


def _energy(ax, d, eb):
    """Panel b: the biased CV against the potential energy per atom, coloured by time."""
    e = d["energy"]
    from matplotlib.collections import LineCollection
    sc = ax.scatter(e["s"], e["e_atom"], s=2, color="#C8C8C8", lw=0, rasterized=True, zorder=2)
    xs, ys = _smooth(e["t_ps"], e["s"]), _smooth(e["t_ps"], e["e_atom"])
    lc = LineCollection(np.stack([np.c_[xs[:-1], ys[:-1]], np.c_[xs[1:], ys[1:]]], axis=1),
                        cmap="viridis", lw=1.4, zorder=3)
    lc.set_array(e["t_ps"][:-1])
    ax.add_collection(lc)
    _cv_levels(ax, d, eb, axis="x")
    ax.set_xlabel(f"biased CV {d['biased']}{_cv_unit(d['biased'])}")
    ax.set_ylabel("potential energy per atom [eV]")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.text(0.02, 0.02, f"grey: the {e['n']} thermo rows of {e['source']} with a COLVAR row at "
            f"their time,\n{e['t_ps'][0]:g}-{e['t_ps'][-1]:g} ps; line: "
            f"{_diagnosis().SMOOTH_PS:g} ps mean, coloured by time; potential energy only",
            transform=ax.transAxes, fontsize=FS - 2, color=MUTED)
    return sc


def _cv_levels(ax, d, eb, axis: str):
    """The phases' basins of the biased CV: mean +- sd bands, or a line for a COMBINE."""
    pc = _phase_colours(eb)
    cv = d["biased"]
    for p, a in d["anchors"].items():
        v = d["anchor_cv"].get(p)
        if v is None:
            continue
        sd = a["sd"].get(cv)
        span, line = (ax.axvspan, ax.axvline) if axis == "x" else (ax.axhspan, ax.axhline)
        if sd is not None:
            span(v - sd, v + sd, color=eb.lighten(pc[p], 0.6), lw=0, zorder=1)
        line(v, color=pc[p], lw=1.0, ls="--", zorder=1)
        if axis == "x":
            ax.text(v, 1.0, {"alpha": r" $\alpha$", "beta": r" $\beta$", "gamma": r" $\gamma$"}[p],
                    transform=ax.get_xaxis_transform(), color=pc[p], fontsize=FS + 1,
                    va="bottom", ha="center")
        else:
            ax.text(1.002, v, {"alpha": r"$\alpha$", "beta": r"$\beta$", "gamma": r"$\gamma$"}[p],
                    transform=ax.get_yaxis_transform(), color=pc[p], fontsize=FS + 1,
                    va="center", ha="left")


def _cv_time(ax, d, eb, t_max):
    """Panel c: the biased CV against time with the phases' basins."""
    col = d["colvar"]
    cv = d["biased"]
    t = col["time"]
    ax.plot(t, col[cv], color="#9EC3DE", lw=0.4, zorder=2)
    ax.plot(t, _smooth(t, col[cv]), color="#1F5F8B", lw=1.4, zorder=3)
    _cv_levels(ax, d, eb, axis="y")
    _events(ax, d, t_max, label=True)
    ax.set_ylabel(cv + (" [nats]" if _cv_unit(cv).startswith(" [") else ""))


def _bias(ax, d, t_max):
    """The metadynamics bias in kT against time, and the bias at conversion."""
    col = d["colvar"]
    kT = float(d["es"]["kT_eV"])
    ax.plot(col["time"], col["metad.bias"] / kT, color="#8C5A3C", lw=0.8)
    r = d["record"]
    if r["bias_kT_at_conversion"] is not None:
        ax.plot([0, r["first_conversion_ps"]], [r["bias_kT_at_conversion"]] * 2, ls=":",
                color="#1A1A1A", lw=1.2, zorder=6, gid="bias_at_conversion")
        ax.text(1.005, 0.5, f"dotted: {r['bias_kT_at_conversion']:g} kT,\nthe largest bias up\n"
                "to the first conversion", transform=ax.transAxes, fontsize=FS - 1.5, va="center")
    _events(ax, d, t_max)
    ax.set_ylabel("bias [kT]")


def _classifier(ax, cax, d, eb, t_max):
    """Panel d: mean probability of each microstate over the Ag atoms, rows grouped by phase."""
    c = d["classifier"]
    part = c["partition"]
    order = [("gamma", "cubic"), ("beta", "hcp"), ("alpha", "alpha")]
    rows, ticks, labels, seps = [], [], [], []
    for paper, res in order:
        st = part[res]
        ticks.append(len(rows) + (len(st) - 1) / 2)
        labels.append({"alpha": r"$\alpha$", "beta": r"$\beta$ (hcp)",
                       "gamma": r"$\gamma$ (cubic)"}[paper] + f"\n{len(st)} states")
        rows += list(st)
        seps.append(len(rows) - 0.5)
    img = c["p_mean"][:, rows].T
    t = c["t_ps"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    im = ax.imshow(img, aspect="auto", origin="upper", cmap=eb.HEX_CMAP, interpolation="nearest",
                   extent=(t[0] - dt / 2, t[-1] + dt / 2, len(rows) - 0.5, -0.5),
                   vmin=0.0, vmax=max(0.05, float(np.quantile(img, 0.995))))
    for s in seps[:-1]:
        ax.axhline(s, color="white", lw=1.5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=FS - 1)
    for tl, (paper, _r) in zip(ax.get_yticklabels(), order):
        tl.set_color(_phase_colours(eb)[paper])
    _events(ax, d, t_max, shade=False)            # a shade would hide the image
    ax.set_xlim(0, t_max)
    cb = ax.figure.colorbar(im, cax=cax)
    cb.set_label("mean $p$", fontsize=FS - 1)
    cb.ax.tick_params(labelsize=FS - 2)


def _acna(ax, d, eb, t_max):
    """Panel e: the I-sublattice a-CNA fractions of the census samples, Fig. 4's strip style."""
    # es_blocks.draw_strip draws a 3-point running mean; this row draws the census samples as read
    rows = d["rows"]
    t = rows[:, 0]
    pct = 100 * rows[:, [1, 3, 2]]                 # bcc, hcp, fcc: the strip's order
    cols = (eb.C_ALPHA, eb.C_HCP, eb.C_CUBIC)
    ax.stackplot(t, pct.T, colors=[eb.lighten(c) for c in cols], lw=0)
    cum = np.zeros(len(t))
    for j, (name, c) in enumerate(zip(("bcc", "hcp", "fcc"), cols)):
        cum = cum + pct[:, j]
        e = cum.copy()
        e[pct[:, j] < 3.0] = np.nan
        ax.plot(t, e, color=c, lw=1.4, label=f"{name} I", gid=f"acna_{name}")
    lost = 100 * float(d["es"]["bcc_lost"])
    ax.axhline(lost, color=eb.C_ALPHA, lw=0.8, ls=":")
    ax.text(t_max, lost, f" bcc {lost:g} %:\n conversion bar", color=eb.C_ALPHA, fontsize=FS - 1.5,
            va="center")
    _events(ax, d, t_max)
    ax.set_ylim(0, 100)
    ax.set_ylabel("I atoms [%]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=FS - 1.5, frameon=False,
              title="stacked; white: other", title_fontsize=FS - 1.5, alignment="left")


def _ag_peak(ax, d, t_max):
    """Panel f: the census's Ag read, the Ag-Ag g(r) first peak, with its ordered cut."""
    rows = d["rows"]
    cut = float(d["es"]["agag_ordered_cut"])
    ax.plot(rows[:, 0], rows[:, 4], "o-", ms=2.2, lw=0.7, color="#555555")
    ax.axhline(cut, color="#1A1A1A", lw=0.8, ls=":")
    ax.text(t_max, cut, f" ordered above\n {cut:g} Å", fontsize=FS - 1.5, va="center")
    _events(ax, d, t_max)
    ax.set_ylabel("Ag–Ag\npeak [Å]")


def _ag_sites(ax, d, eb, t_max):
    """Panel f': the share of anti-site Ag, with the unbiased reference runs' levels."""
    a = d["ag"]
    ax.plot(a["t_ps"], 100 * a["antisite"], color="#B5523B", lw=1.1)
    ref = d.get("ag_reference")
    if ref:
        pc = _phase_colours(eb)
        for p, v in ref.items():
            ax.axhline(100 * v["antisite_mean"], color=pc[p], lw=0.9, ls="--", zorder=1,
                       gid=f"ag_ref_{p}")
        txt = "  ".join(f"{_GREEK[p]} {100 * v['antisite_mean']:.0f}" for p, v in ref.items())
        ax.text(1.005, 0.6, "anti-site: another Ag\nwithin 3.4 Å. dashed:\nthe unbiased runs,\n"
                f"{txt} %\n(expected/ag_site_\nreference.json)", transform=ax.transAxes,
                fontsize=FS - 2, va="center")
    _events(ax, d, t_max)
    ax.set_ylim(0, 100)
    ax.set_ylabel("anti-site\nAg [%]")


def _labels(ax, d, eb, t_max):
    """Panel g: each sample's a-CNA class (census.py classify) and Ag order (the peak cut)."""
    from matplotlib.patches import Patch
    rows = d["rows"]
    t = rows[:, 0]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 5.0
    colour = {"alpha": eb.C_ALPHA, "beta": eb.C_HCP, "gamma": eb.C_CUBIC, "sd": SD_COLOUR,
              "mixed": eb.C_OTHER}
    for ti, c in zip(t, d["acna_class"]):
        ax.add_patch(_rect(ti - dt / 2, 1.05, dt, 0.9, colour[c]))
    for ti, o in zip(t, d["ag_ordered"]):
        ax.add_patch(_rect(ti - dt / 2, 0.05, dt, 0.9, "#3A3A3A" if o else AG_DISORDERED))
    ax.set_ylim(0, 2.0)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Ag order", "a-CNA class\n(older rule)"], fontsize=FS - 1.5)
    _events(ax, d, t_max)
    handles = [Patch(color=colour[k], label=k) for k in ("alpha", "beta", "gamma", "sd", "mixed")]
    handles += [Patch(color="#3A3A3A", label="Ag ordered"),
                Patch(color=AG_DISORDERED, label="Ag disordered")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.1), ncol=2,
              fontsize=FS - 2, frameon=False, handlelength=1.2, columnspacing=0.8)


def _rect(x, y, w, h, colour):
    """A filled rectangle in data coordinates."""
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, color=colour, lw=0)


def _comparison(ax, d, eb):
    """Panel h: this run's first conversion among the paper's runs of its CV."""
    c = d["comparison"]
    camp = d["campaign"]
    colour = {"sd": SD_COLOUR, "beta": eb.C_HCP, "gamma": eb.C_CUBIC, "none": eb.C_OTHER}
    rng = np.random.default_rng(0)
    name = d["record"]["run"]
    for arm, (conv, prod) in camp.items():
        y = rng.uniform(-0.25, 0.25)
        if conv is None:
            continue
        if arm == name:                     # the paper's run of this name: an open ring
            ax.plot([conv], [y], "o", ms=9, mfc="none", mec=colour[prod], mew=1.6,
                    gid="same_name")
        else:
            ax.plot([conv], [y], "o", ms=6, mfc=colour[prod], mec="#1A1A1A", mew=0.5)
    me = d["record"]["first_conversion_ps"]
    if me is not None:
        ax.axvline(me, color="#1A1A1A", lw=1.2)
        right = me > 0.6 * ax.get_xlim()[1]
        ax.text(me, 0.6, f"this run, {me:g} ps " if right else f" this run, {me:g} ps",
                fontsize=FS - 1, va="top", ha="right" if right else "left")
    ax.set_ylim(-0.5, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("first conversion of each paper run [ps]")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    n_none = sum(1 for v in camp.values() if v[0] is None)
    prods = ", ".join(f"{k} {v}" for k, v in c["products"].items())
    lines = [f"{c['runs']} paper runs biasing {c['chord']} ({c['campaign_record']}):",
             f"products {prods}" + (f"; {n_none} never convert" if n_none else "")]
    if "archived_runs_converting_earlier" in c:
        lines.append(f"{c['archived_runs_converting_earlier']} convert earlier, "
                     f"{c['archived_runs_converting_at_the_same_sample']} at the same sample, "
                     f"{c['archived_runs_converting_later']} later")
    if name in camp:
        t = camp[name][0]
        state = "never converts, not plotted" if t is None else f"first conversion {t:g} ps; open ring"
        lines.append(f"the paper's run named {name} ({state}) is one of the {c['runs']}")
    # as wide as the panel, as the "not drawn" messages are (one size smaller, so more fit)
    width_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    wrapped = [w for line in lines
               for w in _wrap_keeping_numbers(line, max(30, int(16 * width_in)))]
    ax.text(0.0, -0.75, "\n".join(wrapped), transform=ax.transAxes, fontsize=FS - 1, va="top")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=colour[k], mec="#1A1A1A", label=k)
                       for k in ("sd", "beta", "gamma")], loc="lower left", fontsize=FS - 1.5,
              ncol=3, frameon=False, bbox_to_anchor=(0, 1.0))


def _snap_geometry(n: int, R4) -> tuple:
    """``(width, height, gap, left, window_A)`` of a row of ``n`` snapshots, inches."""
    win = np.array(R4.SIZE_PX, float) * R4.A_PER_PX
    gap = 0.22
    w = min(1.75, (W_IN - L_IN - R_IN - gap * (n - 1)) / n)
    x0 = L_IN + (W_IN - L_IN - R_IN - n * w - (n - 1) * gap) / 2
    return w, w * win[1] / win[0], gap, x0, win


def _snapshots(page, top, d, eb, R4):
    """The iodine at the run's events, Fig. 4's view and disc colours."""
    snaps = d["snapshots"]
    w, h, gap, x0, win = _snap_geometry(max(len(snaps), 1), R4)
    for k, s in enumerate(snaps):
        x = x0 + k * (w + gap)
        ax = page.ax(x, top, w, h)
        if "missing" in s:
            _not_drawn(ax, s["missing"])
        else:
            data = {"snap_xy_s_0": s["xy"], "snap_class_s_0": s["cls"], "snap_window_A": win,
                    "snap_disc_radius_A": R4.RADIUS, "snap_disc_edge_A": R4.EDGE_W,
                    "snap_layers_s_0": s["letters"], "snap_layer_y_s_0": s["layer_y"]}
            eb.draw_snapshot(ax, data, "s", 0)
            if s["letters"]:
                eb.draw_letters(page.fig, ax, data, "s", 0, fontsize=FS - 3)
        sub = [f"{s['t_ps']:g} ps", s["label"]]
        if s["kind"] == "window":
            if d["record"]["first_conversion_ps"] is None and s.get("alpha_frame"):
                sub.append("alpha frame")
            else:
                sub.append(f"unit {s['unit']}" if s["unit"] else "no unit read")
        cnt = s["counts"]
        if cnt:
            tot = max(1, sum(cnt.values()))
            sub.append(f"bcc {100 * cnt['bcc'] / tot:.0f} · hcp {100 * cnt['hcp'] / tot:.0f} · "
                       f"fcc {100 * cnt['fcc'] / tot:.0f} %")
        page.text(x + w / 2, top + h + 0.06, "\n".join(sub), ha="center", fontsize=FS - 1)


def _key(page, x, top, eb):
    """The disc colours of the snapshots."""
    from matplotlib.patches import Circle
    ax = page.ax(x, top, 7.5, 0.25)
    ax.set_axis_off()
    ax.set_xlim(0, 30)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    for i, (name, c) in enumerate((("bcc I (α)", eb.C_ALPHA), ("hcp I (β)", eb.C_HCP),
                                   ("fcc I (γ)", eb.C_CUBIC), ("other", eb.C_OTHER))):
        ax.add_patch(Circle((1 + 7 * i, 0), 0.6, fc=c, ec="#2B2B2B", lw=0.6))
        ax.text(2 + 7 * i, 0, name, va="center", fontsize=FS - 1)


def draw(d: dict, out: Path) -> Path:
    """Draw the page of ``d`` (analysis/diagnosis.py's data) into ``out`` (.png or .pdf)."""
    plt = _setup()
    fig = figure(d)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, metadata={"CreationDate": None} if out.suffix == ".pdf" else None)
    plt.close(fig)
    return out


def figure(d: dict):
    """The page of ``d`` as a matplotlib figure."""
    plt = _setup()
    dg = _diagnosis()
    eb, R4 = dg.es_blocks(), dg.cameras()
    r = d["record"]
    t_max = max(float(r["dump"]["last_whole_t_ps"]), float(d["colvar"]["time"][-1]))
    time_h = {"cv": 1.9, "bias": 0.95, "cls": 1.55, "acna": 1.45, "peak": 0.95, "sites": 1.15,
              "labels": 0.55}
    gap = 0.12
    notes = list(r["statements"]) + d.get("page_notes", [])
    head_h = 1.45 + 0.19 * sum(len(textwrap.wrap(s, 175)) for s in notes)
    top_h = 4.2
    snap_h = _snap_geometry(max(len(d["snapshots"]), 1), R4)[1]
    foot = _footer_lines(d)
    H = (head_h + 0.45 + top_h + 1.1 + sum(time_h.values()) + gap * len(time_h) + 1.35
         + snap_h + 0.85 + 0.19 * len(foot) + 0.15)
    with plt.rc_context({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                         "xtick.labelsize": FS - 1, "ytick.labelsize": FS - 1,
                         "axes.linewidth": 0.7, "font.family": "DejaVu Sans"}):
        page = Page(plt, H)
        _header(page, d, notes)
        y = head_h + 0.45
        _letter(page, L_IN, y - 0.3, "a", "Where the run went: the per-Ag CV means, the plane of Fig. 4")
        ax = page.ax(L_IN, y, 5.0, top_h)
        if "plane" in d["missing"]:
            _not_drawn(ax, d["missing"]["plane"])
        else:
            _plane(ax, d, eb)
        _letter(page, 7.55, y - 0.3, "b", "What the move cost: the biased CV against the energy")
        ax = page.ax(7.55, y, 4.2, top_h)
        if "energy" in d["missing"]:
            _not_drawn(ax, d["missing"]["energy"])
        else:
            _energy(ax, d, eb)
        _letter(page, 12.45, y - 0.3, "c", "Among the paper's runs of its CV")
        ax = page.ax(12.45, y + 1.1, W_IN - 12.45 - R_IN, 0.9)
        if "comparison" in d["missing"]:
            _not_drawn(ax, d["missing"]["comparison"])
        else:
            _comparison(ax, d, eb)
        y += top_h + 0.95
        _letter(page, L_IN, y - 0.5, "d", "Against time: the biased CV, the bias, the classifier, "
                "the a-CNA of the iodine (the census's samples), the silver, the class of each sample")
        page.text(L_IN, y - 0.27, "The classifier's row: on a biased run the class masses follow "
                  "the bias (the CV is built from them); they are not an independent phase "
                  "identification.", fontsize=FS - 1.5, color=MUTED)
        y += 0.15
        w = W_IN - L_IN - 1.95
        for key, h in time_h.items():
            ax = page.ax(L_IN, y, w, h)
            last = key == "labels"
            if key == "cv":
                if "cv" in d["missing"]:
                    _not_drawn(ax, d["missing"]["cv"])
                else:
                    _cv_time(ax, d, eb, t_max)
            elif key == "bias":
                _bias(ax, d, t_max)
            elif key == "cls":
                if "classifier" in d["missing"]:
                    _not_drawn(ax, "the classifier's microstates: " + d["missing"]["classifier"])
                else:
                    _classifier(ax, page.ax(L_IN + w + 0.1, y, 0.12, h), d, eb, t_max)
            elif key == "acna":
                _acna(ax, d, eb, t_max)
            elif key == "peak":
                _ag_peak(ax, d, t_max)
            elif key == "sites":
                _ag_sites(ax, d, eb, t_max)
            else:
                _labels(ax, d, eb, t_max)
            if ax.axison:
                _time_axis(ax, t_max, last)
            y += h + gap
        y += 0.9
        _letter(page, L_IN, y - 0.3, "e", "The iodine at the run's events, as Fig. 4 shows it: "
                "along a close-packed row, the stacking axis up; letters: the layers' positions")
        _key(page, L_IN, y + 0.05, eb)
        y += 0.45
        _snapshots(page, y, d, eb, R4)
        y += snap_h + 0.85
        for k, line in enumerate(foot):
            page.text(L_IN - 0.45, y + 0.19 * k, line, fontsize=FS - 1.5, color=MUTED)
    return page.fig


def _header(page, d, notes):
    """Title, the verdict line and the record's notes."""
    r = d["record"]
    dmp = r["dump"]
    page.text(L_IN - 0.45, 0.25, f"AgI metadynamics run {r['run']}: did it leave alpha, and into what?",
              fontsize=FS + 6, fontweight="bold")
    cv = (f"biased CV {d['biased']} (deck {d['deck']['file']})" if d["biased"] else
          "biased CV unknown" + (" (no deck)" if d["deck"]["file"] is None else ""))
    page.text(L_IN - 0.45, 0.68, f"folder {r['folder']}/ · {cv} · {dmp['whole_frames']} dump frames to "
              f"{dmp['last_whole_t_ps']:g} ps · a-CNA every {d['es']['stride_ps']:g} ps, "
              f"{r['row']['n_samples']} samples to {r['length_analysed_ps']:g} ps",
              fontsize=FS, color=MUTED)
    page.text(L_IN - 0.45, 0.98, verdict_line(r), fontsize=FS + 4, fontweight="bold",
              color="#1A1A1A", gid="verdict",
              bbox=dict(boxstyle="round,pad=0.35", fc="#F3F0F8", ec="#BDB3D6", lw=0.8))
    y = 1.5
    for s in notes:
        for k, line in enumerate(textwrap.wrap(s, 175)):
            page.text(L_IN - 0.45, y, ("note: " if k == 0 else "      ") + line, fontsize=FS - 1,
                      color=MUTED)
            y += 0.19


def _footer_lines(d) -> list[str]:
    """The definitions the page uses, wrapped."""
    es = d["es"]
    st = es["stacking"]
    lines = [
        f"First conversion (census.py): the first {es['stride_ps']:g} ps sample from which the iodine "
        f"bcc fraction stays below {100 * float(es['bcc_lost']):g} % for {es['sustain_ps']:g} ps (dashed "
        "line); not the CV-based onset of the research page.",
        f"Product (products.py): the most frequent h/c repeat unit of {st['window_frames']} frames "
        f"{st['window_start_ps']:g}-{st['window_end_ps']:g} ps after it (shaded; triangles: the frames "
        "read): all h beta, all c gamma, else stacking-disordered. The a-CNA class of each sample "
        "(panel d, census.py classify) is the older definition, not the product.",
        "Basins: configs/path_recalibration_380.json, the anchors Fig. 4 marks (square alpha, "
        "triangle beta, star gamma), mean ± sd of each CV over each unbiased reference run."]
    for p in d.get("off_path", []):
        lines.append(f"{p.capitalize()} lies off this path (its anchor is outside the walls on "
                     f"{d['deck']['walls'][0]['arg']}): its level on {d['biased']} is not drawn.")
    return [w for line in lines for w in textwrap.wrap(line, 200)]
