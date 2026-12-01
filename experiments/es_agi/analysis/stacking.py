r"""Close-packed stacking axis, layer sequence and per-layer purity of the AgI products.

The axis is the commensurate q that maximises the product of the layering amplitude
|<exp(i q.r)>| and the triangular in-plane order |<exp(i g.r)>|_layer (a {100} plane of fcc is
square, so it fails the second); layer positions A/B/C come from the phase of the in-plane
order, h/c from neighbouring steps, and a-CNA per-layer purity is the independent check.
Every threshold is read from system.yaml's ``es.stacking`` block (``cfg``).

Reading a verdict: ``repeat_unit`` is None unless the call is ``ok``, so a product is read
from ``repeat_unit_seen``; a unit and its mirror are different strings, so compare units
through :func:`unit_class`; a tie between units is flagged (:func:`mode_tied`), not decided.
``h_matrix`` holds the lattice vectors in its columns (r = H f).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import numpy as np

from entrovamp.es import lammps_frames


def _sibling(name: str):
    """A sibling analysis module, loaded by path under this module's own prefix
    (see analysis/census.py::_sibling)."""
    import importlib.util
    import sys
    prefix = __name__.rpartition(".")[0] or "_es_analysis"
    full = f"{prefix}.{name}"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            full, Path(__file__).with_name(f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[full]


_acna = _sibling("acna")
acna, h_matrix = _acna.acna, _acna.h_matrix
to_freud_box, wrap_into_box = _acna.to_freud_box, _acna.wrap_into_box


def _cell6(cell) -> tuple:
    """``(lx, ly, lz, xy, xz, yz)`` from the dump tuple or the (3, 3) row matrix."""
    if np.ndim(cell) == 2:
        return tuple(_acna.cell_tuple(cell)[:6])
    return tuple(cell)[:6]


# ----------------------------------------------------------------- geometry --
def recip(cell) -> np.ndarray:
    """Rows = b1, b2, b3 with a_i . b_j = 2 pi delta_ij (H holds a_i in its COLUMNS)."""
    return 2.0 * math.pi * np.linalg.inv(h_matrix(_cell6(cell)))


def _triples(nmax: int) -> np.ndarray:
    r = np.arange(-nmax, nmax + 1)
    t = np.stack(np.meshgrid(r, r, r, indexing="ij"), axis=-1).reshape(-1, 3)
    return t[np.any(t != 0, axis=1)]


def _amp(q: np.ndarray, pts: np.ndarray) -> complex:
    return np.exp(1j * (pts @ q)).mean()


def _layer_index(pts: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Layer number of every point along ``n`` (planes are d apart, so rounding is exact)."""
    t = pts @ n
    return np.round((t - t.min()) / d).astype(int)


def _per_layer_amp(pts: np.ndarray, k: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Mean over layers of |<exp(i g.r)>|_layer, for every g in ``G`` at once.

    IN-PLANE order has to be measured INSIDE a layer: averaged over the whole cell it
    is a 3-D Bragg peak, which a square {100} stack has as strongly as a {111} one.
    """
    E = np.exp(1j * (pts @ G.T))
    cnt = np.bincount(k - k.min())
    use = np.flatnonzero(cnt > 0.5 * cnt.max()) + k.min()
    if use.size == 0:
        return np.zeros(G.shape[0])
    acc = np.zeros(G.shape[0])
    for kk in use:
        acc += np.abs(E[k == kk].mean(axis=0))
    return acc / use.size


def find_axis(cell, iod: np.ndarray, cfg: dict) -> dict:
    """Best close-packed stacking axis: layering AND triangular order inside the layers.

    Four gates (``cfg`` = system.yaml ``es.stacking``):

      * layer spacing inside ``[d_min, d_max]`` and layering above ``layer_min``;
      * per-layer in-plane order at a first-shell reciprocal vector g (|g_perp| in
        ``[g_min, g_max]``, |g.n| below ``g_par_max`` so the phase ramp divides out);
      * SIX-FOLD symmetry: two further in-plane vectors of the same length at ~60 and
        ~120 degrees must order as strongly (only the 60-degree partner tells a square
        {100} plane from a triangular one);
      * SELF-CONSISTENCY: d = a sqrt(2/3) for a = 4 pi / (sqrt(3) |g_perp|), within
        ``consist``.

    The score is layering x six-fold in-plane order; every candidate keeps both
    numbers and ``layering_only_pick`` records what the layering-only rule would pick.
    """
    d_min, d_max = float(cfg["d_min"]), float(cfg["d_max"])
    g_min, g_max = float(cfg["g_min"]), float(cfg["g_max"])
    g_par_max, consist_max = float(cfg["g_par_max"]), float(cfg["consist"])
    layer_min, inplane_ok = float(cfg["layer_min"]), float(cfg["inplane_ok"])
    B = recip(cell)
    hkl = _triples(int(cfg["hkl_max"]))
    Q = hkl @ B
    qn = np.linalg.norm(Q, axis=1)
    amp = np.abs(np.exp(1j * (iod @ Q.T)).mean(axis=0))
    d = 2.0 * math.pi / np.maximum(qn, 1e-12)
    keep = np.flatnonzero((d > d_min) & (d < d_max) & (amp > layer_min))
    cands = []
    for i in keep:
        n = Q[i] / qn[i]
        gpar = Q @ n
        gperp = Q - np.outer(gpar, n)
        gpn = np.linalg.norm(gperp, axis=1)
        sel = np.flatnonzero((np.abs(gpar) < g_par_max) & (gpn > g_min) & (gpn < g_max))
        if sel.size == 0:
            continue
        k = _layer_index(iod, n, d[i])
        pa = _per_layer_amp(iod, k, Q[sel])
        j = sel[int(np.argmax(pa))]
        a0 = float(pa.max())
        # six-fold partners: same |g_perp| (+-6 %), rotated 60 and 120 degrees about n
        e1 = gperp[j] / gpn[j]
        e2 = np.cross(n, e1)
        ang = np.degrees(np.arctan2(gperp[sel] @ e2, gperp[sel] @ e1)) % 180.0
        same = np.abs(gpn[sel] / gpn[j] - 1.0) < 0.06
        six = []
        for lo, hi in ((50.0, 70.0), (110.0, 130.0)):
            m = same & (ang > lo) & (ang < hi)
            six.append(float(pa[m].max()) if m.any() else 0.0)
        inplane = float((a0 * six[0] * six[1]) ** (1.0 / 3.0))
        a_inplane = 4.0 * math.pi / (math.sqrt(3.0) * gpn[j])
        consist = d[i] / (a_inplane * math.sqrt(2.0 / 3.0)) - 1.0
        cands.append(dict(hkl=hkl[i].tolist(), d=float(d[i]), layering=float(amp[i]),
                          inplane=inplane, inplane_1=a0, sixfold=six,
                          g_hkl=hkl[j].tolist(), a_inplane=float(a_inplane),
                          consistency=float(consist),
                          score=float(amp[i]) * inplane if abs(consist) < consist_max
                          else 0.0))
    if not cands:
        return dict(found=False, candidates=[])
    cands.sort(key=lambda c: -c["score"])
    top = dict(cands[0])
    top["found"] = top["score"] > 0.0
    top["q"] = (np.asarray(top["hkl"]) @ B).tolist()
    top["g"] = (np.asarray(top["g_hkl"]) @ B).tolist()
    top["layers_per_repeat"] = int(math.gcd(math.gcd(abs(top["hkl"][0]),
                                                     abs(top["hkl"][1])),
                                            abs(top["hkl"][2])))
    top["candidates"] = cands[:6]
    # what the gates threw away, best-layered first: where a {100}-type family shows
    # up, kept so the rejection can be audited
    top["rejected"] = sorted([c for c in cands
                              if c["inplane"] < inplane_ok
                              or abs(c["consistency"]) >= consist_max],
                             key=lambda c: -c["layering"])[:4]
    old = max(cands, key=lambda c: c["layering"])
    top["layering_only_pick"] = dict(hkl=old["hkl"], d=old["d"],
                                     layering=old["layering"], inplane=old["inplane"])
    return top


# -------------------------------------------------------------- layer stack --
def layer_stack(cell, iod_wrapped: np.ndarray, axis: dict, cfg: Optional[dict] = None,
                n_layers: Optional[int] = None) -> dict:
    """A/B/C positions of consecutive layers from the in-plane phase of each layer.

    ``cfg`` is accepted for a uniform call and read for nothing: the source's layer
    reading has no threshold (``dev_ok`` is applied by :func:`verdict`).

    Images of the cell (+-2 in each direction) give a contiguous run of layers;
    exp(i g.r) is invariant under lattice translations, so an image adds coverage
    along n, never new information. The reading is done on the DIFFERENCE between
    neighbouring layers with the phase ramp g.n * t taken off layer by layer (absolute
    referencing drifted 0.2-0.45 of a sublattice step over 7 layers; the strained
    products step 2.19 rad, not 2 pi / 3). A step of 0 is impossible in close packing
    and is reported as ``adjacent_clash``. The h/c string is read as a RING of
    ``layers_per_repeat`` letters (``jagodzinski_cyclic``); the longer window checks
    that every step recurs ``layers_per_repeat`` layers on (``lattice_periodic``).
    """
    if axis.get("g") is None:
        return dict(ok=False, why="no in-plane reciprocal vector in the first shell")
    if n_layers is None:
        # to confirm a repeat of layers_per_repeat the window shows it twice, plus the
        # two end layers that carry no letter (14 was too short for the 8-layer axes)
        n_layers = max(14, 2 * axis.get("layers_per_repeat", 4) + 6)
    q = np.asarray(axis["q"])
    g = np.asarray(axis["g"])
    n = q / np.linalg.norm(q)
    d = axis["d"]
    gpar = float(g @ n)

    H = h_matrix(_cell6(cell))
    rng = (-2, -1, 0, 1, 2)
    shifts = np.array([[i, j, k] for i in rng for j in rng for k in rng],
                      dtype=float) @ H.T
    pts = (iod_wrapped[None, :, :] + shifts[:, None, :]).reshape(-1, 3)

    k = _layer_index(pts, n, d)
    counts = np.bincount(k - k.min())
    full = counts.max()
    good = np.flatnonzero(counts > 0.9 * full) + k.min()
    if good.size < 4:
        return dict(ok=False, why="fewer than 4 fully populated layers")
    # longest contiguous run, centred
    runs, cur = [], [good[0]]
    for a, b in zip(good[:-1], good[1:]):
        if b == a + 1:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    run = max(runs, key=len)
    if len(run) < 4:
        return dict(ok=False, why="fewer than 4 contiguous full layers")
    mid = len(run) // 2
    lo = max(0, mid - n_layers // 2)
    seq_k = run[lo:lo + n_layers]

    psi, tk, amps = [], [], []
    for kk in seq_k:
        sel = pts[k == kk]
        z = np.exp(1j * (sel @ g)).mean()
        psi.append(z)
        amps.append(abs(z))
        tk.append(float((sel @ n).mean()))

    third = 2.0 * math.pi / 3.0
    steps, dev, clash = [], 0.0, False
    for i in range(1, len(psi)):
        dphi = np.angle(psi[i] * np.conj(psi[i - 1])) - gpar * (tk[i] - tk[i - 1])
        dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
        x = dphi / third
        m = int(round(x))
        m = 1 if m == 1 else (-1 if m == -1 else (0 if m == 0 else m % 3))
        dev = max(dev, abs(x - round(x)))
        if m == 0:
            clash = True
        steps.append(1 if m > 0 else (-1 if m < 0 else 0))

    idx = [0]
    for m in steps:
        idx.append((idx[-1] + m) % 3)
    letters = "".join("ABC"[m] for m in idx)

    # Jagodzinski from the steps: the layer between two steps is h when the stack
    # reverses and c when it carries on the same way
    def _hc(a, b):
        return "h" if a * b < 0 else ("c" if a * b > 0 else "?")

    lpr = int(axis.get("layers_per_repeat", 0)) or len(steps)
    cyc = None
    if len(steps) >= lpr:
        cyc = "".join(_hc(steps[i], steps[(i + 1) % lpr]) for i in range(lpr))
    closes = bool(len(steps) > lpr and
                  all(steps[i] == steps[i + lpr] for i in range(len(steps) - lpr)))
    hc = "".join(_hc(steps[i], steps[i + 1]) for i in range(len(steps) - 1))
    period = next((p for p in range(1, len(idx))
                   if all(idx[j] == idx[j + p] for j in range(len(idx) - p))), None)
    return dict(ok=True, n_layers=len(seq_k), spacing_A=d, positions=letters,
                jagodzinski=hc, jagodzinski_cyclic=cyc, lattice_periodic=closes,
                period=period, inplane_amp=float(np.mean(amps)),
                step_rad=[float(np.angle(psi[i] * np.conj(psi[i - 1]))
                                - gpar * (tk[i] - tk[i - 1])) for i in range(1, len(psi))],
                phase_dev=float(dev), layer_t=tk, adjacent_clash=bool(clash))


def layer_purity(cell, iod_wrapped: np.ndarray, axis: dict, labels: np.ndarray) -> dict:
    """Per-layer a-CNA composition, on the ORIGINAL cell's labels (PBC intact)."""
    q = np.asarray(axis["q"])
    n = q / np.linalg.norm(q)
    d = axis["d"]
    t = iod_wrapped @ n
    k = np.round((t - t.min()) / d).astype(int)
    out = []
    for kk in sorted(set(k.tolist())):
        sel = labels[k == kk]
        if sel.size < 8:
            continue
        vals, cnt = np.unique(sel, return_counts=True)
        j = int(np.argmax(cnt))
        out.append(dict(layer=int(kk), n=int(sel.size), majority=str(vals[j]),
                        purity=float(cnt[j] / sel.size),
                        fcc=float((sel == "fcc").mean()),
                        hcp=float((sel == "hcp").mean())))
    return dict(layers=out,
                min_purity=float(min(o["purity"] for o in out)) if out else 0.0,
                acna_string="".join("h" if o["majority"] == "hcp" else
                                    "c" if o["majority"] == "fcc" else "?"
                                    for o in out))


# ------------------------------------------------------------------- driver --
def analyse_frame(cell, types: np.ndarray, coords: np.ndarray, cfg: dict) -> dict:
    """One frame: axis, candidates, a-CNA fractions, layer stack, layer purity."""
    cell = _cell6(cell)
    iod_raw = coords[types == int(cfg["type_framework"])]
    iod = wrap_into_box(iod_raw, tuple(cell) + ((0.0, 0.0, 0.0),))
    axis = find_axis(cell, iod, cfg)
    if not axis.get("found"):
        return dict(ok=False, why="no candidate axis in the spacing window")
    box = to_freud_box(cell)
    labels = acna(box, iod)
    rec = dict(ok=True, axis={k: v for k, v in axis.items() if k != "candidates"},
               candidates=axis["candidates"],
               fcc=float((labels == "fcc").mean()), hcp=float((labels == "hcp").mean()),
               bcc=float((labels == "bcc").mean()))
    rec["stack"] = layer_stack(cell, iod, axis, cfg)
    rec["purity"] = layer_purity(cell, iod, axis, labels)
    return rec


def window_times(t_conv: Optional[float], t_end: float, cfg: dict) -> List[float]:
    """The ``window_frames`` times (ps from the first dump frame) a run is read at.

    After first conversion: from ``t_conv + window_start_ps`` to ``t_conv +
    window_end_ps``, clipped 1 ps before the end; a run that never converts is read
    over its last ``unconverted_window_ps``. The source's ``windows(arm, "conv")``.
    """
    n = int(cfg["window_frames"])
    if t_conv is None:
        t1 = t_end
        ts = np.linspace(t1 - float(cfg["unconverted_window_ps"]), t1 - 1.0, n)
    else:
        t1 = min(t_conv + float(cfg["window_end_ps"]), t_end - 1.0)
        ts = np.linspace(t_conv + float(cfg["window_start_ps"]), t1, n)
    return [float(t) for t in ts]


def stacking_record(dump, t_conv: Optional[float], t_end: float, spec: dict) -> dict:
    """``{"times", "frames", "verdict"}`` of one run, the source's ``analyse_arm``.

    ``spec`` is system.yaml as a dict: ``es.stacking`` and ``es.md_timestep_ps``. Each
    time is rounded to the nearest dump frame, counted from the first; a time past the
    last frame, or a torn frame, is skipped, as in the source.

    The frame spacing is the first interval of the dump, so the dump must have two
    frames and every frame read must sit on that grid (step ``s0 + i (s1 - s0)``);
    anything else raises ``ValueError`` rather than reading the wrong time.
    """
    cfg = spec["es"]["stacking"]
    lf = lammps_frames
    offs = lf.dump_index(dump)
    if len(offs) < 2:
        raise ValueError(f"{dump}: {len(offs)} complete frame(s); the frame spacing "
                         "needs at least two")
    s0 = lf.read_frame_at(dump, offs[0])[0]
    s1 = lf.read_frame_at(dump, offs[1])[0]
    if s1 <= s0:
        raise ValueError(f"{dump}: first two frames at steps {s0}, {s1}")
    dt = (s1 - s0) * float(spec["es"]["md_timestep_ps"])
    times = window_times(t_conv, t_end, cfg)
    out = []
    for t in times:
        i = int(round(t / dt))
        if i >= len(offs):
            continue
        fr = lf.read_frame_at(dump, offs[i])
        if fr is None:
            continue
        step, cell, types, coords = fr
        if step != s0 + i * (s1 - s0):
            raise ValueError(
                f"{dump}: frame {i} is at step {step}, not {s0 + i * (s1 - s0)}: the "
                f"dump's spacing is not uniform ({s1 - s0} steps between the first "
                f"two frames), so t = {t} ps cannot be read off the frame index")
        rec = analyse_frame(cell, types, coords, cfg)
        rec["t_ps"] = float(i * dt)
        out.append(rec)
    return dict(times=times, frames=out, verdict=verdict(out, cfg),
                mode_tied=mode_tied(out))


def canon(hc: Optional[str], pmax: Optional[int] = None) -> Optional[str]:
    """Shortest repeating unit of an h/c string, in its lowest rotation, or None.

    Frames are read from different starting layers, so the same stack comes back as
    ``cchhc`` in one frame and ``hhcch`` in the next; the canonical unit is what makes
    frame-to-frame agreement meaningful. A unit is only called when the string shows
    it at least twice; ``pmax`` (the cell's layers per repeat) caps the period tried.
    """
    if not hc or "?" in hc:
        return None
    for p in range(1, (pmax or len(hc)) + 1):
        if 2 * p > len(hc):
            return None              # window too short to confirm this period
        if all(hc[i] == hc[i % p] for i in range(len(hc))):
            rots = [hc[i:p] + hc[:i] for i in range(p)]
            return min(rots)
    return None


def unit_class(unit: Optional[str]) -> Optional[str]:
    """Direction-free name of an h/c unit: lowest rotation of the unit or of its reverse.

    Ported verbatim from the research code of the paper's gallery figure (the
    manuscript itself prints no unit string). The sign of the stacking normal q is arbitrary (``find_axis`` may
    return q or -q), and reading the stack the other way turns e.g. ``cchhchch`` (Zhdanov
    3122) into ``cchchchh`` (3221): the same stacking seen from the other side. Printed
    units are compared through this class; :func:`canon` (rotation only) and the mode
    in :func:`verdict` stay as the research module has them.
    """
    if not unit:
        return unit
    rots = [unit[i:] + unit[:i] for i in range(len(unit))]
    r = unit[::-1]
    rots += [r[i:] + r[:i] for i in range(len(r))]
    return min(rots)


def polytype(unit: Optional[str]) -> dict:
    """Zhdanov and Ramsdell symbols of an h/c repeat unit.

    Walk the stack: an h layer reverses the step direction, a c layer keeps it. With an
    odd number of h the direction returns only after a second pass, so the step pattern
    is 2p long. Runs of equal steps give the Zhdanov numbers; the step sum over one
    closed pattern decides hexagonal (0 mod 3, that many layers) against rhombohedral
    (three times as many).
    """
    if not unit:
        return dict(zhdanov=None, ramsdell=None)
    steps, sgn = [], 1
    for _ in range(2):
        for ch in unit:
            steps.append(sgn)
            sgn = -sgn if ch == "h" else sgn
        if sgn == 1:
            break
    if all(x == steps[0] for x in steps):
        return dict(zhdanov="(inf)", ramsdell="3C")
    # rotate to a run boundary so the first run is not split across the ends
    i0 = next(i for i in range(len(steps)) if steps[i - 1] != steps[i])
    steps = steps[i0:] + steps[:i0]
    runs, cur = [], 1
    for a, b in zip(steps, steps[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    p = len(steps)
    tot = sum(steps) % 3
    return dict(zhdanov="(" + " ".join(str(r) for r in runs) + ")",
                ramsdell=f"{p if tot == 0 else 3 * p}{'H' if tot == 0 else 'R'}")


def verdict(frames: List[dict], cfg: dict) -> dict:
    """The run's call and repeat unit from its window frames.

    ``call``: ``ok``; ``ok-noisy`` (unit reproduced, steps further than ``dev_ok``
    from 2 pi / 3); ``aperiodic`` (no unit shared by ``agree_frac`` of the frames);
    ``disordered_3d`` (mean worst-layer purity below ``min_purity_ok``);
    ``axis-not-close-packed`` (mean in-plane order below ``inplane_ok``); ``no-axis``
    (no frame had an axis -- then the dict holds ``call`` only, as in the source).
    ``repeat_unit`` is the unit only when the call is ``ok``; ``repeat_unit_seen`` is
    the unit whatever the call, and the one a product is read from.
    """
    good = [f for f in frames if f.get("ok")]
    if not good:
        return dict(call="no-axis")
    inpl = float(np.mean([f["axis"]["inplane"] for f in good]))
    lay = float(np.mean([f["axis"]["layering"] for f in good]))
    pur = float(np.mean([f["purity"]["min_purity"] for f in good]))
    dev = float(np.mean([f["stack"]["phase_dev"] for f in good if f["stack"].get("ok")]
                        or [1.0]))
    lpr = int(np.median([f["axis"]["layers_per_repeat"] for f in good]))
    units = window_units(good, lpr)
    mode = max(set(units), key=units.count) if units else None
    agree = units.count(mode) if mode else 0
    # from the repeat unit when one exists: the raw window is not a whole number of
    # repeats, so counting h over it puts cchh anywhere between 0.44 and 0.56
    h_frac = (mode.count("h") / len(mode) if mode else
              float(np.mean([f["stack"]["jagodzinski"].count("h")
                             / max(1, len(f["stack"]["jagodzinski"]))
                             for f in good if f["stack"].get("ok")] or [float("nan")])))
    call = "ok"
    if inpl < float(cfg["inplane_ok"]):
        call = "axis-not-close-packed"
    elif pur < float(cfg["min_purity_ok"]):
        call = "disordered_3d"
    elif mode is None or agree < float(cfg["agree_frac"]) * len(good):
        call = "aperiodic"
    elif dev > float(cfg["dev_ok"]):
        call = "ok-noisy"           # unit reproduced, but the steps are far from 2pi/3
    pt = polytype(mode)
    return dict(call=call, layering=lay, inplane=inpl, min_purity=pur, phase_dev=dev,
                h_fraction=h_frac, layers_per_repeat=lpr,
                zhdanov=pt["zhdanov"], ramsdell=pt["ramsdell"],
                repeat_unit=(mode if call == "ok" else None),
                repeat_unit_seen=mode, frames_agreeing=f"{agree}/{len(good)}")


def window_units(good: List[dict], lpr: int) -> List[str]:
    """The units :func:`verdict` takes the mode of: per frame with an axis (``good``),
    the cyclic ``lpr``-letter string reduced to its shortest repeat and lowest rotation;
    counted only when the wider window confirms lattice periodicity. (Factored out of
    the source's ``verdict``, unchanged.)"""
    units = [canon(f["stack"]["jagodzinski_cyclic"] * 2, lpr)
             for f in good if f["stack"].get("ok") and f["stack"].get("lattice_periodic")]
    return [u for u in units if u]


def mode_tied(frames: List[dict]) -> bool:
    """Whether two or more units share the top count among a run's window frames -- then
    :func:`verdict`'s ``repeat_unit_seen`` is whichever the set iterates first (hash
    order). Added here, not in the source; the same frames and units as the verdict."""
    good = [f for f in frames if f.get("ok")]
    if not good:
        return False
    units = window_units(good, int(np.median([f["axis"]["layers_per_repeat"]
                                              for f in good])))
    if not units:
        return False
    top = max(units.count(u) for u in set(units))
    return sum(1 for u in set(units) if units.count(u) == top) > 1


# ----------------------------------------------------------------- selftest --
def _fcc(a_c: float, n: int = 4):
    """Ideal 3C crystal, ``n``^3 conventional cells. Cubic cell, so xy = xz = yz = 0."""
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    frac = (cells[:, None, :] + base[None, :, :]).reshape(-1, 3) / n
    H = np.diag([a_c * n] * 3)
    return (a_c * n, a_c * n, a_c * n, 0.0, 0.0, 0.0), frac @ H.T


def _hcp(a: float, c: float, n: int = 4):
    """Ideal 2H crystal. The cell is already LAMMPS-restricted (a2 has no z, a3 no x/y)."""
    base = np.array([[0, 0, 0], [1 / 3, 2 / 3, .5]])
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    frac = (cells[:, None, :] + base[None, :, :]).reshape(-1, 3) / n
    H = np.array([[a, -a / 2, 0.0], [0.0, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, c]]) * n
    lx, ly, lz = H[0, 0], H[1, 1], H[2, 2]
    return (lx, ly, lz, H[0, 1], H[0, 2], H[1, 2]), (H @ frac.T).T


def _cchh(a: float, n: int = 4):
    """Ideal ``cchh`` (Zhdanov (3 1), 12R) in a cell of FOUR close-packed layers.

    Not in the source's selftest; it is the case the source's note had to retract
    ("a 4-layer cell cannot hold cchh"). Layers A B C A at z = 0, d, 2d, 3d (steps
    + + + then - into the next cell); the fourth step lands the layer above on C, so
    the third lattice vector carries the in-plane shift A -> C, (a/2, a/(2 sqrt 3)),
    on top of 4d. ``n`` x ``n`` in-plane cells, d = a sqrt(2/3).
    """
    d = a * math.sqrt(2.0 / 3.0)
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([-a / 2, a * math.sqrt(3) / 2, 0.0])
    shift = (2 / 3) * a1 + (1 / 3) * a2              # sublattice C relative to A
    a3 = shift + np.array([0.0, 0.0, 4 * d])
    pos = []
    for layer, m in enumerate((0, 1, 2, 0)):          # A B C A
        off = m * ((1 / 3) * a1 + (2 / 3) * a2) + np.array([0.0, 0.0, layer * d])
        for i in range(n):
            for j in range(n):
                pos.append(i * a1 + j * a2 + off)
    H = np.column_stack([n * a1, n * a2, a3])
    return (H[0, 0], H[1, 1], H[2, 2], H[0, 1], H[0, 2], H[1, 2]), np.array(pos)


def _default_cfg() -> dict:
    import yaml
    spec = yaml.safe_load((Path(__file__).resolve().parents[1] / "system.yaml").read_text())
    return spec["es"]["stacking"]


def selftest(cfg: Optional[dict] = None) -> int:
    """Ideal crystals, where the answer is known -- and the {100} trap that started this.

    ``a_c = 7.0`` puts the fcc {100} spacing (3.50 A) INSIDE the search window together
    with {111} (4.04 A): a rule that scores on layering alone cannot tell them apart;
    the six-fold in-plane test must, and that is the assertion. ``cfg`` defaults to
    system.yaml's ``es.stacking``.
    """
    cfg = _default_cfg() if cfg is None else cfg
    fails = []

    def check(label, got, want):
        ok = got == want if isinstance(want, str) else bool(want)
        print(f"  {'PASS' if ok else 'FAIL'}  {label}: {got}")
        if not ok:
            fails.append(label)

    cell, pts = _fcc(7.0)
    ax = find_axis(cell, pts, cfg)
    check("fcc axis spacing ~ a/sqrt(3) = 4.04", f"{ax['d']:.2f}", "4.04")
    check("fcc in-plane six-fold ~ 1", f"{ax['inplane']:.2f}", "1.00")
    sq = [c for c in ax["candidates"] + ax["rejected"] if abs(c["d"] - 3.50) < 0.05]
    if sq:
        check("fcc {100} candidate rejected (in-plane < 0.5)", f"{sq[0]['inplane']:.2f}",
              sq[0]["inplane"] < 0.5)
        check("fcc {100} candidate layers strongly (the trap)",
              f"{sq[0]['layering']:.2f}", sq[0]["layering"] > 0.9)
    else:
        check("fcc {100} candidate present in the scan", "absent", False)
    st = layer_stack(cell, pts, ax, cfg)
    check("fcc repeat unit", canon(st["jagodzinski"]), "c")

    a = 4.676
    cell, pts = _hcp(a, 2 * a * math.sqrt(2 / 3))
    ax = find_axis(cell, pts, cfg)
    check("hcp axis spacing ~ c/2 = 3.82", f"{ax['d']:.2f}", "3.82")
    check("hcp in-plane six-fold ~ 1", f"{ax['inplane']:.2f}", "1.00")
    st = layer_stack(cell, pts, ax, cfg)
    check("hcp repeat unit", canon(st["jagodzinski"]), "h")

    cell, pts = _cchh(a)
    ax = find_axis(cell, pts, cfg)
    check("cchh cell: 4 layers per repeat", str(ax.get("layers_per_repeat")), "4")
    st = layer_stack(cell, pts, ax, cfg)
    check("cchh cyclic repeat unit",
          canon((st.get("jagodzinski_cyclic") or "") * 2, 4), "cchh")

    print("SELFTEST", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 0 if not fails else 1


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["--selftest"]:
        raise SystemExit("usage: stacking.py --selftest")
    raise SystemExit(selftest())
