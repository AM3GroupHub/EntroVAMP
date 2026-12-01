"""What the diagnosis page of one run shows, gathered from the run folder and the census rows.

Each panel's data, or one sentence saying why it cannot be drawn. Every rule is the census's
(analysis/census.py, stacking.py, products.py); the snapshot cameras are Fig. 4's reduction's
(analysis/cameras.py) and the Ag read is analysis/ag_sites.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

#: The running mean drawn over the CV traces (ps).
SMOOTH_PS = 20.0
#: Paper names of the reference phases, in Fig. 4's order, and their CV columns.
PHASES = (("alpha", "alpha", "s_alpha"), ("beta", "hcp", "s_hcp"), ("gamma", "cubic", "s_cubic"))
#: Fig. 4's stand-ins for the a-CNA classes (bcc, hcp, fcc, other).
STAND_INS = {"bcc": "Na", "hcp": "Mg", "fcc": "Al"}


def _by_path(name: str, path: Path):
    """A module loaded from its file, once."""
    import importlib.util
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def sibling(name: str):
    """A sibling analysis module, under the prefix census.py gives its siblings."""
    return _by_path(f"_es_analysis.{name}", HERE / f"{name}.py")


def cameras():
    """analysis/cameras.py, whose cameras draw the snapshots."""
    return sibling("cameras")


def es_blocks():
    """figures/common/es_blocks.py: the palette and blocks of the paper's AgI figures."""
    return _by_path("es_blocks", REPO / "figures" / "common" / "es_blocks.py")


class Missing(Exception):
    """A panel that cannot be drawn; the message says why."""


# ------------------------------------------------------------------ thermo
def thermo_sections(log_path) -> list[dict]:
    """Every thermo section of a LAMMPS log as ``{column: array}``; rows of the wrong width skipped."""
    secs, cols, rows = [], None, []
    in_block = False

    def flush():
        if in_block and rows:
            a = np.asarray(rows)
            secs.append({c: a[:, i] for i, c in enumerate(cols)})
    for line in open(log_path, errors="ignore"):
        parts = line.split()
        if parts and parts[0] == "Step":
            flush()
            cols, rows, in_block = parts, [], True
            continue
        if in_block:
            if line.startswith("Loop time of"):
                flush()
                rows, in_block = [], False
                continue
            if len(parts) != len(cols):
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    flush()
    return secs


def energy_track(log_path, col: dict, cv: str, n_atoms: int, dt_ps: float) -> dict:
    """The production run's potential energy per atom beside the COLVAR's ``cv`` at the same time."""
    if not Path(log_path).is_file():
        raise Missing(f"no {Path(log_path).name} in the run folder: the energy is its thermo output")
    secs = [s for s in thermo_sections(log_path) if "Step" in s and "PotEng" in s]
    if not secs:
        raise Missing(f"{Path(log_path).name} has no thermo section with Step and PotEng")
    th = secs[-1]                                 # the production run, after reset_timestep 0
    t_th = th["Step"] * dt_ps
    e_th = th["PotEng"] / float(n_atoms)
    t_cv, s_cv = col["time"], col[cv]
    dt_cv = float(np.median(np.diff(t_cv))) if t_cv.size > 1 else 1.0
    tol = max(0.5 * abs(dt_cv), 1e-9)
    j = np.clip(np.searchsorted(t_cv, t_th), 1, max(t_cv.size - 1, 1))
    j = np.where(np.abs(t_cv[j - 1] - t_th) <= np.abs(t_cv[np.minimum(j, t_cv.size - 1)] - t_th),
                 j - 1, j)
    j = np.clip(j, 0, t_cv.size - 1)
    ok = np.abs(t_cv[j] - t_th) <= tol
    if not ok.any():
        raise Missing(f"no thermo row of {Path(log_path).name} has a COLVAR row at its time")
    return {"t_ps": t_th[ok], "s": s_cv[j[ok]], "e_atom": e_th[ok], "n": int(ok.sum()),
            "n_unmatched": int((~ok).sum()), "last_ps": float(t_th[-1]),
            "source": Path(log_path).name}


# ------------------------------------------------------------------ the deck
def _plumed_lines(text: str):
    """``(label, action, {key: value})`` of each action line of a PLUMED deck."""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        label = None
        if toks[0].endswith(":"):
            label, toks = toks[0][:-1], toks[1:]
        if not toks:
            continue
        kv = dict(t.split("=", 1) for t in toks[1:] if "=" in t)
        yield kv.get("LABEL", label), toks[0], kv


def plumed_deck(run_dir: Path, decks) -> dict:
    """The biased CV (METAD ARG), the COMBINE definitions and the walls of the run's deck."""
    names = [run_dir / n for n in decks] + sorted(run_dir.glob("*.dat"))
    for p in names:
        if not p.is_file():
            continue
        acts = list(_plumed_lines(p.read_text(errors="ignore")))
        metad = [kv for _l, a, kv in acts if a == "METAD"]
        if not metad:
            continue
        combine = {lab: {"arg": kv["ARG"].split(","),
                         "coef": [float(x) for x in kv["COEFFICIENTS"].split(",")],
                         "par": [float(x) for x in kv.get("PARAMETERS", "").split(",") if x]
                         or [0.0] * len(kv["ARG"].split(",")),
                         "pow": [float(x) for x in kv.get("POWERS", "").split(",") if x]
                         or [1.0] * len(kv["ARG"].split(","))}
                   for lab, a, kv in acts if a == "COMBINE"}
        walls = [{"arg": kv["ARG"], "at": float(kv["AT"]), "kind": a}
                 for _l, a, kv in acts if a in ("UPPER_WALLS", "LOWER_WALLS")]
        return {"file": p.name, "biased": metad[0]["ARG"].split(",")[0], "combine": combine,
                "walls": walls}
    return {"file": None, "biased": None, "combine": {}, "walls": []}


def cv_at(name: str, point: dict, deck: dict):
    """The value of CV ``name`` at a point given by the COLVAR columns, through the deck's COMBINE."""
    if name in point:
        return float(point[name])
    c = deck["combine"].get(name)
    if c is None or any(a not in point for a in c["arg"]):
        return None
    return float(sum(k * (point[a] - p) ** w
                     for a, k, p, w in zip(c["arg"], c["coef"], c["par"], c["pow"])))


def anchors() -> dict:
    """The phases' basin means and sds of every CV (configs/path_recalibration_380.json, Fig. 4's)."""
    d = json.loads((HERE.parent / "configs" / "path_recalibration_380.json").read_text())
    return {paper: {"mean": d["anchors_used"][res], "sd": d["sds_used"][res]}
            for paper, res, _cv in PHASES}


# ------------------------------------------------------------------ per sample
def census_frames(dump, es: dict):
    """``(t_ps, frame)`` of each census sample, read as census.arm_series reads them."""
    from entrovamp.es import lammps_frames as lf
    offs = lf.dump_index(dump)
    s0 = lf.read_frame_at(dump, offs[0])[0]
    s1 = lf.read_frame_at(dump, offs[1])[0]
    md_dt = float(es["md_timestep_ps"])
    step = max(1, int(round(float(es["stride_ps"]) / ((s1 - s0) * md_dt))))
    for off in offs[::step]:
        fr = lf.read_frame_at(dump, off)
        if fr:
            yield (fr[0] - s0) * md_dt, fr


def samples(dump, rows_t, es: dict, ftype: int, ctype: int) -> dict:
    """At each census sample: the Ag site read, and the positions and cell for the classifier."""
    ags = sibling("ag_sites")
    out = {"t_ps": [], "tetrahedral": [], "octahedral": [], "antisite": [], "pos": [],
           "cell": [], "types": None}
    for t, fr in census_frames(dump, es):
        _st, cell, types, x = fr
        f = ags.site_fractions(cell, x[types == ctype], x[types == ftype])
        out["t_ps"].append(float(t))
        for k in ("tetrahedral", "octahedral", "antisite"):
            out[k].append(f[k])
        out["pos"].append(x)
        out["cell"].append(cell)
        out["types"] = types
    for k in ("t_ps", "tetrahedral", "octahedral", "antisite"):
        out[k] = np.asarray(out[k], float)
    if not np.array_equal(out["t_ps"], np.asarray(rows_t, float)):
        raise ValueError("the dump's frames are not the census's samples: read again, or the "
                         "dump changed during the analysis")
    return out


def frame_at(dump, offs, t_ps: float, dt_frame: float, s0: int, md_dt: float):
    """The frame of step ``s0 + t / md_dt``: at its index on the even grid, else up to 3 frames away."""
    from entrovamp.es import lammps_frames as lf
    want = s0 + int(round(t_ps / md_dt))
    i = int(round(t_ps / dt_frame))
    for j in [i] + [i + k * sgn for k in (1, 2, 3) for sgn in (-1, 1)]:
        if 0 <= j < len(offs):
            fr = lf.read_frame_at(dump, offs[j])
            if fr and fr[0] == want:
                return fr
    raise Missing(f"no frame of step {want} ({t_ps:g} ps) near frame {i} of the dump")


def classifier(smp: dict, checkpoint, partition: dict, type_map: dict) -> dict:
    """Mean probability of each microstate over the Ag atoms, at each sample."""
    ck = Path(checkpoint) if checkpoint else None
    if ck is None or not ck.is_file():
        raise Missing("needs the joint checkpoint "
                      f"{ck.name if ck else 'best-epoch007-loss-6.8509.ckpt'} (run/01_fetch.sh "
                      "links it; or --checkpoint CKPT) and torch")
    try:
        from entrovamp.cv.floored_kl import _registered_z, encode_logits   # no public entry
        from entrovamp.cv.wrappers import load_encoder_logits
    except ImportError as e:
        raise Missing(f"needs torch to encode the frames ({e})") from None
    enc = load_encoder_logits(ck, symbol="Ag", device="cpu")
    z = np.array([int(type_map[int(t)]) for t in smp["types"]])
    if not np.array_equal(z, _registered_z(enc)):
        raise Missing(f"the checkpoint encodes its registered {len(_registered_z(enc))}-atom cell; "
                      f"this run's {len(z)} atoms in id order are not it")
    lg = encode_logits(enc, np.stack(smp["pos"]), np.stack(smp["cell"]), device="cpu")
    x = lg.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=-1, keepdims=True)
    return {"t_ps": smp["t_ps"], "p_mean": p.mean(axis=1), "partition": partition,
            "checkpoint": ck.name}


# ------------------------------------------------------------------ snapshots
def _iodine_frame(R4, cell, types, x, ftype: int):
    """Fig. 4's I-only frame: wrapped positions, a-CNA stand-in names."""
    acna = sibling("acna")
    iod = x[types == ftype]
    frac = np.linalg.solve(np.asarray(cell).T, iod.T).T
    frac -= np.floor(frac)
    pos = frac @ np.asarray(cell)
    ct = acna.cell_tuple(cell)
    lab = acna.acna(acna.to_freud_box(ct), acna.wrap_into_box(iod, ct))
    names = np.array([STAND_INS.get(str(s), "Si") for s in lab])
    ids = np.flatnonzero(types == ftype) + 1
    return R4.Frame(positions=pos, cell=np.asarray(cell, float), names=names, ids=ids)


def snapshot_times(r: dict, dt_frame: float, unconverted_window_ps: float = 100.0) -> list[tuple]:
    """``(t_ps, label, kind)`` of the run's events: start, first conversion, window frames, end."""
    end = float(r["dump"]["last_whole_t_ps"])
    out = [(0.0, "start", "start")]
    if r["first_conversion_ps"] is not None:
        out.append((float(r["first_conversion_ps"]), "first conversion", "conversion"))
    where = ("window" if r["first_conversion_ps"] is not None
             else f"last {unconverted_window_ps:g} ps, frame")
    for k, t in enumerate((r["stacking_window"] or {}).get("frames_read_ps", [])):
        out.append((float(t), f"{where} {k + 1}", "window"))
    if all(abs(t - end) > 0.5 * dt_frame for t, _l, _k in out):
        out.append((end, "end", "end"))
    return out


def snapshots(dump, r: dict, dt_frame: float, ftype: int, es: dict) -> list[dict]:
    """Each event frame's iodine as Fig. 4 draws it, or why it is not drawn."""
    from entrovamp.es import lammps_frames as lf
    R4 = cameras()
    st = sibling("stacking")
    stacking_cfg = es["stacking"]
    md_dt = float(es["md_timestep_ps"])
    offs = lf.dump_index(dump)
    s0 = lf.read_frame_at(dump, offs[0])[0]
    events = snapshot_times(r, dt_frame, float(stacking_cfg["unconverted_window_ps"]))
    frames, units, lost = {}, {}, {}
    for t, _label, _kind in events:
        try:
            fr = frame_at(dump, offs, t, dt_frame, s0, md_dt)
        except Missing as e:
            lost[t] = str(e)
            continue
        frames[t] = (fr, _iodine_frame(R4, fr[1], fr[2], fr[3], ftype))
    window = [t for t, _l, k in events if k == "window" and t in frames]
    reads = {t: st.analyse_frame(frames[t][0][1], frames[t][0][2], frames[t][0][3],
                                 {**stacking_cfg, "type_framework": ftype}) for t in window}
    good = [reads[t] for t in window if reads[t].get("ok")]
    if good:
        lpr = int(np.median([f["axis"]["layers_per_repeat"] for f in good]))
        for t in window:
            got = st.window_units([reads[t]], lpr) if reads[t].get("ok") else []
            units[t] = got[0] if got else None
    prod = None
    for t in window[::-1] + [t for t, _l, k in events if k == "end"]:
        try:
            prod = R4.product_panel(frames[t][1], frames[t][1], ["Mg", "Al"])
            break
        except Exception:                          # noqa: BLE001  not close-packed
            continue
    out = []
    for t, label, kind in events:
        if t in lost:
            out.append({"t_ps": t, "label": label, "kind": kind, "unit": None, "counts": None,
                        "missing": lost[t]})
            continue
        fr = frames[t][1]
        tries = []
        if kind == "start" or (fr.names == "Na").mean() > 0.5:
            tries.append(("alpha", lambda fr=fr: R4.alpha_panel(fr)))
        if kind in ("window", "end"):
            tries.append(("product", lambda fr=fr: R4.product_panel(fr, fr, ["Mg", "Al"])))
        if prod is not None:
            tries.append(("product camera", lambda fr=fr: R4.intermediate_panel(prod, fr)))
        tries.append(("alpha", lambda fr=fr: R4.alpha_panel(fr)))
        panel, why, view = None, [], None
        for name, fn in tries:
            try:
                panel, view = fn(), name
                break
            except Exception as e:                 # noqa: BLE001  the camera found no axis
                why.append(f"{name} view: {type(e).__name__}")
        counts = {c: int((fr.names == s).sum()) for c, s in
                  (("bcc", "Na"), ("hcp", "Mg"), ("fcc", "Al"), ("other", "Si"))}
        unit = units.get(t)
        if r["first_conversion_ps"] is None and counts["bcc"] >= float(es["bcc_lost"]) * len(fr.names):
            unit = None                      # a bcc frame of a run that never converts
        rec = {"t_ps": t, "label": label, "kind": kind, "unit": unit, "counts": counts,
               "alpha_frame": counts["bcc"] >= float(es["bcc_lost"]) * len(fr.names)}
        if panel is None:
            rec["missing"] = "no camera found (" + "; ".join(why) + ")"
        else:
            rec.update(xy=np.asarray(panel["xy"], float),
                       cls=R4.class_codes(panel["names"]),
                       letters=panel["letters"] if view == "product" else "", view=view,
                       layer_y=np.asarray(panel["layer_y"], float))
        out.append(rec)
    return out


# ------------------------------------------------------------------ the page's data
def collect(run_dir, r: dict, rows: np.ndarray, dump, colvar_path, spec: dict, types: tuple,
            checkpoint=None, comparison=None, log=print) -> dict:
    """Every panel's data for the page of ``run_dir``, or why it is not drawn."""
    from entrovamp.es import colvar as cvio
    from entrovamp.es import lammps_frames as lf
    cen = sibling("census")
    es = spec["es"]
    run_dir = Path(run_dir)
    ftype, ctype = types
    dt = float(es["md_timestep_ps"])
    offs = lf.dump_index(dump)
    s0 = lf.read_frame_at(dump, offs[0])[0]
    s1 = lf.read_frame_at(dump, offs[1])[0]
    dt_frame = (s1 - s0) * dt
    n_atoms = int(lf.read_frame_at(dump, offs[0])[2].size)
    d = {"record": r, "rows": rows, "missing": {}, "es": es, "dt_frame": dt_frame}
    col = cvio.read_colvar(colvar_path)
    d["colvar"] = col
    deck = plumed_deck(run_dir, list((es.get("decks") or {}).values()))
    d["deck"] = deck
    d["page_notes"] = []
    end = float(r["dump"]["last_whole_t_ps"])
    if col["time"][-1] > end + 0.5 * dt_frame:
        d["page_notes"].append(
            f"the COLVAR runs to {col['time'][-1]:g} ps, past the dump's last whole frame at "
            f"{end:g} ps: the COLVAR rows are drawn to {end:g} ps only")
        keep = col["time"] <= end + 1e-9
        col = d["colvar"] = {k: v[keep] for k, v in col.items()}
    d["biased"] = deck["biased"] if deck["biased"] in col else None
    if d["biased"] is None:
        d["missing"]["cv"] = (f"the biased CV is unknown: no PLUMED deck with a METAD line in the "
                              f"folder" if deck["file"] is None else
                              f"the deck {deck['file']} biases {deck['biased']}, not a COLVAR column")
    d["anchors"] = anchors()
    d["anchor_cv"], d["off_path"] = {}, []
    perp = deck["combine"].get(deck["walls"][0]["arg"]) if deck["walls"] else None
    for p, a in d["anchors"].items():
        v = cv_at(d["biased"], a["mean"], deck) if d["biased"] else None
        if v is not None and perp is not None and d["biased"] in deck["combine"]:
            off = cv_at(deck["walls"][0]["arg"], a["mean"], deck)
            if off is not None and abs(off) > max(abs(w["at"]) for w in deck["walls"]):
                d["off_path"].append(p)
                v = None
        d["anchor_cv"][p] = v
    try:
        d["ag_reference"] = json.loads(
            (HERE.parent / "expected" / "ag_site_reference.json").read_text())["phases"]
    except FileNotFoundError:
        d["ag_reference"] = None
    log("  diagnosis: thermo")
    try:
        if d["biased"] is None:
            raise Missing(d["missing"]["cv"])
        d["energy"] = energy_track(run_dir / "lmp.log", col, d["biased"], n_atoms, dt)
        if d["energy"]["last_ps"] < end - 1.0:
            d["page_notes"].append(
                f"the thermo output of lmp.log ends at {d['energy']['last_ps']:g} ps (its last whole "
                f"row), the dump at {end:g} ps: the energy (panel b) stops there")
    except Missing as e:
        d["missing"]["energy"] = str(e)
    if not {"s_alpha", "s_hcp"} <= set(col):
        d["missing"]["plane"] = "the COLVAR has no s_alpha and s_hcp columns"
    log("  diagnosis: Ag sites and the classifier at the census samples")
    smp = samples(dump, d["rows"][:, 0], es, ftype, ctype)
    d["ag"] = {k: smp[k] for k in ("t_ps", "tetrahedral", "octahedral", "antisite")}
    thr = dict(es["classify"])
    d["acna_class"] = [cen.classify(f, h, b, **thr) for _t, b, f, h, _p in d["rows"]]
    d["ag_ordered"] = d["rows"][:, 4] > float(es["agag_ordered_cut"])
    try:
        d["classifier"] = classifier(smp, checkpoint, spec["phase_partition"], spec["type_map"])
    except Missing as e:
        d["missing"]["classifier"] = str(e)
    log("  diagnosis: snapshots")
    d["snapshots"] = snapshots(dump, r, dt_frame, ftype, es)
    if comparison is not None:
        d["comparison"] = comparison
    else:
        d["missing"]["comparison"] = ("the run's CV is not one of system.yaml's es.arms "
                                      "(name the folder es380_agi_<arm>, or launch.json's arm)")
    return d
