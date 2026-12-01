"""The a-CNA census of the AgI metadynamics runs, read through md/: the 44 of the graph-network
CV, and (``--campaign latent_mlp64``) the 48 of the MACE-latent CV.

Per run, one sample every ``stride_ps``: the I-sublattice a-CNA fractions and the Ag-Ag g(r)
first peak. The first conversion is the first sample after which the I bcc fraction stays
below ``bcc_lost`` for ``sustain_ps``; the a-CNA class is read over ``window_ps`` after it and
over the last ``window_ps``. The paper's product comes from the stacking sequence
(stacking.py, products.py). Every threshold is read from system.yaml's ``es:`` block.

    python analysis/census.py -c configs/census.yaml     # writes expected/agi_es380.json
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from entrovamp.es import colvar, lammps_frames

#: The CSV's columns, in its order: what expected/agi_es380.json pins per arm.
CSV_COLUMNS = ("arm", "chord", "conv_ps", "bias_kT", "c_bcc", "c_fcc", "c_hcp", "c_peak",
               "c_ag", "c_product", "e_fcc", "e_hcp", "e_peak", "e_ag", "e_product")
#: The product label of an arm that never converts (the CSV's spelling).
UNCONVERTED = "none"


def classify(fcc, hcp, bcc, alpha_bcc=0.5, pure=0.6, other_below=0.2, sd_sum=0.6):
    """The I framework's phase from its a-CNA fractions. First match wins.

    Verbatim from the harvest, with its literals as keyword defaults (system.yaml's
    ``es.classify`` states them): alpha while bcc survives; gamma / beta when one
    close-packed stacking dominates and the other is nearly absent; sd (stacking-
    disordered) when close-packed but neither pure; else mixed.
    """
    if bcc > alpha_bcc:
        return "alpha"
    if fcc > pure and hcp < other_below:
        return "gamma"
    if hcp > pure and fcc < other_below:
        return "beta"
    if fcc + hcp > sd_sum:
        return "sd"
    return "mixed"


def first_conversion(t, bcc, sustain_ps, bcc_lost=0.2, min_samples=3):
    """First ``t[i]`` with ``bcc < bcc_lost`` on every sample in ``[t[i], t[i] + sustain_ps)``.

    The window must hold at least ``min_samples`` samples, so the end of a run cannot
    "convert" on one or two stray samples. ``None`` if no sample qualifies. With the
    campaign's 5 ps stride and 20 ps sustain the window holds 4 samples.
    """
    t, bcc = np.asarray(t, float), np.asarray(bcc, float)
    for i in range(t.size):
        w = (t >= t[i]) & (t < t[i] + sustain_ps)
        if w.sum() >= min_samples and (bcc[w] < bcc_lost).all():
            return float(t[i])
    return None


def product_in_window(rows, mask, cut, thresholds=None) -> dict:
    """Mean of each column over ``mask`` -> the harvest's window record.

    ``rows`` (n, 5): t, bcc, fcc, hcp, Ag-Ag peak. Rounded as the harvest rounded
    (fractions 3 decimals, peak 2); the product and the Ag verdict are read off the
    UNROUNDED means.
    """
    m = np.asarray(rows, float)[np.asarray(mask)].mean(axis=0)
    # round() of the numpy scalar, as the harvest did: numpy's rounding (scale, rint,
    # unscale), which is not Python's correctly rounded float round() at a tie
    return {"bcc": float(round(m[1], 3)), "fcc": float(round(m[2], 3)),
            "hcp": float(round(m[3], 3)), "peak": float(round(m[4], 2)),
            "ag": "ordered" if m[4] > cut else "disordered",
            "product": classify(m[2], m[3], m[1], **(thresholds or {}))}


# --------------------------------------------------------------------------- driver
def _sibling(name: str):
    """A sibling analysis module, loaded by path under this module's own prefix.

    ``experiments/`` is not a package, so ``from . import acna`` cannot work; when
    ``tests/_es.py`` loaded this module as ``es_agi.analysis.census`` the sibling lands
    at ``es_agi.analysis.<name>`` (the name that helper would give it, so there is one
    copy), and when run as a script at ``_es_analysis.<name>``.
    """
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


def arm_series(dump, es: dict, framework_type: int, cation_type: int) -> np.ndarray:
    """(n, 5) rows of t (ps from the first frame), bcc, fcc, hcp, Ag-Ag peak."""
    lf, acna = lammps_frames, _sibling("acna")
    offs = lf.dump_index(dump)
    s0 = lf.read_frame_at(dump, offs[0])[0]
    s1 = lf.read_frame_at(dump, offs[1])[0]
    dt = (s1 - s0) * float(es["md_timestep_ps"])
    step = max(1, int(round(float(es["stride_ps"]) / dt)))
    rows = []
    for off in offs[::step]:
        fr = lf.read_frame_at(dump, off)
        if not fr:
            continue
        st, cell, types, coords = fr
        f = acna.acna_fractions(cell, coords[types == framework_type])
        p = acna.peak(cell, coords[types == cation_type])
        rows.append(((st - s0) * float(es["md_timestep_ps"]), f["bcc"], f["fcc"],
                     f["hcp"], p))
    return np.asarray(rows, dtype=float)


def bias_before(colvar_path, t_conv: float, kT: float):
    """max(metad.bias) over COLVAR rows with time <= t_conv, in units of kT (1 decimal)."""
    d = colvar.read_colvar(colvar_path)
    t, b = colvar.column(d, "time"), colvar.column(d, "metad.bias")
    pre = b[t <= t_conv]
    return round(float(pre.max()) / kT, 1) if pre.size else None


def arm_record(name: str, chord: str, rows: np.ndarray, es: dict, colvar_path) -> dict:
    """The CSV's row for one arm (plus t_end_ps, e_bcc and the sample count)."""
    t = rows[:, 0]
    thr = dict(es["classify"])
    cut = float(es["agag_ordered_cut"])
    win = float(es["window_ps"])
    conv = first_conversion(t, rows[:, 1], float(es["sustain_ps"]), float(es["bcc_lost"]),
                            int(es["min_sustain_samples"]))
    rec = {"arm": name, "chord": chord, "conv_ps": conv, "bias_kT": None}
    if conv is not None:
        c = product_in_window(rows, (t >= conv) & (t < conv + win), cut, thr)
        rec["bias_kT"] = bias_before(colvar_path, conv, float(es["kT_eV"]))
        rec.update({f"c_{k}": v for k, v in c.items()})
    else:
        rec.update({"c_bcc": None, "c_fcc": None, "c_hcp": None, "c_peak": None,
                    "c_ag": None, "c_product": UNCONVERTED})
    e = product_in_window(rows, t >= t[-1] - win, cut, thr)
    rec.update({f"e_{k}": v for k, v in e.items()})
    rec.update({"t_end_ps": float(t[-1]), "n_samples": int(t.size)})
    return rec


def census(records: list[dict], chords) -> dict:
    """Counts by chord and by product, at first conversion and at the end."""
    def count(key, sub):
        out: dict[str, int] = {}
        for r in sub:
            out[r[key]] = out.get(r[key], 0) + 1
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))
    by_chord = {ch: sum(1 for r in records if r["chord"] == ch) for ch in chords}
    conv = [r for r in records if r["conv_ps"] is not None]
    return {
        "by_chord": by_chord,
        "converted": len(conv),
        "ag_ordered_at_conversion": sum(1 for r in conv if r["c_ag"] == "ordered"),
        "conversion_ps": {"min": min(r["conv_ps"] for r in conv),
                          "median": float(np.median([r["conv_ps"] for r in conv])),
                          "max": max(r["conv_ps"] for r in conv)} if conv else None,
        "bias_kT_at_conversion": {"min": min(r["bias_kT"] for r in conv),
                                  "max": max(r["bias_kT"] for r in conv)} if conv else None,
        "at_conversion": count("c_product", records),
        "at_end": count("e_product", records),
        "at_conversion_by_chord": {ch: count("c_product", [r for r in records
                                                           if r["chord"] == ch])
                                   for ch in chords},
        "at_end_by_chord": {ch: count("e_product", [r for r in records
                                                    if r["chord"] == ch])
                            for ch in chords},
        # mh1_agi_es380_summary.py's tally, the source of the campaign note's
        # "22 sd + 1 hcp-rich": among arms that are NOT pure beta at conversion, those
        # with c_hcp >= 0.5 are "hcp-rich"; the rest of the sd are "sd".
        "at_conversion_summary_split": {
            "pure_beta": sum(1 for r in records if r["c_product"] == "beta"),
            "hcp_rich": sum(1 for r in records if r["c_product"] != "beta"
                            and (r["c_hcp"] or 0) >= 0.5),
            "gamma": sum(1 for r in records if r["c_product"] == "gamma"),
            "sd": sum(1 for r in records if r["c_product"] == "sd"
                      and (r["c_hcp"] or 0) < 0.5),
            "unconverted": sum(1 for r in records if r["conv_ps"] is None),
        },
    }


def _series_in_subprocess(dump, es: dict, framework_type: int, cation_type: int,
                          out: Path) -> np.ndarray:
    """:func:`arm_series` in a fresh interpreter running THIS FILE, via ``--series-of``.

    Not a multiprocessing pool: a pool pickles the worker by its module's dotted name,
    and this module has none that a child can import (experiments/ is not a package;
    tests load it by path). A subprocess runs this file as a script, so it needs no
    dotted name for itself; what it does import is numpy, yaml, its sibling ``acna.py``
    (which imports freud) and the ``entrovamp.es`` readers, which
    tests/test_package_invariants.py keeps free of torch. None of them loads torch, so
    torch -- which the caller may have loaded, and which makes fork() hang -- is never
    loaded in the child.
    """
    import json
    import subprocess
    import sys
    cmd = [sys.executable, str(Path(__file__).resolve()), "--series-of", str(dump),
           str(out), "--es-json", json.dumps(es), "--types", str(framework_type),
           str(cation_type)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{dump}: {res.stderr[-2000:]}")
    return np.load(out)


def select_campaign(cfg: dict, spec: dict, name=None) -> tuple[dict, dict]:
    """``(cfg, spec)`` of one campaign of the census: ``name`` (``--campaign``), else the
    config's ``campaign`` key, else none -- the GNN campaign, ``es.arms`` as written.

    A named campaign is ``system.yaml``'s ``es.campaigns.<name>``: copies are returned
    with ``es.arms`` set to its arms and the config's ``md_run_prefix`` to its prefix;
    every other key (thresholds, stacking, timestep) is the ``es:`` block's, so the two
    campaigns run through the same code. A config whose ``campaign`` or
    ``md_run_prefix`` disagrees with the one asked for is an error.
    """
    import copy
    name = name or cfg.get("campaign")
    if name is None:
        return cfg, spec
    if cfg.get("campaign") not in (None, name):
        raise SystemExit(f"--campaign {name} against a config of campaign "
                         f"{cfg['campaign']!r}")
    camps = spec["es"].get("campaigns") or {}
    if name not in camps:
        raise SystemExit(f"no campaign {name!r} in system.yaml es.campaigns "
                         f"({', '.join(camps) or 'none'})")
    camp = camps[name]
    if cfg.get("md_run_prefix") not in (None, camp["md_run_prefix"]):
        raise SystemExit(f"campaign {name}: the config's md_run_prefix "
                         f"{cfg['md_run_prefix']!r} is not system.yaml's "
                         f"{camp['md_run_prefix']!r}")
    cfg, spec = dict(cfg, campaign=name, md_run_prefix=camp["md_run_prefix"]), \
        copy.deepcopy(spec)
    spec["es"]["arms"] = copy.deepcopy(camp["arms"])
    return cfg, spec


def md_run_name(cfg: dict, arm: str) -> str:
    """The ``md/`` run of an arm: ``<md_system>/<md_run_prefix><arm>`` (es/agi/gnn_halpha_s9)."""
    return f"{cfg['md_system']}/{cfg['md_run_prefix']}{arm}"


def arm_runs(cfg: dict, spec: dict, md_root=None) -> list[tuple]:
    """``(arm, chord, dump, colvar)`` for every arm, in system.yaml's order, read through
    the ``md/`` manifest (:func:`entrovamp.data.md_runs.read_md_run`): the run's one
    dump and its ``colvar`` companion. A missing or dangling link is an error that
    names the run and how to link it."""
    from entrovamp.data.md_runs import find_md_root, read_md_run
    root = Path(md_root) if md_root is not None else find_md_root(Path(__file__))
    out = []
    for chord, arms in spec["es"]["arms"].items():
        for arm in arms:
            run = read_md_run(md_run_name(cfg, arm), md_root=root)
            dumps = run.paths()
            if len(dumps) != 1:
                raise SystemExit(f"{run.label}: the census reads ONE dump per arm, the "
                                 f"manifest lists {len(dumps)}")
            out.append((arm, chord, dumps[0], run.companion("colvar")[0]))
    return out


#: The one-line hint a missing md/ link gets (md/README.md says how to write the map).
LINK_HINT_AGI = ("link them: python md/link_results.py es/agi (md/README.md: write "
                 "md/results_map.yaml first); the paper's runs are not released "
                 "(data/README.md): with the released files only, this step cannot run")


def missing_links(cfg: dict, spec: dict, extra_runs=(), md_root=None) -> list[str]:
    """One line per md/ run this experiment reads that is not fully linked: every arm
    (its dump, colvar and deck) and ``extra_runs`` (``<system>/<run>``: their files and
    companions). Empty when everything is linked."""
    from entrovamp.data.md_runs import (MdRunError, MdRunMissingLink, find_md_root,
                                        read_md_run)
    root = Path(md_root) if md_root is not None else find_md_root(Path(__file__))
    wanted = [(md_run_name(cfg, a), ("colvar", "deck"))
              for arms in spec["es"]["arms"].values() for a in arms]
    wanted += [(r, None) for r in extra_runs]
    out = []
    for name, keys in wanted:
        try:
            run = read_md_run(name, md_root=root)
            run.paths()
            for key in (keys if keys is not None else tuple(run.companions)):
                run.companion(key)
        except MdRunMissingLink as e:
            out.append(f"MISSING {name}: {str(e).split(': ', 1)[-1].split(';')[0]}")
        except MdRunError as e:
            out.append(f"NOT IN THE MANIFEST {name}: {e}")
    return out


def measure(cfg: dict, spec: dict, workers: int = 1, log=print, md_root=None,
            series_in=None):
    """Every arm's record and series, in the system.yaml order, read through ``md/``.

    ``workers`` > 1 measures that many arms at once, each in its own interpreter.
    ``md_root`` is the ``md/`` folder (default: ``$ENTROVAMP_MD``, else the repository's).
    ``series_in`` (arm -> rows, e.g. a ``--series`` npz of an earlier run) skips the
    a-CNA pass: the records are rebuilt from those rows and each run's colvar.
    """
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    es = spec["es"]
    inv = {int(v): int(k) for k, v in spec["type_map"].items()}
    ftype, ctype = inv[int(cfg["framework_z"])], inv[int(cfg["cation_z"])]
    jobs = arm_runs(cfg, spec, md_root)
    with tempfile.TemporaryDirectory() as tmp:
        def one(job):
            arm, _chord, dump, _colvar = job
            if series_in is not None:
                return np.asarray(series_in[arm], dtype=float)
            if workers > 1:
                return _series_in_subprocess(dump, es, ftype, ctype,
                                             Path(tmp) / f"{arm}.npy")
            return arm_series(dump, es, ftype, ctype)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            all_rows = list(pool.map(one, jobs))
    records, series = [], {}
    for (arm, chord, _dump, colvar_path), rows in zip(jobs, all_rows):
        rec = arm_record(arm, chord, rows, es, colvar_path)
        records.append(rec)
        series[arm] = rows
        log(f"  {rec['arm']:15s} conv {str(rec['conv_ps']):>6s} ps  bias "
            f"{str(rec['bias_kT']):>6s} kT | at conv: {rec['c_product']:6s} | end: "
            f"{rec['e_product']}")
    return records, series


def stacking_of(dump, t_conv, t_end: float, stacking_spec: dict) -> dict:
    """``{"t_conv", "t_end", "times", "frame_t", "verdict"}`` of one arm: the stacking
    verdict over the research window (analysis/stacking.py::stacking_record)."""
    rec = _sibling("stacking").stacking_record(dump, t_conv, t_end, stacking_spec)
    return {"t_conv": t_conv, "t_end": t_end, "times": rec["times"],
            "frame_t": [f["t_ps"] for f in rec["frames"]], "verdict": rec["verdict"],
            "mode_tied": rec["mode_tied"]}


def _stacking_in_subprocess(dump, t_conv, t_end: float, stacking_spec: dict,
                            out: Path) -> dict:
    """:func:`stacking_of` in a fresh interpreter running this file (``--stacking-of``),
    for the reason :func:`_series_in_subprocess` gives. PYTHONHASHSEED is fixed so the
    one hash-dependent step of the verdict -- the mode of a TIED unit count, see
    analysis/stacking.py -- prints the same unit on every run; no product depends on it,
    because the verdict flags a tie (``mode_tied``) and products.py refuses a converted
    run whose mode is tied."""
    import json
    import os
    import subprocess
    import sys
    cmd = [sys.executable, str(Path(__file__).resolve()), "--stacking-of", str(dump),
           "none" if t_conv is None else repr(float(t_conv)), repr(float(t_end)), str(out),
           "--es-json", json.dumps(stacking_spec)]
    res = subprocess.run(cmd, capture_output=True, text=True,
                         env={**os.environ, "PYTHONHASHSEED": "0"})
    if res.returncode != 0:
        raise RuntimeError(f"{dump}: {res.stderr[-2000:]}")
    return json.loads(out.read_text())


def measure_stacking(cfg: dict, spec: dict, records: list[dict], workers: int = 1,
                     log=print, md_root=None, cache=None) -> dict:
    """arm -> stacking verdict of every arm (the order of ``records``), each in its own
    interpreter, ``workers`` at a time. Each verdict carries ``mode_tied`` besides the
    research module's keys.

    The window is set by each record's ``conv_ps`` and ``t_end_ps`` (the a-CNA census).
    ``cache`` (a folder): each arm's result is written there as ``<arm>.json`` as soon as
    it is measured, and an existing file whose ``t_conv`` / ``t_end`` match is used
    instead of measuring again -- a scratch convenience for long runs on a busy node;
    delete it after any change to the stacking code or the dumps.
    """
    import json
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    sspec = {"es": {"stacking": spec["es"]["stacking"],
                    "md_timestep_ps": spec["es"]["md_timestep_ps"]}}
    dumps = {arm: dump for arm, _chord, dump, _colvar in arm_runs(cfg, spec, md_root)}
    cache = Path(cache) if cache is not None else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        def one(rec):
            arm, t_conv, t_end = rec["arm"], rec["conv_ps"], rec["t_end_ps"]
            if cache is not None and (cache / f"{arm}.json").is_file():
                got = json.loads((cache / f"{arm}.json").read_text())
                if (got["t_conv"], got["t_end"]) == (t_conv, t_end) and "mode_tied" in got:
                    return got
            out = (cache if cache is not None else Path(tmp)) / f"{arm}.json"
            return _stacking_in_subprocess(dumps[arm], t_conv, t_end, sspec, out)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(one, records))
    out = {}
    for rec, got in zip(records, results):
        # the verdict as the research module writes it, plus the tie flag
        # (analysis/stacking.py::mode_tied) that products.py reads
        v = {**got["verdict"], "mode_tied": got["mode_tied"]}
        out[rec["arm"]] = v
        log(f"  {rec['arm']:15s} stacking {v['call']:22s} unit "
            f"{str(v.get('repeat_unit_seen')):9s} {v.get('frames_agreeing')}")
    return out


def tallies(records: list[dict], cfg: dict, spec: dict) -> dict:
    """The labelled a-CNA tally ``census_acna`` over every arm: the OLDER product
    definition (the I-sublattice a-CNA fractions), not the paper's product by stacking
    sequence."""
    chords = list(spec["es"]["arms"])
    return {"census_acna": {"label": cfg["census_acna_label"],
                            **census(records, chords)}}


def main(argv=None) -> int:
    """-c configs/census.yaml -> expected/agi_es380.json (run from the experiment dir).

    Writes the census keys and keeps ``cv_reference`` (the CV layer) and ``cv_export``
    (written by ``--export-manifest``) as they were.
    """
    import argparse
    import json

    import yaml

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("-c", "--config")
    ap.add_argument("--series-of", nargs=2, metavar=("DUMP", "OUT_NPY"),
                    help=argparse.SUPPRESS)          # one arm's series (measure's workers)
    ap.add_argument("--stacking-of", nargs=4, metavar=("DUMP", "T_CONV", "T_END", "OUT"),
                    help=argparse.SUPPRESS)          # one arm's stacking (measure_stacking)
    ap.add_argument("--stacking-cache", default=None, metavar="DIR",
                    help="keep each arm's stacking result in DIR/<arm>.json as it is "
                         "measured, and reuse one whose window matches (a scratch "
                         "convenience; delete it after changing the code)")
    ap.add_argument("--campaign", default=None, metavar="NAME",
                    help="the campaign of system.yaml es.campaigns to read (default: "
                         "the config's `campaign`, else the GNN campaign, es.arms)")
    ap.add_argument("--es-json", help=argparse.SUPPRESS)
    ap.add_argument("--types", nargs=2, type=int, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=None,
                    help="processes for the arms (default: the config's)")
    ap.add_argument("--export-manifest", default=None,
                    help="also copy the measured q_ref / anchors of this export "
                         "manifest (run/03_export.sh, CPU) into cv_export")
    ap.add_argument("--series", default=None,
                    help="also write every arm's (t, bcc, fcc, hcp, peak) series here (.npz)")
    ap.add_argument("--from-series", default=None, metavar="NPZ",
                    help="rebuild the records from the series of an earlier --series "
                         "run instead of re-measuring the a-CNA (the COLVARs are read)")
    ap.add_argument("--check-links", nargs="*", default=None, metavar="RUN",
                    help="with -c: check that every arm's md/ run (and these extra "
                         "<system>/<run>) is linked, print the missing ones, and exit")
    args = ap.parse_args(argv)
    if args.check_links is not None:
        cfg_path = Path(args.config).resolve()
        cfg = yaml.safe_load(cfg_path.read_text())
        spec = yaml.safe_load((cfg_path.parent / cfg["system"]).read_text())
        cfg, spec = select_campaign(cfg, spec, args.campaign)
        miss = missing_links(cfg, spec, args.check_links)
        n = sum(len(a) for a in spec["es"]["arms"].values()) + len(args.check_links)
        if miss:
            print("\n".join(miss))
            print(f"{len(miss)} of the {n} md/ runs this experiment reads are not linked; "
                  + LINK_HINT_AGI)
            return 1
        print(f"  md/: all {n} runs this experiment reads are linked")
        return 0
    if args.series_of:
        np.save(args.series_of[1], arm_series(args.series_of[0], json.loads(args.es_json),
                                              *args.types))
        return 0
    if args.stacking_of:
        dump, t_conv, t_end, out = args.stacking_of
        got = stacking_of(dump, None if t_conv == "none" else float(t_conv), float(t_end),
                          json.loads(args.es_json))
        Path(out).write_text(json.dumps(got, default=float))
        return 0
    if not args.config:
        ap.error("-c/--config is required")

    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    spec = yaml.safe_load((cfg_path.parent / cfg["system"]).read_text())
    cfg, spec = select_campaign(cfg, spec, args.campaign)
    exp_dir = Path.cwd()
    workers = args.workers or int(cfg.get("workers", 1))
    n = sum(len(a) for a in spec["es"]["arms"].values())
    series_in = dict(np.load(args.from_series)) if args.from_series else None
    print(f"{'rebuilding' if series_in else 'measuring'} {n} arms, md/ runs "
          f"{md_run_name(cfg, '<arm>')} ({workers} workers)")
    from entrovamp.data.md_runs import MdRunError, MdRunMissingLink
    try:
        records, series = measure(cfg, spec, workers=workers, series_in=series_in)
        print(f"stacking of {n} arms (analysis/stacking.py, the research window)")
        stacking = measure_stacking(cfg, spec, records, workers=workers,
                                    cache=args.stacking_cache)
    except MdRunMissingLink as e:
        raise SystemExit(f"census: {str(e).split(';')[0]}; {LINK_HINT_AGI}") from None
    except MdRunError as e:
        raise SystemExit(f"census: {e}") from None
    if args.series:
        np.savez(args.series, **{k: v for k, v in series.items()})

    out = exp_dir / cfg["out"]
    old = json.loads(out.read_text()) if out.is_file() else {}
    cv_export = old.get("cv_export")
    if args.export_manifest:
        m = json.loads(Path(args.export_manifest).read_text())
        if m.get("device") != "cpu":
            raise SystemExit("the committed cv_export is measured on CPU; this manifest "
                             f"says device {m.get('device')!r}")
        cv_export = {"device": m["device"], "torch": m["torch"], "split": m["split"],
                     "q_ref_measured": {ph: {k: v for k, v in q.items()}
                                        for ph, q in m["q_ref"].items()},
                     "anchors": m["anchors"],
                     "eps": {ph: v["eps"] for ph, v in m["models"].items()},
                     "ceiling": {ph: v["ceiling"] for ph, v in m["models"].items()},
                     "ref_states": {ph: v["ref_states"] for ph, v in m["models"].items()},
                     "q_ref_baked": {ph: v["q_ref_baked"] for ph, v in m["models"].items()}}
    pb = _sibling("products").blocks(
        spec["es"]["arms"], {r["arm"]: r["conv_ps"] for r in records}, stacking,
        {r["arm"]: r["c_product"] for r in records})
    tal = tallies(records, cfg, spec)
    acna_all = tal["census_acna"]
    tal["census_acna"] = {"label": acna_all.pop("label"),
                          "definitions_differ_on": pb["definitions_differ_on"], **acna_all}
    doc = record(cfg, old, cv_export, pb, tal, records)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out.relative_to(exp_dir)}")
    return 0


#: The GNN record's ``_written_by`` (configs/census.yaml); a campaign config may state
#: its own as ``written_by``.
WRITTEN_BY_GNN = ("analysis/census.py -c configs/census.yaml; cv_reference and cv_export: "
                  "the CV check and the export of the released checkpoint")

def record(cfg: dict, old: dict, cv_export, pb: dict, tal: dict, records: list) -> dict:
    """The expected/ record of one campaign, its keys in the order of the GNN record
    (expected/agi_es380.json, which this writes byte for byte as before).

    A config with ``cv_record`` (the latent campaign: its CVs are recorded elsewhere)
    gets that pointer in place of ``cv_reference`` / ``cv_export``; ``units`` in the
    config replace entries of :data:`UNITS`; ``campaign`` is written when a campaign is
    named.
    """
    doc = {"_source": cfg["provenance"],
           "_written_by": cfg.get("written_by", WRITTEN_BY_GNN)}
    if cfg.get("campaign"):
        doc["campaign"] = cfg["campaign"]
    doc["units"] = {**UNITS, **(cfg.get("units") or {})}
    doc["conventions"] = cfg["conventions"]
    if cfg.get("cv_record"):
        doc["cv_record"] = cfg["cv_record"]
    else:
        doc["cv_reference"] = old.get("cv_reference") or {}
        doc["cv_export"] = cv_export
    doc.update({"products_by_cv": pb["products_by_cv"], "runs_by_cv": pb["runs_by_cv"],
                "products": pb["products"], "stacking": pb["stacking"], **tal,
                "arms": {r["arm"]: {k: r[k] for k in r if k != "arm"} for r in records}})
    doc.update({"published": cfg["published"],
                "tolerance": cfg["tolerance"]})
    return doc


#: The ``units`` block of a record. ``unit``'s text here is the GNN record's as it was
#: first written; its "the name the paper prints" is not a manuscript source -- the
#: manuscript prints no unit string -- so configs/census.yaml replaces the entry
#: (``units:``), and no record carries this default.
UNITS = {
    "product": ("the paper's class of a run: sd (stacking-disordered), beta, gamma or "
                "none (no conversion), from the stacking unit at first conversion "
                "(conventions.product)"),
    "unit": ("the h/c repeat unit of the stacking (repeat_unit_seen), rotation-only "
             "canonical as the research records print it; unit_class: the same unit "
             "read in either direction, the name the paper prints"),
    "h_fraction": "fraction of h layers in the unit",
    "frames_agreeing": "frames whose unit is the mode / frames with an axis",
    "time": "ps from each arm's first dump frame (biased step 0)",
    "fractions": "I-sublattice a-CNA, mean over the window, 3 decimals",
    "peak": "Ag-Ag g(r) first peak, A, 2 decimals",
    "bias_kT": "max metad.bias up to the conversion / kT_eV, 1 decimal",
    "c_product": ("class (no unit) from the I-sublattice common-neighbour (a-CNA) "
                  "fractions at first conversion: the older product definition; the "
                  "paper's product is `products`, from the stacking sequence"),
    "e_product": ("class (no unit) from the I-sublattice common-neighbour (a-CNA) "
                  "fractions at the end of the run: the older product definition; the "
                  "paper's product is `products`, from the stacking sequence"),
    "cv": "nats"}


if __name__ == "__main__":
    raise SystemExit(main())
