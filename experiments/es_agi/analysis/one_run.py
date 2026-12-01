"""The census's first conversion, stacking and product of ONE run folder (run/07_md.sh's).

Every rule is analysis/census.py's and analysis/products.py's, with system.yaml's thresholds;
what a single run can lack (a torn frame, no conversion, an incomplete window) is said in words."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: The file names run/07_md.sh's folder holds (run/md/es_agi.in, the deck's FILE=COLVAR).
DEFAULT_DUMP = "traj.lammpstrj"
DEFAULT_COLVAR = "COLVAR"


def _census():
    """analysis/census.py, loaded by path as its siblings are."""
    import importlib.util
    name = "_es_analysis.census"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "census.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _fmt(x) -> str:
    """A number as printed: 90.0 -> 90, 106.25 -> 106.25."""
    return "n/a" if x is None else f"{float(x):g}"


def dump_state(dump) -> dict:
    """Whole frames of a dump, and ``tail_bytes`` after the last of them (a torn frame)."""
    from entrovamp.es import lammps_frames as lf
    offs = lf.dump_index(dump)
    if len(offs) < 2:
        raise SystemExit(f"one_run: {Path(dump).name} has {len(offs)} whole frame(s); "
                         "the analysis needs at least two")
    first = lf.read_frame_at(dump, offs[0])
    last = lf.read_frame_at(dump, offs[-1])
    natoms = int(last[2].size)
    with open(dump, "rb") as fh:
        fh.seek(offs[-1])
        for _ in range(9 + natoms):           # 9 header lines, then one line per atom
            fh.readline()
        end = fh.tell()
        fh.seek(0, 2)
        size = fh.tell()
    return {"whole_frames": len(offs), "first_step": int(first[0]),
            "last_whole_step": int(last[0]), "tail_bytes": int(size - end)}


def _colvar_whole_lines(colvar, tmp: Path):
    """``(path, dropped_bytes)``: the COLVAR, or a copy without its incomplete last line."""
    data = Path(colvar).read_bytes()
    if not data or data.endswith(b"\n"):
        return Path(colvar), 0
    cut = data.rfind(b"\n") + 1
    out = tmp / "COLVAR.whole_lines"
    out.write_bytes(data[:cut])
    return out, len(data) - cut


def run_files(run_dir: Path, dump=None, colvar=None):
    """``(launch, dump, colvar, names_from)`` of a run folder."""
    launch = {}
    if (run_dir / "launch.json").is_file():
        launch = json.loads((run_dir / "launch.json").read_text())
    named = "dump" in launch or "colvar" in launch
    d = Path(dump) if dump else run_dir / launch.get("dump", DEFAULT_DUMP)
    c = Path(colvar) if colvar else run_dir / launch.get("colvar", DEFAULT_COLVAR)
    src = ("launch.json" if named else
           "run/07_md.sh's names (traj.lammpstrj, COLVAR)" +
           ("; launch.json names none" if launch else "; no launch.json"))
    if dump or colvar:
        src = "given on the command line" + ("" if dump and colvar else f"; else {src}")
    for what, p, flag in (("dump", d, "--dump"), ("COLVAR", c, "--colvar")):
        if not p.is_file():
            raise SystemExit(f"one_run: no {what} {p.name} in {run_dir.name}/ ({src}); the "
                             f"first conversion needs the dump and the bias at conversion "
                             f"the COLVAR: pass {flag} PATH")
    return launch, d, c, src


def analyse(run_dir, config=None, dump=None, colvar=None) -> dict:
    """The one-run record of ``run_dir``."""
    return _analyse(run_dir, config, dump, colvar)[0]


def _analyse(run_dir, config=None, dump=None, colvar=None) -> tuple[dict, dict]:
    """The one-run record, and what the page needs besides it (the census rows, files, spec)."""
    import yaml
    cen = _census()
    prod = cen._sibling("products")
    run_dir = Path(run_dir)
    cfg_path = Path(config) if config else HERE.parent / "configs" / "census.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    spec = yaml.safe_load((cfg_path.parent / cfg["system"]).read_text())
    cfg, spec = cen.select_campaign(cfg, spec)
    es = spec["es"]
    launch, dump_p, colvar_p, names_from = run_files(run_dir, dump, colvar)
    name = launch.get("arm") or run_dir.name.removeprefix(es.get("arm_prefix", ""))
    chord = next((cv for cv, arms in es["arms"].items() if name in arms), None)
    inv = {int(v): int(k) for k, v in spec["type_map"].items()}
    ftype, ctype = inv[int(cfg["framework_z"])], inv[int(cfg["cation_z"])]
    with tempfile.TemporaryDirectory() as tmp:
        # the COLVAR first, so an unreadable one is refused before the a-CNA pass
        colvar_read, cv_dropped = _colvar_whole_lines(colvar_p, Path(tmp))
        try:
            fields = list(cen.colvar.read_colvar(colvar_read))
        except ValueError as e:
            raise SystemExit(f"one_run: COLVAR {colvar_p.name} of {run_dir.name}/ cannot be "
                             f"read ({str(e).replace(str(colvar_read), colvar_p.name)}); "
                             "the census reads its "
                             "columns time and metad.bias: pass --colvar PATH") from None
        missing = [f for f in ("time", "metad.bias") if f not in fields]
        if missing:
            raise SystemExit(f"one_run: COLVAR {colvar_p.name} of {run_dir.name}/ has no "
                             f"{' / '.join(missing)} (its fields: {' '.join(fields)}); the "
                             "census reads the columns time and metad.bias: pass --colvar "
                             "PATH")
        dstate = dump_state(dump_p)
        dt_ps = float(es["md_timestep_ps"])
        last_t = (dstate["last_whole_step"] - dstate["first_step"]) * dt_ps
        statements = []
        if dstate["tail_bytes"]:
            statements.append(
                f"the dump's last frame is torn ({dstate['tail_bytes']} bytes after the "
                f"last whole frame: the engine still writing, or a killed job); read up to "
                f"its last whole frame, step {dstate['last_whole_step']} "
                f"({_fmt(round(last_t, 6))} ps)")
        if cv_dropped:
            statements.append(f"the COLVAR's last line is incomplete ({cv_dropped} bytes); "
                              "read up to its last whole line")
        rows = cen.arm_series(dump_p, es, ftype, ctype)
        rec = cen.arm_record(name, chord, rows, es, colvar_read)
        conv, t_end = rec["conv_ps"], rec["t_end_ps"]
        st = es["stacking"]
        sspec = {"es": {"stacking": st, "md_timestep_ps": es["md_timestep_ps"]}}
        complete = conv is None or conv + float(st["window_end_ps"]) <= t_end - 1.0
        verdict = window = None
        if conv is None and t_end < float(st["unconverted_window_ps"]):
            statements.append(
                f"the run is shorter than the {_fmt(st['unconverted_window_ps'])} ps the "
                "census reads an unconverted run's stacking over: no stacking is read")
        else:
            # an incomplete window asks for the full one; frames past the end are skipped
            t_arg = t_end if complete else conv + float(st["window_end_ps"]) + 1.0
            got = cen._stacking_in_subprocess(dump_p, conv, t_arg, sspec,
                                              Path(tmp) / "stacking.json")
            verdict = {**got["verdict"], "mode_tied": got["mode_tied"]}
            window = {"times_ps": got["times"], "frames_read_ps": got["frame_t"]}
    if conv is None:
        product_class = "none"
        product = f"none within {_fmt(t_end)} ps"
        statements.append(f"the run never converts within the {_fmt(t_end)} ps analysed "
                          "(no conversion IN THIS LENGTH; a longer run may convert)")
    elif not complete:
        product_class = None
        product = "undetermined (window incomplete)"
        held = window["frames_read_ps"]
        statements.append(
            f"the run ends {_fmt(round(t_end - conv, 6))} ps after its first conversion, "
            f"less than the {_fmt(st['window_end_ps'])} ps the product window needs "
            f"(+1 ps margin): of the window's times "
            f"{', '.join(_fmt(t) for t in window['times_ps'])} ps the dump holds "
            f"{', '.join(_fmt(t) for t in held) or 'none'}; the verdict below is over "
            "those frames only, for information, and decides nothing")
    else:
        try:
            product_class = prod.product_class(conv, verdict)
            product = product_class
        except ValueError as e:
            product_class = None
            product = f"undetermined ({e})"
    ctx = {"rows": rows, "dump": dump_p, "colvar": colvar_p, "spec": spec,
           "types": (ftype, ctype)}
    return {
        "run": name, "chord": chord, "folder": run_dir.name,
        "files": {"dump": dump_p.name, "colvar": colvar_p.name, "names_from": names_from},
        "config": cfg_path.name,
        "dump": {**dstate, "last_whole_t_ps": round(last_t, 6),
                 "torn_last_frame": bool(dstate["tail_bytes"])},
        "colvar_incomplete_last_line_bytes": cv_dropped,
        "length_analysed_ps": t_end,
        "first_conversion_ps": conv,
        "bias_kT_at_conversion": rec["bias_kT"],
        "window_complete": complete,
        "stacking_window": window,
        "stacking": prod.stacking_entry(verdict) if verdict else None,
        "stacking_mode_tied": verdict["mode_tied"] if verdict else None,
        "product": product,
        "product_class": product_class,
        "statements": statements,
        "row": {k: v for k, v in rec.items() if k != "arm"},
    }, ctx


def lines(r: dict) -> list[str]:
    """The printed account of :func:`analyse`'s record."""
    d = r["dump"]
    out = [f"run {r['run']} ({r['chord'] or 'CV not in system.yaml es.arms'}), folder "
           f"{r['folder']}/: dump {r['files']['dump']}, COLVAR {r['files']['colvar']} "
           f"({r['files']['names_from']})",
           f"dump: {d['whole_frames']} whole frames, steps {d['first_step']}-"
           f"{d['last_whole_step']} ({_fmt(d['last_whole_t_ps'])} ps)"
           + (f"; last frame torn, {d['tail_bytes']} bytes ignored"
              if d["torn_last_frame"] else ""),
           f"length analysed: {_fmt(r['length_analysed_ps'])} ps (last a-CNA sample; "
           f"{r['row']['n_samples']} samples)"]
    if r["first_conversion_ps"] is None:
        out.append(f"first conversion: none within {_fmt(r['length_analysed_ps'])} ps")
    else:
        out.append(f"first conversion: {_fmt(r['first_conversion_ps'])} ps")
        out.append(f"bias at conversion: {_fmt(r['bias_kT_at_conversion'])} kT")
        out.append(f"a-CNA class at conversion (older definition, not the product): "
                   f"{r['row']['c_product']}")
    if r["stacking_window"]:
        s = r["stacking"]
        out.append("stacking window: times "
                   + " ".join(_fmt(t) for t in r["stacking_window"]["times_ps"])
                   + " ps; frames read at "
                   + " ".join(_fmt(t) for t in r["stacking_window"]["frames_read_ps"]) + " ps")
        out.append(f"stacking: call {s['call']}, unit {s['unit']} (class {s['unit_class']}, "
                   f"{s['ramsdell']}), {s['frames_agreeing']} frames agree"
                   + (", mode TIED" if r["stacking_mode_tied"] else ""))
    out.append(f"product: {r['product']}")
    out += [f"note: {s}" for s in r["statements"]]
    return out


def comparison(r: dict, campaign_json: Path, chord: str) -> dict:
    """Run ``r`` among the paper's runs of ``chord``: their first conversions and products."""
    import numpy as np
    doc = json.loads(campaign_json.read_text())
    arms = [a for a, row in doc["arms"].items() if row["chord"] == chord]
    conv = [doc["arms"][a]["conv_ps"] for a in arms
            if doc["arms"][a]["conv_ps"] is not None]
    by_class: dict[str, int] = {}
    for a in arms:
        by_class[doc["products"][a]] = by_class.get(doc["products"][a], 0) + 1
    c = r["first_conversion_ps"]
    out = {"campaign_record": f"expected/{campaign_json.name}", "chord": chord,
           "runs": len(arms), "converted": len(conv),
           "first_conversion_ps": {"min": min(conv), "median": float(np.median(conv)),
                                   "max": max(conv)} if conv else None,
           "products": dict(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0]))),
           "this_run_first_conversion_ps": c,
           "this_run_product": r["product"]}
    if c is not None and conv:
        out["archived_runs_converting_earlier"] = sum(1 for x in conv if x < c)
        out["archived_runs_converting_at_the_same_sample"] = sum(1 for x in conv if x == c)
        out["archived_runs_converting_later"] = sum(1 for x in conv if x > c)
    if r["product_class"] is not None:
        out["archived_runs_with_this_product"] = by_class.get(r["product_class"], 0)
    return out


def own_record(r: dict, rec_cfg: dict, exp_dir: Path, launch: dict) -> dict:
    """The committed record of a run of the repository's own steps (no path in it)."""
    eng = launch.get("engine", {})
    inputs = launch.get("inputs", {})
    ran = {"repository_commit": launch.get("repository_commit"),
           "repository_has_uncommitted_changes":
               launch.get("repository_has_uncommitted_changes"),
           "arm": launch.get("arm"), "family": launch.get("family"),
           "seed": launch.get("seed"), "velocity_seed": launch.get("velocity_seed"),
           "temperature_K": launch.get("temperature_K"), "nthermo": launch.get("nthermo"),
           "nsteps_asked": launch.get("nsteps"), "dumpstride": launch.get("dumpstride"),
           "dry_run": launch.get("dry_run"),
           "engine_sha256": eng.get("sha256"),
           "engine_python_version": (launch.get("engine_python") or {}).get("version"),
           "env_setup_sha256": (launch.get("env_setup") or {}).get("sha256"),
           "potential_name": (inputs.get("model") or {}).get("name"),
           "potential_sha256": launch.get("potential_sha256"),
           "potential_is_campaigns": launch.get("potential_is_campaigns"),
           "launch_code_sha256": launch.get("launch_code_sha256"),
           "inputs_sha256": {k: v.get("sha256") for k, v in inputs.items()}}
    d = r["dump"]
    steps_done = d["last_whole_step"] - d["first_step"]
    length = {"nsteps_asked": launch.get("nsteps"),
              "last_whole_frame_step": d["last_whole_step"],
              "last_whole_frame_ps": d["last_whole_t_ps"],
              "length_analysed_ps": r["length_analysed_ps"],
              "dump_ended_in_a_torn_frame": d["torn_last_frame"],
              "why_not_the_asked_length": (
                  rec_cfg["why_shorter"] if launch.get("nsteps") and
                  steps_done < int(launch["nsteps"]) else None)}
    return {"_written_by": rec_cfg["written_by"],
            "_what": rec_cfg["what"],
            "steps_run": rec_cfg["steps_run"],
            "steps_not_run": rec_cfg.get("steps_not_run"),
            "launch_json": ran,
            "frozen_copy": rec_cfg["frozen_copy"],
            "length": length,
            "first_conversion_note": rec_cfg.get("first_conversion_note"),
            "analysis": r,
            "comparison_with_the_campaign": comparison(
                r, exp_dir / rec_cfg["campaign_record"], rec_cfg["chord"]),
            "what_the_comparison_can_show": rec_cfg["what_the_comparison_can_show"]}


def default_checkpoint() -> Path:
    """The joint checkpoint configs/export.yaml names, in its run folder."""
    import yaml

    from entrovamp.paths import resolve_run
    cfg = yaml.safe_load((HERE.parent / "configs" / "export.yaml").read_text())
    return resolve_run(cfg["run"]) / "models" / cfg["checkpoint"]


def plot_path(arg: str, run: str) -> Path:
    """``--plot``'s file: as given, or ``diagnosis_<run>.png`` in a given (or the current) folder."""
    p = Path(arg) if arg else Path.cwd()
    if not arg or arg.endswith(("/", "\\")) or p.is_dir():
        return p / f"diagnosis_{run}.png"
    return p


def plot(r: dict, ctx: dict, run_dir: Path, out: Path, checkpoint=None, log=print) -> Path:
    """The diagnosis page of the analysed run ``r`` (analysis/diagnosis_page.py) into ``out``."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise SystemExit("one_run: --plot needs matplotlib (pip install matplotlib); the "
                         "analysis itself runs without it") from None
    dg = _census()._sibling("diagnosis")
    page = _census()._sibling("diagnosis_page")
    comp = camp = None
    if r["chord"] is not None:
        rec = HERE.parent / "expected" / "agi_es380.json"
        comp = comparison(r, rec, r["chord"])
        doc = json.loads(rec.read_text())
        camp = {a: (row["conv_ps"], doc["products"][a]) for a, row in doc["arms"].items()
                if row["chord"] == r["chord"]}
    ck = Path(checkpoint) if checkpoint else default_checkpoint()
    with tempfile.TemporaryDirectory() as tmp:
        colvar_read, _ = _colvar_whole_lines(ctx["colvar"], Path(tmp))
        d = dg.collect(run_dir, r, ctx["rows"], ctx["dump"], colvar_read, ctx["spec"],
                       ctx["types"], checkpoint=ck, comparison=comp, log=log)
    d["campaign"] = camp
    return page.draw(d, out)


def main(argv=None) -> int:
    import argparse

    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", metavar="DIR", help="the run folder (07_md.sh's)")
    ap.add_argument("-c", "--config", default=None,
                    help="the census config whose system.yaml thresholds apply "
                         "(default configs/census.yaml)")
    ap.add_argument("--dump", default=None, help="the dump, if not DIR's usual name")
    ap.add_argument("--colvar", default=None, help="the COLVAR, if not DIR's usual name")
    ap.add_argument("--out", default=None, help="also write the record as JSON here")
    ap.add_argument("--plot", nargs="?", const="", default=None, metavar="OUT",
                    help="also draw the diagnosis page: OUT.png / .pdf, or a folder "
                         "(diagnosis_<run>.png in it; default the current folder)")
    ap.add_argument("--checkpoint", default=None, metavar="CKPT",
                    help="the joint checkpoint for the page's classifier panel "
                         "(default: configs/export.yaml's, in checkpoints/)")
    ap.add_argument("--record", default=None, metavar="YAML",
                    help="write the repository's own-run record that this config "
                         "describes (its `out`, relative to the experiment folder)")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"one_run: {run_dir} is not a folder")
    r, ctx = _analyse(run_dir, args.config, args.dump, args.colvar)
    print("\n".join(lines(r)))
    if args.plot is not None:
        out = plot(r, ctx, run_dir, plot_path(args.plot, r["run"]), args.checkpoint)
        print(f"wrote {out.name}")
    doc, out = r, (Path(args.out) if args.out else None)
    if args.record:
        rec_cfg = yaml.safe_load(Path(args.record).read_text())
        exp_dir = HERE.parent
        launch, *_ = run_files(run_dir, args.dump, args.colvar)
        doc = own_record(r, rec_cfg, exp_dir, launch)
        out = exp_dir / rec_cfg["out"]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
