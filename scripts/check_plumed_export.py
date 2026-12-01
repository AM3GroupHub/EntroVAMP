#!/usr/bin/env python
"""Does an exported CV load in a PLUMED build? Run this and find out.

Run under the PLUMED environment's interpreter (torch, numpy, metatomic; not lightning),
with this package on PYTHONPATH:

    $PLUMED_ENV/bin/python scripts/check_plumed_export.py \
        --checkpoint  /path/to/best.ckpt --symbol Ag --n-states 4 \
        --structure   /path/to/frame.npz \
        --out-dir     /path/to/scratch \
        --plumed      /path/to/plumed \
        --frames 3 --device cpu

The CV (``--checkpoint``, ``--torchscript``, or several ``--cv LABEL=PATH``) is evaluated
here, wrapped with ``export_metatomic``, reloaded, and driven through ``plumed driver`` by
one METATOMIC deck. `--structure` is an .npz with `positions` (N, 3) in Angstrom, `cell`
(3, 3) and `numbers` (N,), each element contiguous; frames 1..N-1 add Gaussian noise
(sigma 0.05 A, `--seed`). On CPU the driver must agree exactly (the trajectory is written
with repr, the COLVAR with %.17e). ``--config YAML`` gives any long option as a key (the
command line wins). ``--expect`` / ``--record`` compare or write the frame-0 CV in a
committed JSON; ``--compare-metatomic`` holds a second exported model to this CV;
``--deck-metatomic`` drives an already-exported file through the deck.

Exit status is 0 only if every step it attempted passed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

OUTPUT = "features"       # the output name PLUMED's METATOMIC action requests
# driver gate on CUDA (exact on CPU): the forward is non-deterministic at ~1 ulp there
# (docs/env_es.md); 1e-12 is ~5000 ulp at h ~ 1
CUDA_DRIVER_TOL = 1e-12


def _species_ranges(numbers: np.ndarray) -> tuple[dict[str, str], list[int]]:
    """Contiguous same-element runs -> METATOMIC SPECIESn ranges (1-based); a
    non-contiguous ordering is refused, as it would parse and silently mis-map."""
    bounds = [0] + [i for i in range(1, len(numbers)) if numbers[i] != numbers[i - 1]]
    bounds.append(len(numbers))
    runs = [(int(numbers[a]), a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    seen = [z for z, _, _ in runs]
    if len(set(seen)) != len(seen):
        raise SystemExit(f"--structure atoms are not element-contiguous: runs {seen}")
    species = {f"SPECIES{i + 1}": f"{a + 1}-{b}" for i, (_, a, b) in enumerate(runs)}
    return species, seen


def lookup(data: dict, dotted: str):
    """``data["a"]["b"]`` for ``dotted = "a.b"``; KeyError naming the missing part."""
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"{dotted!r}: no {part!r} in the reference")
        node = node[part]
    return node


def compare_expected(got: float, expect_path, key: str, tol: float) -> tuple[bool, str]:
    """``(ok, detail)``: is ``got`` within ``tol`` of the reference at ``key``? A missing
    file, key or value fails."""
    path = Path(expect_path)
    if not path.is_file():
        return False, f"no reference file {path}"
    try:
        want = lookup(json.loads(path.read_text()), key)
    except KeyError as exc:
        return False, f"{exc}; run with --record to write it"
    if want is None:
        return False, f"{key} is null in {path}; run with --record to write it"
    diff = abs(float(got) - float(want))
    return diff <= tol, (f"frame 0 = {got!r}, reference {float(want)!r}, "
                         f"|diff| {diff:.3e} (tol {tol:g})")


def record_expected(got: float, expect_path, key: str) -> None:
    """Write ``got`` at ``key`` in ``expect_path`` (created if absent), keeping every
    other key as it was."""
    path = Path(expect_path)
    data = json.loads(path.read_text()) if path.is_file() else {}
    node = data
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = float(got)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


#: Options that may be given several times (``LABEL=PATH``); a config gives them as a
#: ``{LABEL: PATH}`` mapping, or (``compare_metatomic`` only) one bare path.
REPEATABLE = ("cv", "compare_metatomic", "deck_metatomic")


def _config_defaults(ap: argparse.ArgumentParser, argv: list[str] | None) -> dict:
    """Load ``--config``'s keys as argparse defaults, so the command line wins; the
    repeatable options are returned instead (argparse would append to them)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    if not known.config:
        return {}
    import yaml
    cfg = yaml.safe_load(Path(known.config).read_text()) or {}
    dests = {a.dest for a in ap._actions}
    unknown = sorted(set(cfg) - dests)
    if unknown:
        raise SystemExit(f"{known.config}: unknown key(s) {unknown}")
    lists = {}
    for key in REPEATABLE:
        val = cfg.pop(key, None)
        if isinstance(val, dict):
            lists[key] = [f"{k}={os.path.expandvars(str(v))}" for k, v in val.items()]
        elif isinstance(val, str):
            lists[key] = [os.path.expandvars(val)]
        elif val is not None:
            raise SystemExit(f"{known.config}: {key} must be a mapping or a path")
    ap.set_defaults(**{k: os.path.expandvars(v) if isinstance(v, str) else v
                       for k, v in cfg.items()})
    return lists


def _labelled(items: list[str] | None, what: str) -> dict[str, str]:
    """``["a=x", "b=y"]`` -> ``{"a": "x", "b": "y"}``, refusing a missing or repeated label."""
    out: dict[str, str] = {}
    for item in items or []:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--{what} expects LABEL=PATH, got {item!r}")
        if label in out:
            raise SystemExit(f"--{what}: label {label!r} given twice")
        out[label] = path
    return out


def _report(step: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {step}{': ' + detail if detail else ''}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML whose keys are this script's long options")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", help="Lightning checkpoint to build the CV from")
    src.add_argument("--torchscript", help="a .pt already scripted elsewhere")
    src.add_argument("--cv", action="append", metavar="LABEL=PATH",
                     help="a scripted CV under a PLUMED label; repeat for several, "
                          "all driven by ONE deck (one COLVAR column each)")
    ap.add_argument("--symbol", help="element whose states the CV reads (--checkpoint)")
    ap.add_argument("--n-states", type=int, help="K (--checkpoint)")
    ap.add_argument("--structure", help=".npz: positions, cell, numbers (required)")
    ap.add_argument("--out-dir", help="scratch directory for the deck and COLVAR (required)")
    ap.add_argument("--plumed", help="a plumed binary; runs `plumed driver` if given")
    ap.add_argument("--interaction-range", type=float, default=None,
                    help="graph cutoff in Angstrom (--torchscript has no attribute "
                         "to read it off)")
    ap.add_argument("--frames", type=int, default=1,
                    help="frames driven with --plumed: frame 0 is --structure as "
                         "given, frames 1..N-1 add Gaussian noise (sigma=0.05 A) "
                         "to the positions, seeded by --seed (default: 1, i.e. "
                         "just the given structure)")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed for the --frames>1 position perturbation")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="DEVICE= written into the METATOMIC deck, i.e. what "
                         "libtorch device the plumed binary evaluates the model "
                         "on (default: cpu). Production ES decks use cuda.")
    ap.add_argument("--driver-tol", type=float, default=None,
                    help="|driver - this interpreter| allowed per frame (default: 0, "
                         f"i.e. exact, for --device cpu; {CUDA_DRIVER_TOL:g} for cuda)")
    ap.add_argument("--expect", help="JSON holding the frame-0 reference")
    ap.add_argument("--expect-key", help="dotted key of the reference in --expect "
                                         "({label} is replaced by each --cv label)")
    ap.add_argument("--expect-python-key",
                    help="dotted key of THIS INTERPRETER's frame-0 CV in --expect "
                         "(compared, or recorded, beside the driver's)")
    ap.add_argument("--expect-tol", type=float, default=0.0,
                    help="|driver frame 0 - reference| allowed (default 0)")
    ap.add_argument("--record", action="store_true",
                    help="write the driver's frame-0 CV into --expect at --expect-key "
                         "instead of comparing")
    ap.add_argument("--compare-metatomic", action="append", metavar="[LABEL=]PATH",
                    help="a second exported metatomic model to evaluate on the same "
                         "frames against this interpreter's CV (LABEL=PATH per --cv)")
    ap.add_argument("--compare-tol", type=float, default=1e-12,
                    help="|second model - this CV| allowed on every frame")
    ap.add_argument("--deck-metatomic", action="append", metavar="[LABEL=]PATH",
                    help="an already-exported metatomic file the deck loads in place of "
                         "this run's envelope (LABEL=PATH per --cv); it is reloaded and "
                         "held to this interpreter's CV within --compare-tol")
    lists = _config_defaults(ap, argv)
    args = ap.parse_args(argv)
    for key, val in lists.items():
        if getattr(args, key) is None:
            setattr(args, key, val)
    if args.cv and (args.checkpoint or args.torchscript):
        ap.error("--cv replaces --checkpoint / --torchscript; give one or the other")
    if not (args.checkpoint or args.torchscript or args.cv):
        ap.error("one of --checkpoint / --torchscript / --cv is required")
    if not (args.structure and args.out_dir):
        ap.error("--structure and --out-dir are required")
    if (args.expect or args.record) and not (args.expect and args.expect_key):
        ap.error("--expect and --expect-key go together (and --record needs both)")
    if (args.expect or args.record) and not args.plumed:
        ap.error("--expect / --record read the plumed driver's COLVAR: give --plumed")
    if args.frames < 1:
        raise SystemExit(f"--frames must be >= 1, got {args.frames}")
    multi = bool(args.cv)
    cv_paths = _labelled(args.cv, "cv") if multi else {}
    if multi:
        compare = _labelled(args.compare_metatomic, "compare-metatomic")
        extra = sorted(set(compare) - set(cv_paths))
        if extra:
            raise SystemExit(f"--compare-metatomic labels {extra} name no --cv")
        deck_files = _labelled(args.deck_metatomic, "deck-metatomic")
        if deck_files and set(deck_files) != set(cv_paths):
            raise SystemExit(f"--deck-metatomic labels {sorted(deck_files)} must be the "
                             f"--cv labels {sorted(cv_paths)}: one deck loads every CV")
        for key in ("expect_key", "expect_python_key"):
            val = getattr(args, key)
            if val and "{label}" not in val and len(cv_paths) > 1:
                raise SystemExit(f"--{key.replace('_', '-')} needs a {{label}} "
                                 f"placeholder with several --cv")
    else:
        for key in ("compare_metatomic", "deck_metatomic"):
            if getattr(args, key) and len(getattr(args, key)) > 1:
                raise SystemExit(f"one --{key.replace('_', '-')} without --cv")
        compare = {"s": args.compare_metatomic[0]} if args.compare_metatomic else {}
        deck_files = {"s": args.deck_metatomic[0]} if args.deck_metatomic else {}

    # every input file checked before anything is written
    inputs = {"--structure": args.structure, "--checkpoint": args.checkpoint,
              "--torchscript": args.torchscript,
              **{f"--cv {k}": v for k, v in cv_paths.items()},
              **{f"--compare-metatomic {k}": v for k, v in compare.items()},
              **{f"--deck-metatomic {k}": v for k, v in deck_files.items()}}
    absent = [f"{opt} {p}" for opt, p in inputs.items() if p and not Path(p).is_file()]
    if absent:
        raise SystemExit("check_plumed_export: not found: " + "; ".join(absent))

    # absolute: the driver runs with cwd=out_dir
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.structure)
    positions = torch.tensor(data["positions"], dtype=torch.float64)
    cell = torch.tensor(data["cell"], dtype=torch.float64)
    numbers = np.asarray(data["numbers"]).astype(int)
    species, types = _species_ranges(numbers)

    position_frames = [positions]
    if args.frames > 1:
        rng = np.random.default_rng(args.seed)
        noise = rng.normal(scale=0.05, size=(args.frames - 1, *positions.shape))
        position_frames += [positions + torch.tensor(n, dtype=torch.float64)
                            for n in noise]

    print("environment")
    print(f"  python           {sys.version.split()[0]}")
    print(f"  torch            {torch.__version__}")
    print(f"  device           {args.device}")
    print(f"  frames           {args.frames}"
         + (f" (seed {args.seed})" if args.frames > 1 else ""))
    try:
        from importlib.metadata import version
        print(f"  metatomic-torch  {version('metatomic-torch')}")
        print(f"  metatensor-torch {version('metatensor-torch')}")
    except Exception as exc:                        # pragma: no cover - env dependent
        print(f"  metatomic-torch  ABSENT ({exc})")

    print("\nchecks")
    ok = True
    cvs: dict[str, torch.nn.Module] = {}
    if args.checkpoint:
        if not (args.symbol and args.n_states):
            raise SystemExit("--checkpoint needs --symbol and --n-states")
        from entrovamp.cv import build_entropy_cv
        cvs["s"] = build_entropy_cv(args.checkpoint, symbol=args.symbol,
                                    n_states=args.n_states)
        ok &= _report("build the CV from the checkpoint", True,
                      f"cutoff {cvs['s'].encoder_logits.cutoff} A, K {cvs['s'].n_states}")
    elif args.torchscript:
        cvs["s"] = torch.jit.load(args.torchscript)
        ok &= _report("torch.jit.load a .pt scripted elsewhere", True,
                      f"under torch {torch.__version__}")
    else:
        for label, path in cv_paths.items():
            cvs[label] = torch.jit.load(path)
        ok &= _report(f"torch.jit.load {len(cvs)} .pt files scripted elsewhere", True,
                      f"{', '.join(cvs)} under torch {torch.__version__}")

    # unfused evaluation, the CV as written (on CUDA the fuser also sets the locale to C)
    references: dict[str, list[float]] = {}
    with torch.jit.optimized_execution(False), torch.no_grad():
        for label, cv in cvs.items():
            references[label] = [float(cv(p, cell)) for p in position_frames]
    for label, refs in references.items():
        for i, r in enumerate(refs):
            print(f"  ...  {label} in this interpreter, frame {i} = {r!r}")

    from entrovamp.cv.export import export_metatomic
    model_paths = {label: out_dir / ("cv_metatomic.pt" if not multi
                                     else f"cv_{label}_metatomic.pt") for label in cvs}
    for label, cv in cvs.items():
        try:
            export_metatomic(cv, model_paths[label], atomic_types=sorted(set(types)),
                             interaction_range=args.interaction_range)
            ok &= _report("export_metatomic" + (f" {label}" if multi else ""), True,
                          f"{model_paths[label].stat().st_size} bytes")
        except Exception as exc:
            # nothing downstream can run without the model
            _report("export_metatomic", False, f"{type(exc).__name__}: {exc}")
            print("\nVERDICT: the export chain is BROKEN here -- see the FAIL line above.")
            return 1

    from metatomic.torch import (ModelEvaluationOptions, ModelOutput, System,
                                 load_atomistic_model)
    options = ModelEvaluationOptions(
        length_unit="angstrom",
        outputs={OUTPUT: ModelOutput(quantity="", unit="", sample_kind="system")})

    def evaluate(model, name, refs):
        diffs = []
        for i, (p, r) in enumerate(zip(position_frames, refs)):
            system = System(types=torch.tensor(numbers, dtype=torch.int32), positions=p,
                            cell=cell, pbc=torch.tensor([True, True, True]))
            got = model([system], options, False)[OUTPUT].block().values.item()
            diffs.append(abs(got - r))
            print(f"  ...  {name}, frame {i} = {got!r} vs {r!r}")
        return diffs

    for label in cvs:
        tag = f" ({label})" if multi else ""
        reload_diffs = evaluate(load_atomistic_model(str(model_paths[label])),
                                "metatomic reload" + tag, references[label])
        ok &= _report(
            "metatomic loads it back and agrees" + tag,
            all(d < 1e-12 for d in reload_diffs),
            f"max |diff| {max(reload_diffs):.3e} over {len(reload_diffs)} frame(s)")
        if label in compare:
            other_diffs = evaluate(load_atomistic_model(str(compare[label])),
                                   Path(compare[label]).name, references[label])
            ok &= _report(
                "the second model agrees with this CV" + tag,
                all(d <= args.compare_tol for d in other_diffs),
                f"max |diff| {max(other_diffs):.3e} over {len(other_diffs)} frame(s) "
                f"(tol {args.compare_tol:g})")
        if label in deck_files:
            deck_diffs = evaluate(load_atomistic_model(str(deck_files[label])),
                                  Path(deck_files[label]).name, references[label])
            ok &= _report(
                "the deck's model loads back and agrees with this CV" + tag,
                all(d <= args.compare_tol for d in deck_diffs),
                f"max |diff| {max(deck_diffs):.3e} over {len(deck_diffs)} frame(s) "
                f"(tol {args.compare_tol:g})")

    from entrovamp.cv import write_plumed
    labels = list(cvs)
    # the files the deck loads: this run's envelopes, or --deck-metatomic's
    deck_paths = {lb: Path(deck_files[lb]).resolve() if lb in deck_files else model_paths[lb]
                  for lb in labels}
    if deck_files:
        print("  ...  the deck loads " + ", ".join(
            f"{lb}: {Path(deck_files[lb]).name}" for lb in labels) + " (--deck-metatomic)")
    deck = write_plumed({"label": labels[0], "model": str(deck_paths[labels[0]]),
                         "monitors": [{"label": lb, "model": str(deck_paths[lb])}
                                      for lb in labels[1:]],
                         "species": species,
                         "species_to_types": types, "temperature": 300.0,
                         "sigma": 0.01, "device": args.device, "stride": 1,
                         # 18 significant digits at any magnitude (%22.16f loses one below 1)
                         "fmt": "%.17e",
                         "header": ["written by scripts/check_plumed_export.py"]},
                        out_dir / "plumed.dat")
    ok &= _report("write a METATOMIC deck", deck.is_file(), str(deck))

    if args.plumed:
        traj = out_dir / "frame.xyz"
        # repr, not a fixed width: the driver must read back the same doubles (`%.10f`
        # rounded a cell of 20.91542365931924 to 20.9154236593, 1.9e-11 A)
        with traj.open("w") as fh:
            for p in position_frames:
                fh.write(f"{len(numbers)}\n")
                fh.write(" ".join(repr(float(c)) for c in cell.flatten().tolist()) + "\n")
                for z, (x, y, zc) in zip(numbers, p.tolist()):
                    fh.write(f"Z{z} {float(x)!r} {float(y)!r} {float(zc)!r}\n")
        for stale in (out_dir / "COLVAR",):
            if stale.exists():
                stale.unlink()        # PLUMED would back it up; a stale file must not be read
        run = subprocess.run(
            [args.plumed, "driver", "--plumed", str(deck), "--ixyz", str(traj),
             "--length-units", "A", "--natoms", str(len(numbers))],
            cwd=out_dir, capture_output=True, text=True)
        colvar = out_dir / "COLVAR"
        values: dict[str, list[float]] = {label: [] for label in labels}
        if colvar.is_file():
            text = colvar.read_text().splitlines()
            fields = next((l.split()[2:] for l in text if l.startswith("#! FIELDS")), [])
            rows = [l.split() for l in text if l.strip() and not l.startswith("#")]
            for label in labels:
                if label in fields:
                    j = fields.index(label)
                    values[label] = [float(row[j]) for row in rows]
        driver_tol = (args.driver_tol if args.driver_tol is not None
                      else (0.0 if args.device == "cpu" else CUDA_DRIVER_TOL))
        for label in labels:
            tag = f" ({label})" if multi else ""
            vals, refs = values[label], references[label]
            driver_diffs = [abs(v - r) for v, r in zip(vals, refs)]
            for i, (v, r) in enumerate(zip(vals, refs)):
                print(f"  ...  plumed driver{tag}, frame {i} = {v!r} vs {r!r}"
                     f" (|diff| {abs(v - r):.3e})")
            ok &= _report(
                "the plumed binary loads the model and computes the CV" + tag,
                run.returncode == 0 and len(vals) == len(refs)
                and all(d <= driver_tol for d in driver_diffs),
                (f"{len(vals)}/{len(refs)} frame(s) matched, "
                 f"max |diff| {max(driver_diffs):.3e} (tol {driver_tol:g}"
                 f"{', exact' if driver_tol == 0 else ''})") if vals
                else f"exit {run.returncode}; {run.stderr.strip().splitlines()[-1:]}")

            if args.expect and vals:
                pairs = [("driver", vals[0], args.expect_key)]
                if args.expect_python_key:
                    pairs.append(("in-interpreter", refs[0], args.expect_python_key))
                for what, got, key in pairs:
                    key = key.replace("{label}", label)
                    if args.record:
                        record_expected(got, args.expect, key)
                        ok &= _report(f"recorded the {what} frame-0 CV{tag}", True,
                                      f"{got!r} -> {args.expect}:{key}")
                    else:
                        good, detail = compare_expected(got, args.expect, key,
                                                        args.expect_tol)
                        ok &= _report(f"{what} frame 0 reproduces the committed "
                                      f"reference{tag}", good, detail)
            elif args.expect:
                ok &= _report("frame 0 reproduces the committed reference" + tag, False,
                              "the driver wrote no COLVAR rows")

    print("\nVERDICT:", "the export chain works end to end in this environment." if ok
          else "the export chain is BROKEN here -- see the FAIL lines above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
