#!/usr/bin/env python
"""Does a regenerated ``expected/*.json`` agree with the committed one?

    python scripts/compare_expected.py REGENERATED.json COMMITTED.json
    python scripts/compare_expected.py --published FILE.json
    python scripts/compare_expected.py --record NAME FILE.json

1. Every leaf of COMMITTED against the same dotted key of REGENERATED, exactly (same code,
   same data: any difference is a change). Keys starting with ``_`` and the ``published`` /
   ``tolerance`` blocks are skipped.
2. ``--published``: the file's ``published`` block against its measured values, within its
   ``tolerance`` block (dotted-key ``fnmatch`` globs, first match wins, absolute).
3. ``--record NAME``: the same for a labelled block that carries its own ``label``,
   ``sources`` and ``tolerance``. A block with no label or no value fails.

Exit 0 when everything agrees; otherwise each disagreement is printed.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

NOT_MEASURED = ("published", "tolerance")
#: the keys of a --record block that describe it and are not values
RECORD_META = ("label", "sources", "tolerance")


def leaves(data, prefix: str = "") -> dict:
    """``{dotted.key: value}`` for every non-dict leaf."""
    out = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(leaves(value, path))
        else:
            out[path] = value
    return out


def measured(doc: dict) -> dict:
    return leaves({k: v for k, v in doc.items()
                   if not k.startswith("_") and k not in NOT_MEASURED})


def tolerance_for(key: str, tolerance: dict) -> float | None:
    for pattern, tol in tolerance.items():
        if fnmatch.fnmatchcase(key, pattern):
            return float(tol)
    return None


def compare(regenerated: dict, committed: dict) -> list[str]:
    """Leaves of ``committed`` that ``regenerated`` does not reproduce exactly."""
    got = measured(regenerated)
    problems = []
    for key, want in measured(committed).items():
        if key not in got:
            problems.append(f"{key}: in the committed file, missing from the regenerated one")
        elif got[key] != want or type(got[key]) is not type(want):
            problems.append(f"{key}: regenerated {got[key]!r} vs committed {want!r}")
    return problems


def _check(values: dict, tolerance: dict, got: dict, word: str) -> tuple[list[str], list[str]]:
    """``(lines, problems)``: each leaf of ``values`` against ``got``, within its first matching tolerance."""
    lines, problems = [], []
    for key, want in leaves(values).items():
        if key not in got:
            problems.append(f"{key}: {word} {want!r}, nothing measured under that key")
            continue
        tol = tolerance_for(key, tolerance)
        if tol is None:
            problems.append(f"{key}: no tolerance pattern covers it")
            continue
        diff = float(got[key]) - float(want)
        ok = abs(diff) <= tol
        lines.append(f"{'ok  ' if ok else 'FAIL'} {key:40s} measured {got[key]!r:>22} "
                     f"{word} {want!r:>12}  diff {diff:+.3g}  tol {tol:g}")
        if not ok:
            problems.append(lines[-1])
    return lines, problems


def compare_published(doc: dict) -> tuple[list[str], list[str]]:
    """``(lines, problems)``: every published leaf against the measured value."""
    return _check(doc.get("published", {}), doc.get("tolerance", {}), measured(doc),
                  "published")


def compare_record(doc: dict, name: str) -> tuple[list[str], list[str]]:
    """``(lines, problems)``: the labelled block ``name`` against the measured values, within its own tolerance."""
    block = doc.get(name)
    if not isinstance(block, dict):
        return [], [f"{name}: the file has no such block"]
    problems = [] if block.get("label") else [f"{name}: no label (a record says what it is)"]
    values = {k: v for k, v in block.items()
              if k not in RECORD_META and not k.startswith("_")}
    if not leaves(values):
        problems.append(f"{name}: no value to compare")
    got = measured({k: v for k, v in doc.items() if k != name})
    lines, more = _check(values, block.get("tolerance", {}), got, "record")
    return lines, problems + more


def _report(lines: list[str], problems: list[str], noun: str) -> int:
    print("\n".join(lines))
    print(f"\n{len(lines) - len([p for p in problems if p.startswith('FAIL')])}"
          f"/{len(lines)} {noun} value(s) reproduced"
          + ("" if not problems else f"; {len(problems)} problem(s)"))
    for p in problems:
        if not p.startswith("FAIL"):
            print("  " + p)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--published", action="store_true",
                      help="check ONE file against its own published block")
    mode.add_argument("--record", metavar="NAME",
                      help="check ONE file against its own labelled block NAME "
                           "(a block with a label), within that block's tolerance")
    args = ap.parse_args(argv)
    if args.published or args.record is not None:
        if len(args.files) != 1:
            ap.error("--published and --record take exactly one file")
        doc = json.loads(Path(args.files[0]).read_text())
        if args.published:
            return _report(*compare_published(doc), "published")
        if args.record in NOT_MEASURED or args.record.startswith("_"):
            ap.error(f"--record {args.record}: not a record block (use --published)")
        return _report(*compare_record(doc, args.record), args.record.replace("_", "-"))
    if len(args.files) != 2:
        ap.error("give REGENERATED.json COMMITTED.json")
    regen, committed = (json.loads(Path(f).read_text()) for f in args.files)
    problems = compare(regen, committed)
    if problems:
        print(f"{len(problems)} disagreement(s):\n  " + "\n  ".join(problems))
        return 1
    print(f"agree exactly: {len(measured(committed))} measured value(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
