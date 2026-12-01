#!/usr/bin/env python
"""Do two PLUMED decks say the same thing? Directive by directive, number by number.

    python scripts/compare_plumed_decks.py written.dat archived.dat [--ignore KEY ...] [--exact]

Comments and number spelling are ignored (``HEIGHT=0.1000`` equals ``HEIGHT=0.1``); a
changed value, keyword or action is a difference. ``--ignore KEY`` drops a keyword
everywhere; ``--exact`` requires the directive lines to match token for token, spellings
included. Exit 0 when the decks agree.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def directives(text: str) -> list[str]:
    """Non-comment directive lines, with ``...`` continuation blocks joined."""
    out: list[str] = []
    pending: list[str] | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if pending is not None:
            if line == "...":
                out.append(" ".join(pending))
                pending = None
            else:
                pending.append(line)
            continue
        if line.endswith("..."):
            pending = [line[:-3].strip()]
            continue
        out.append(line)
    if pending is not None:
        raise ValueError("unterminated '...' continuation block")
    return out


def parse(text: str) -> dict[str, dict[str, str]]:
    """``{label_or_action: {"ACTION": name, KEY: value, FLAG: ""}}``.

    An unlabelled action that appears twice gets ``#2``, ``#3`` suffixes in order.
    """
    table: dict[str, dict[str, str]] = {}
    for line in directives(text):
        tokens = line.split()
        label = None
        if tokens[0].endswith(":"):
            label, tokens = tokens[0][:-1], tokens[1:]
        action, fields = tokens[0], {"ACTION": tokens[0]}
        for tok in tokens[1:]:
            key, sep, value = tok.partition("=")
            if key.upper() == "LABEL" and sep:
                label = value
                continue
            fields[key] = value if sep else ""
        name = label or action
        n, base = 2, name
        while name in table:
            name, n = f"{base}#{n}", n + 1
        table[name] = fields
    return table


def _same(a: str, b: str) -> bool:
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def differences(written: str, reference: str, ignore=()) -> list[str]:
    """Human-readable differences between two decks; empty means they agree."""
    a, b = parse(written), parse(reference)
    ignore = set(ignore)
    diffs = []
    for name in sorted(set(a) | set(b)):
        if name not in a:
            diffs.append(f"{name}: only in the reference ({b[name]['ACTION']})")
            continue
        if name not in b:
            diffs.append(f"{name}: only in the written deck ({a[name]['ACTION']})")
            continue
        for key in sorted((set(a[name]) | set(b[name])) - ignore):
            va, vb = a[name].get(key), b[name].get(key)
            if va is None or vb is None:
                diffs.append(f"{name}: {key} only in the "
                             f"{'reference' if va is None else 'written deck'}")
            elif not _same(va, vb):
                diffs.append(f"{name}: {key} = {va} (written) vs {vb} (reference)")
    return diffs


def token_differences(written: str, reference: str) -> list[str]:
    """Directive lines that are not token-for-token identical, in order."""
    a = [line.split() for line in directives(written)]
    b = [line.split() for line in directives(reference)]
    diffs = [f"line {i + 1}: {' '.join(x)!r} (written) vs {' '.join(y)!r} (reference)"
             for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b):
        diffs.append(f"{len(a)} directive line(s) written, {len(b)} in the reference")
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("written")
    ap.add_argument("reference")
    ap.add_argument("--ignore", action="append", default=[], metavar="KEY")
    ap.add_argument("--exact", action="store_true",
                    help="token-for-token identity of the directive lines")
    args = ap.parse_args(argv)
    written, reference = Path(args.written).read_text(), Path(args.reference).read_text()
    if args.exact:
        if args.ignore:
            ap.error("--exact compares every token; it takes no --ignore")
        diffs = token_differences(written, reference)
    else:
        diffs = differences(written, reference, ignore=args.ignore)
    n = len(parse(reference))
    if diffs:
        print(f"the decks DIFFER ({len(diffs)}):\n  " + "\n  ".join(diffs))
        return 1
    print(f"the decks agree: {n} directive(s), "
          + ("token for token, spellings included" if args.exact else
             f"every keyword and value (ignoring {args.ignore or 'nothing'})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
