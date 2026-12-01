#!/usr/bin/env python
"""Link existing run directories into the run-folder layout, by symlink (command line of
:func:`entrovamp.runs.link_run`).

    python scripts/link_run.py <source run dir> [<source run dir> ...] \
        --root checkpoints/li3ps4 [--name NAME] [--encode-cache] [--model-glob GLOB]

Each source becomes ``<root>/<name>/``: links to its models and config (and, with
``--encode-cache``, its encode cache), plus real ``diagnose/`` and ``entropy/`` folders.
A source without ``models/`` has its model files at its top level. Nothing is written
into a source; re-running is a no-op.
"""
from __future__ import annotations

import argparse

from entrovamp.runs import link_run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="existing run directories")
    ap.add_argument("--root", required=True, help="where the run folders are made")
    ap.add_argument("--name", help="run folder name (one source only; default: the "
                                   "source directory's name)")
    ap.add_argument("--encode-cache", action="store_true",
                    help="also link the source's encode_cache/*.npz")
    ap.add_argument("--model-glob", default="*.ckpt",
                    help="the model files, in the source's models/ or, without one, "
                         "at its top level (default: *.ckpt)")
    args = ap.parse_args(argv)
    if args.name and len(args.sources) > 1:
        ap.error("--name takes one source")
    for src in args.sources:
        done = link_run(src, args.root, name=args.name, encode_cache=args.encode_cache,
                        model_glob=args.model_glob)
        print(f"{done['run_folder']}  <-  {done['source']}  "
              f"({len(done['created'])} link(s) made)")
        for m in done["missing"]:
            print(f"  missing {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
