#!/usr/bin/env python
"""Verify the released files of an experiment against `data/released/manifest.json`, and
copy them into a data root on request.

    python scripts/fetch_data.py --list
    python scripts/fetch_data.py es_agi                      # verify the repository's copies
    python scripts/fetch_data.py es_agi --dest DATA_ROOT     # copy them there, verified
    python scripts/fetch_data.py es_agi --verify-only --dest DATA_ROOT
    python scripts/fetch_data.py es_agi --mirror FOLDER --dest DATA_ROOT

Each experiment's released `files` are checked by size and SHA-256. They are in the
repository, under data/released/ at their `path`; there is no download and no network
access. `--mirror` names another folder in the same layout as the source. Every source and
target is checked before the first file is written, and nothing is written through a link
out of `--dest`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data" / "released" / "manifest.json"
CHUNK = 1 << 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST.is_file():
        raise SystemExit(
            f"no manifest at {MANIFEST.relative_to(REPO)}. It is committed, so if "
            f"it is missing the checkout is incomplete.")
    return json.loads(MANIFEST.read_text())


def entry_target(entry: dict, dest_root: Path) -> Path:
    return dest_root / entry["path"]


def verify(entry: dict, dest_root: Path) -> tuple[bool, str]:
    return verify_file(entry, entry_target(entry, dest_root))


def verify_file(entry: dict, target: Path) -> tuple[bool, str]:
    if not target.is_file():
        return False, "missing"
    if entry.get("sha256") in (None, "", "TODO"):
        return False, "manifest has no checksum for this entry"
    size = target.stat().st_size
    if "bytes" in entry and size != entry["bytes"]:
        return False, f"size {size} != manifest {entry['bytes']}"
    got = sha256(target)
    if got != entry["sha256"]:
        return False, f"sha256 {got[:12]}... != manifest {entry['sha256'][:12]}..."
    return True, "ok"


def source_of(entry: dict, mirror: Path | None) -> Path:
    """Where an entry's bytes come from: ``--mirror``, else the repository's copy under
    data/released/."""
    return (mirror if mirror is not None else REPO / "data" / "released") / entry["path"]


def check_sources(entries: list[dict], mirror: Path | None) -> None:
    """Refuse, before anything is read or written, an entry whose source lacks its file;
    one line names the count and the first."""
    absent = [e for e in entries if not source_of(e, mirror).is_file()]
    if absent:
        where = f"the mirror {mirror}" if mirror is not None else "the repository"
        raise SystemExit(
            f"{len(absent)} of {len(entries)} entries are not in {where} "
            f"(the first: {absent[0]['path']}); nothing was copied")


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def write_hazard(entry: dict, dest_root: Path) -> str | None:
    """Why writing this entry's file would leave `dest_root` (a link, a folder resolving
    outside it, or `..`), or None; a linked data root points into read-only trees."""
    target = entry_target(entry, dest_root)
    if target.is_symlink():
        return f"{entry['path']} is a link in {dest_root}"
    root = Path(os.path.realpath(dest_root))
    if not _inside(Path(os.path.normpath(root / entry["path"])), root):
        return f"{entry['path']} climbs out of {dest_root}"
    if not dest_root.exists():
        return None                         # a new folder: nothing in it can be a link
    folder = target.parent
    while not folder.exists():
        if folder.is_symlink():             # a dangling link: mkdir would die on it
            return f"{entry['path']}: {folder.name} is a dangling link in {dest_root}"
        folder = folder.parent
    if not _inside(Path(os.path.realpath(folder)), root):
        return (f"{entry['path']}: its folder resolves outside {dest_root} "
                f"(through a link, to {os.path.realpath(folder)})")
    return None


def check_targets(entries: list[dict], dest_root: Path) -> None:
    """Refuse, before anything is copied, when a missing file would land outside `dest_root`
    (an existing one is checked again by `fetch` before it is overwritten)."""
    bad = [why for e in entries if not entry_target(e, dest_root).exists()
           and (why := write_hazard(e, dest_root))]
    if bad:
        raise SystemExit(
            f"{len(bad)} of {len(entries)} entries would be written outside the "
            f"destination (the first: {bad[0]}); nothing was copied. Fetch into a "
            f"plain folder (--dest), never into a data root made of links.")


def fetch(entry: dict, dest_root: Path, mirror: Path | None) -> None:
    """Copy one entry from its source; its folder is made only just before the write."""
    target = entry_target(entry, dest_root)
    src = source_of(entry, mirror)
    if not src.is_file():
        raise SystemExit(f"not in {'mirror' if mirror is not None else 'the repository'}: "
                         f"{src}")
    hazard = write_hazard(entry, dest_root)
    if hazard:
        raise SystemExit(f"refused: {hazard}; nothing written")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    shutil.copy2(src, tmp)
    tmp.replace(target)             # never leave a half file at the real name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--mirror", type=Path, help="a folder in the data-root layout to copy "
                                                "from instead of the repository")
    ap.add_argument("--dest", type=Path, default=None,
                    help="the data root the files are copied into; without it the "
                         "repository's own copies are verified, nothing is written")
    ap.add_argument("--quiet", action="store_true",
                    help="print failures and one summary line only")
    args = ap.parse_args(argv)

    manifest = load_manifest()
    if args.list or not args.experiment:
        for name, spec in sorted(manifest["experiments"].items()):
            files = spec.get("files", [])
            total = sum(f.get("bytes", 0) for f in files)
            where = "in the repository at data/released/" if files else "no model released"
            print(f"{name:20s} {len(files):3d} files  {total / 1e6:6.2f} MB  {where}")
        return 0

    if args.experiment not in manifest["experiments"]:
        raise SystemExit(f"unknown experiment {args.experiment!r}; "
                         f"try --list")

    spec = manifest["experiments"][args.experiment]
    files = spec.get("files", [])
    if not files:
        print(f"{args.experiment}: no released file (no model of this experiment is released)")
        return 0
    if args.dest is None and args.mirror is not None:
        raise SystemExit("--mirror copies into a data root: name it with --dest")

    say = (lambda line: None) if args.quiet else print
    out = sys.stderr if args.quiet else sys.stdout     # where a failure is said
    in_place = args.dest is None
    if not args.verify_only and not in_place:
        check_sources(files, args.mirror)        # before hashing or creating anything
        check_targets(files, args.dest)          # never write through a link

    bad = 0
    for entry in files:
        if in_place:
            ok, why = verify_file(entry, source_of(entry, None))
        else:
            ok, why = verify(entry, args.dest)
        if ok:
            say(f"ok       {entry['path']}")
            continue
        if args.verify_only or in_place:
            name = f"data/released/{entry['path']}" if in_place else entry["path"]
            print(f"FAIL     {name}: {why}", file=out)
            bad += 1
            continue
        say(f"fetching {entry['path']} ({why})")
        fetch(entry, args.dest, args.mirror)
        ok, why = verify(entry, args.dest)
        if ok:
            say(f"ok       {entry['path']}: {why}")
        else:
            print(f"FAIL     {entry['path']}: {why}", file=out)
            bad += 1

    if bad:
        print(f"\n{bad} file(s) failed verification. A truncated or altered file "
              f"produces wrong numbers silently, so this is an error, not a warning.",
              file=out)
    elif args.quiet:
        where = "in the repository" if in_place else f"in {args.dest}"
        print(f"{args.experiment}: {len(files)} released files {where}, each of the "
              f"size and sha256 data/released/manifest.json records")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
