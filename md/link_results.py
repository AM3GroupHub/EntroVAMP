"""Create the symlinks under md/<system>/results/ from a machine-local map file.

The manifests (committed) say which files a results folder holds; the map
(`md/results_map.yaml`, git-ignored; format in docs/md.md, "The map of links") says where they live on this
machine. Each link points at the resolved file; rerunning is safe, and nothing is written
outside md/<system>/results/.

    python md/link_results.py [agi li3ps4 es/agi] [--dry-run] [--map FILE]
"""

import argparse
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MD_ROOT = Path(__file__).resolve().parent


def _manifest_module():
    # md/ is not a package; load the sibling module by path.
    spec = importlib.util.spec_from_file_location("md_manifest", MD_ROOT / "manifest.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


manifest = _manifest_module()


class MapError(ValueError):
    """A results map that cannot be used."""


@dataclass
class MapEntry:
    root: Path | None
    files: dict[str, Path] = field(default_factory=dict)
    prefixes: dict[str, Path] = field(default_factory=dict)   # no trailing "/"

    def source(self, rel: str) -> Path | None:
        """Where manifest path `rel` lives: its `files:` entry, else the longest matching
        prefix, else <root>/rel; None when nothing reaches it."""
        if rel in self.files:
            return self.files[rel]
        best = max((p for p in self.prefixes if rel.startswith(p + "/")), key=len,
                   default=None)
        if best is not None:
            return self.prefixes[best] / rel[len(best) + 1:]
        return None if self.root is None else self.root / rel


@dataclass
class Report:
    created: list[Path] = field(default_factory=list)
    relinked: list[Path] = field(default_factory=list)
    unchanged: list[Path] = field(default_factory=list)
    missing_source: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing_source or self.refused)


def load_map(path: Path, md_root: Path = MD_ROOT) -> dict[str, MapEntry]:
    """Parse a results map; every system must have a manifest under md_root."""
    path = Path(path)
    with open(path) as fh:
        doc = yaml.safe_load(fh) or {}
    if not isinstance(doc, dict):
        raise MapError(f"{path}: not a mapping of system -> {{root, files}}")
    known = set(manifest.systems(md_root))
    out: dict[str, MapEntry] = {}
    for system, spec in doc.items():
        if system not in known:
            raise MapError(f"{path}: system {system!r} has no "
                           f"md/{system}/results/manifest.yaml (known: {sorted(known)})")
        if not isinstance(spec, dict) or not ("root" in spec or spec.get("prefixes")):
            raise MapError(f"{path}: {system} needs a root (or prefixes)")
        extra = set(spec) - {"root", "files", "prefixes"}
        if extra:
            raise MapError(f"{path}: {system} has unknown keys {sorted(extra)}")
        root = None
        if "root" in spec:
            root = Path(str(spec["root"]))
            if not root.is_absolute():
                raise MapError(f"{path}: {system}.root must be an absolute path, "
                               f"got {root}")
        files: dict[str, Path] = {}
        for rel, src in (spec.get("files") or {}).items():
            src = Path(str(src))
            if not src.is_absolute():
                raise MapError(f"{path}: {system}.files[{rel}] must be an absolute path")
            files[str(rel)] = src
        raw = spec.get("prefixes") or {}
        if not isinstance(raw, dict):
            raise MapError(f"{path}: {system}.prefixes must be a mapping "
                           "{manifest path prefix: absolute dir}")
        prefixes: dict[str, Path] = {}
        for pre, src in raw.items():
            key = str(pre).rstrip("/")
            if not key:
                raise MapError(f"{path}: {system}.prefixes has an empty prefix {pre!r}")
            why = manifest._bad_rel(key)
            if why:
                raise MapError(f"{path}: {system}.prefixes key {pre!r} {why}")
            if key in prefixes:
                raise MapError(f"{path}: {system}.prefixes gives the prefix {key!r} twice")
            src = Path(str(src))
            if not src.is_absolute():
                raise MapError(f"{path}: {system}.prefixes[{pre}] must be an absolute "
                               f"path, got {src}")
            prefixes[key] = src
        out[system] = MapEntry(root, files, prefixes)
    return out


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def link_system(system: str, entry: MapEntry, md_root: Path = MD_ROOT,
                dry_run: bool = False) -> Report:
    """Create or refresh every link of md/<system>/results/ from `entry`."""
    rep = Report()
    res = manifest.results_dir(system, md_root)
    if res.is_symlink():
        rep.refused.append(f"{res} is itself a symlink; refusing to write through it")
        return rep
    try:
        doc = manifest.load(res / "manifest.yaml")
    except manifest.ManifestError as e:
        rep.refused.append(str(e))
        return rep
    listed = {rel for run in doc["runs"] for rel in manifest.all_paths(run)}
    for rel in sorted(set(entry.files) - listed):
        rep.refused.append(f"map names {rel!r}, which md/{system}'s manifest does not list")
    for pre in sorted(entry.prefixes):
        if not any(rel.startswith(pre + "/") for rel in listed):
            rep.refused.append(f"map prefix {pre + '/'!r} matches no path of "
                               f"md/{system}'s manifest")
    res_real = res.resolve()
    for run in doc["runs"]:
        for rel in manifest.all_paths(run):     # the files, then the companions
            dest = res / rel
            # a second lock, after the manifest's own check, on the path as resolved
            if not _inside(dest.parent.resolve(), res_real):
                rep.refused.append(f"{rel}: resolves outside {res}")
                continue
            src = entry.source(rel)
            if src is None:
                rep.missing_source.append(f"{rel}: the map has no root and no prefix "
                                          "that reaches it")
                continue
            if not src.exists():
                rep.missing_source.append(f"{rel}: source {src} does not exist")
                continue
            target = src.resolve()
            if dest.is_symlink():
                if Path(os.readlink(dest)) == target:
                    rep.unchanged.append(dest)
                    continue
                if not dry_run:
                    dest.unlink()
                    dest.symlink_to(target)
                rep.relinked.append(dest)
            elif os.path.lexists(dest):
                rep.refused.append(f"{dest} exists and is not a symlink; not touching it")
            else:
                if not dry_run:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.symlink_to(target)
                rep.created.append(dest)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("systems", nargs="*", help="default: every system in the map")
    ap.add_argument("--map", type=Path, default=None,
                    help="default: <md-root>/results_map.yaml")
    ap.add_argument("--md-root", type=Path, default=MD_ROOT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    map_path = args.map or args.md_root / "results_map.yaml"
    if not map_path.is_file():
        print(f"no map at {map_path}: copy md/results_map.example.yaml to "
              f"md/results_map.yaml and point each root at this machine's data")
        return 1
    try:
        entries = load_map(map_path, args.md_root)
    except MapError as e:
        print(f"FAIL {e}")
        return 1
    names = args.systems or sorted(entries)
    unmapped = sorted(set(manifest.systems(args.md_root)) - set(entries))
    if unmapped and not args.systems:
        print(f"note: not in the map, not linked: {', '.join(unmapped)}")
    ok = True
    for system in names:
        if system not in entries:
            print(f"FAIL {system}: not in {map_path}")
            ok = False
            continue
        rep = link_system(system, entries[system], args.md_root, args.dry_run)
        verb = "would create" if args.dry_run else "created"
        print(f"{'ok  ' if rep.ok else 'FAIL'} {system}: {verb} {len(rep.created)}, "
              f"re-pointed {len(rep.relinked)}, unchanged {len(rep.unchanged)}, "
              f"missing source {len(rep.missing_source)}, refused {len(rep.refused)}")
        for msg in rep.missing_source + rep.refused:
            print(f"  {msg}")
        ok = ok and rep.ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
