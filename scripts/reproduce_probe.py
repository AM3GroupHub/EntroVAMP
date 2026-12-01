#!/usr/bin/env python
"""The probes of an experiment's run/reproduce.sh --check: does an input the steps read exist?

    python scripts/reproduce_probe.py gpu --how TEXT
    python scripts/reproduce_probe.py inputs [--md-how TEXT] [--data-how TEXT] [--no-data] CONFIG...

One line per prerequisite on stdout, tab-separated: ``ok<TAB>what`` or
``missing<TAB>what<TAB>how``. ``inputs`` reads the keys a step's config names: ``md_run``
(linked through md/), ``traj_file`` (under the system's data root), ``data.data_root`` with
``data.xyz_files``, ``run_dir``, ``npz_path`` and ``data.npz_path`` (under the data root);
``--no-data`` skips the data-root ones (no ENTROVAMP_DATA to resolve them against).
"""
import argparse
import sys
from pathlib import Path

import yaml


def say(kind: str, what: str, how: str = "") -> None:
    print("\t".join([kind, what] + ([how] if kind == "missing" else [])))


def md_run_linked(name: str, near: Path) -> bool:
    from entrovamp.data.md_runs import MdRunError, find_md_root, read_md_run
    try:
        read_md_run(name, md_root=find_md_root(near)).paths()
    except (MdRunError, FileNotFoundError):
        return False
    return True


def gpu(args) -> None:
    import torch
    what = "a CUDA GPU the steps' Python sees (torch.cuda.is_available())"
    say("ok" if torch.cuda.is_available() else "missing", what, args.how)


def _system_data_root(cfg_path: Path, cfg: dict) -> str:
    system = cfg_path.parent / cfg.get("system", "../system.yaml")
    return yaml.safe_load(system.read_text())["data_root"]


def inputs(args) -> None:
    from entrovamp.paths import resolve
    for name in args.configs:
        path = Path(name).absolute()
        cfg = yaml.safe_load(path.read_text()) or {}
        data = cfg.get("data") or {}
        if cfg.get("md_run"):
            what = f"the md/ run {cfg['md_run']}, linked"
            say("ok" if md_run_linked(cfg["md_run"], path) else "missing", what, args.md_how)
        if args.no_data:
            continue
        files = []
        if cfg.get("traj_file") and not cfg.get("md_run"):
            files.append(f"{_system_data_root(path, cfg)}/{cfg['traj_file']}")
        if data.get("data_root") and data.get("xyz_files"):
            files += [f"{data['data_root']}/{f}" for f in data["xyz_files"]]
        for key in (cfg.get("npz_path"), data.get("npz_path")):
            if key:
                files.append(key)
        for rel in files:
            what = f"{rel} under $ENTROVAMP_DATA"
            say("ok" if resolve(rel).is_file() else "missing", what, args.data_how)
        if cfg.get("run_dir"):
            what = f"{cfg['run_dir']} under $ENTROVAMP_DATA"
            say("ok" if resolve(cfg["run_dir"]).is_dir() else "missing", what, args.data_how)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gpu")
    g.add_argument("--how", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("configs", nargs="+")
    i.add_argument("--md-how", default="python md/link_results.py <system> (md/README.md)")
    i.add_argument("--data-how", default="the data root the step's header names")
    i.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    try:
        {"gpu": gpu, "inputs": inputs}[args.cmd](args)
    except Exception as exc:  # noqa: BLE001 -- a probe that cannot run is a missing line
        say("missing", f"the probe `{args.cmd}` could not run ({type(exc).__name__}: {exc})",
            "the steps' Python must import entrovamp, yaml and torch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
