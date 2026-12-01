"""Reference anti-site levels of the three unbiased 380 K runs: expected/ag_site_reference.json.

Run from the experiment folder. Frames: every 2 ps, the last 15 % of each run (the selection of
the authors' research code).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
#: The md/ runs the basins of configs/path_recalibration_380.json were measured on, by phase.
RUNS = {"alpha": "es/agi/alpha_380K_npt", "beta": "es/agi/hcp_380K_npt",
        "gamma": "es/agi/cubic_380K_npt"}
STRIDE_PS = 2.0
TAIL = 0.15


def _ag_sites():
    """The sibling analysis/ag_sites.py."""
    import importlib.util
    import sys
    name = "_es_analysis.ag_sites"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "ag_sites.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def tail_indices(n_frames: int, stride: int) -> list[int]:
    """Every ``stride``-th frame index, the last always kept, then the last ``TAIL`` of them."""
    idx = list(range(0, n_frames, stride))
    if idx[-1] != n_frames - 1:
        idx.append(n_frames - 1)
    return idx[max(1, int(round(len(idx) * (1.0 - TAIL)))):]


def measure(md_root=None) -> dict:
    """The record: per phase, the run, the frames read and the mean and sd of the anti-site fraction."""
    import yaml

    from entrovamp.data.md_runs import find_md_root, read_md_run
    from entrovamp.es import lammps_frames as lf
    ags = _ag_sites()
    step_ps = float(yaml.safe_load((HERE.parent / "system.yaml").read_text())["es"]["md_timestep_ps"])
    root = Path(md_root) if md_root is not None else find_md_root(HERE)
    out = {}
    for phase, name in RUNS.items():
        run = read_md_run(name, md_root=root)
        dump = run.paths()[0]
        tm = {int(k): v for k, v in run.type_map.items()}
        ag_type = next(k for k, v in tm.items() if v == "Ag")
        offs = lf.dump_index(dump)
        s0 = lf.read_frame_at(dump, offs[0])[0]
        s1 = lf.read_frame_at(dump, offs[1])[0]
        dt = (s1 - s0) * step_ps
        stride = int(round(STRIDE_PS / dt))
        vals, steps = [], []
        for i in tail_indices(len(offs), stride):
            st, cell, types, x = lf.read_frame_at(dump, offs[i])
            vals.append(ags.antisite_fraction(cell, x[types == ag_type]))
            steps.append(int(st))
        v = np.asarray(vals)
        out[phase] = {"md_run": name, "frames": len(v),
                      "first_ps": round((steps[0] - s0) * step_ps, 6),
                      "last_ps": round((steps[-1] - s0) * step_ps, 6),
                      "antisite_mean": float(v.mean()), "antisite_sd": float(v.std())}
    return {"_written_by": "analysis/ag_reference.py",
            "what": ("mean anti-site fraction (an Ag with another Ag within "
                     f"{ags.ANTISITE_CUT} A, analysis/ag_sites.py::antisite_fraction) of each "
                     "unbiased 380 K run, over every 2 ps of its last 15 % (the research "
                     "diagnosis page's reference selection); the levels the diagnosis page draws"),
            "phases": out}


def main(argv=None) -> int:
    """Write the record (default expected/ag_site_reference.json)."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(HERE.parent / "expected" / "ag_site_reference.json"))
    args = ap.parse_args(argv)
    doc = measure()
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    for ph, v in doc["phases"].items():
        print(f"{ph}: anti-site {v['antisite_mean']:.4f} +- {v['antisite_sd']:.4f} "
              f"({v['frames']} frames, {v['first_ps']:g}-{v['last_ps']:g} ps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
