"""Concatenate traj.lammpstrj + traj_part2.lammpstrj into one dump for the npz builder.

Two things a plain `cat` gets wrong, both learned the hard way:
  * the continuation deck restarts at the first deck's final step, so its first
    frame duplicates the first file's last frame -- dropped;
  * a run killed mid-write (the 2026-09-06 server outage) leaves a TORN last
    frame: fewer atom lines than the header promises. The QC gate's byte
    indexer tolerates that, but gv/lammps_dump.py does not ("parsed 3752
    numbers, expected 4096"). So frames are copied block by block and a frame
    is only emitted once all NUMBER OF ATOMS lines are present.
Usage: python concat_lammps_dumps.py <run_dir> [--out traj_full.lammpstrj]
"""
import argparse
from pathlib import Path


def frames(path):
    """Yield complete frames (as lists of lines); a torn trailing frame is dropped."""
    with open(path) as f:
        buf, n = [], None
        for line in f:
            if line.startswith("ITEM: TIMESTEP") and buf:
                if n is not None and len(buf) == 9 + n:
                    yield buf
                buf, n = [], None
            buf.append(line)
            if len(buf) == 4 and buf[2].startswith("ITEM: NUMBER OF ATOMS"):
                n = int(buf[3])
        if buf and n is not None and len(buf) == 9 + n:
            yield buf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--out", default="traj_full.lammpstrj")
    a = ap.parse_args(); d = Path(a.run_dir)
    p1, out = d / "traj.lammpstrj", d / a.out
    assert p1.exists(), f"missing {p1}"
    parts = [p1] + sorted(d.glob("traj_part[0-9]*.lammpstrj"), key=lambda q: int(q.stem.split("part")[1]))
    nw = nt = 0
    with out.open("w") as fo:
        last_step = -1
        for pi, path in enumerate(parts):
            for fr in frames(path):
                step = int(fr[1])
                if step <= last_step:
                    nt += 1; continue                 # duplicate boundary frame or restart overlap
                fo.writelines(fr); nw += 1; last_step = step
    print(f"parts: {[q.name for q in parts]}")
    print(f"wrote {out}: {nw} complete frames ({nt} duplicate/overlap frames dropped, torn tails dropped)")


if __name__ == "__main__":
    main()
