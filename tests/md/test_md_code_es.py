"""md/es/<system>/code/unbiased/: the copied generation code of the unbiased
enhanced-sampling runs (AgI 380 K).

Each copy is a file of the authors' research code, byte for byte except the lines that
held a path of the original machine, the scheduler's project id or a folder of the research
code (comment lines); the two cell builders
are the code as run, docstrings and comments shortened (no code line changed). This
file records, per copy, the source commit and path, the line count, the sha256 of the
COPY and the replaced lines (number and new text). No hash of an original is recorded:
every other byte of it is public (the copy) and the replaced lines are described, so
such a hash would let a guessed account or project id be confirmed by brute force; the
commit pins the original's content. The starting cells of AgI are copied from the
research run tree unchanged (their sha256, of public content, is pinned).

Bare clone (``test_committed_*``): the copies are pinned and carry exactly the listed
placeholders, the committed builder rebuilds the
committed cells byte for byte, the decks agree with the manifests, the job script's seed
rule gives the seeds the manifest records, and the joining script keeps job 1 up to its
last whole frame.

Does not import the package.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO = Path(__file__).resolve().parents[2]
MD = REPO / "md"
AGI = MD / "es" / "agi" / "code" / "unbiased"

# ---------------------------------------------------------------- the record

MODEL_AGI = "variable        model getenv MH1_POTENTIAL_MATPES_R2SCAN"
PROJECT = "#PBS -P <your-project-id>"
ENV_AGI = ('source "${ENV_SETUP:?set ENV_SETUP: a script exporting MH1LMP, MH1_RUNS, '
           'MH1_POTENTIAL_MATPES_R2SCAN and the engine environment (README.md)}"')
REPO_LINE = ("REPO=${REPO:?set REPO: a folder holding stage1_mace_es/runs/ with the decks "
             "(README.md)}")
CELLS_LINE = ("CELLS=${CELLS:?set CELLS: the folder of the starting cells, cells/ beside "
              "this script (README.md)}")
PYTHON = "    <python> \\"
#: comment lines that named a folder of the research code
COMMENT_IN_8 = '# the two. The GNN CV trained on 400 K data therefore learned "beta" as'
COMMENT_PBS_11 = '# Deck + rationale: mh1_agi_ctrl390.in. These are the'
COMMENT_PBS_12 = '# reference-phase trajectories for the 390 K GNN CV; the 2 ns target is'
COMMENT_PBS_19 = '#   qsub -v ARMS="alpha_s1 cubic_s1 hcp_s1 hcp_s2" pbs_mh1_agi_ctrl390.pbs'
COMMENT_CONT_10 = '#   qsub -W depend=afterok:<ID> -v ARMS="alpha_s1 cubic_s1 hcp_s1 hcp_s2" pbs_mh1_agi_ctrl390_cont.pbs'

#: copy (relative to md/) -> (commit, source path in the authors' research code,
#: line count, sha256 of the copy, {line: new text}).
COPIES = {
    "es/agi/code/unbiased/mh1_agi_ctrl390.in": (
        "c891ab6", "runs/mh1_agi_ctrl390.in",
        63, "fbb66b2381239248ada20b4b44203fb4be526aaebd7fc1ffb0783835bd3420b7",
        {8: COMMENT_IN_8, 40: MODEL_AGI}),
    "es/agi/code/unbiased/pbs_mh1_agi_ctrl390.pbs": (
        "c891ab6", "runs/pbs_mh1_agi_ctrl390.pbs",
        59, "ffb11c054766ab353253663c89365397e22b8e37fb0f848669e580f59e9f1ceb",
        {4: PROJECT, 11: COMMENT_PBS_11, 12: COMMENT_PBS_12, 19: COMMENT_PBS_19,
         21: ENV_AGI, 23: REPO_LINE, 25: CELLS_LINE}),
    # the revision the continuation jobs read (docs/md.md, "Which revision")
    "es/agi/code/unbiased/mh1_agi_ctrl390_cont.in": (
        "2baea07", "runs/mh1_agi_ctrl390_cont.in",
        40, "cc6e516ced6bbf0fd30fe3bdf77f14bf2f7804f26867ba52b6603963dfa24325",
        {18: MODEL_AGI}),
    "es/agi/code/unbiased/pbs_mh1_agi_ctrl390_cont.pbs": (
        "2baea07", "runs/pbs_mh1_agi_ctrl390_cont.pbs",
        39, "e85d43684be6c5fed0c449dddf8eeada6a31f651a7f390c65623ec7e8e185d3e",
        {4: PROJECT, 10: COMMENT_CONT_10, 12: ENV_AGI, 14: REPO_LINE}),
    "es/agi/code/unbiased/concat_lammps_dumps.py": (
        "c891ab6", "analysis/concat_lammps_dumps.py",
        53, "8ada4e06393fe8de7c1a360f4c6e990b3743980ee72fac9d116e11dacc545bb5", {}),
    "es/agi/code/unbiased/cells/build_agi_stage2_cells.py": (
        "c891ab6", "analysis/build_agi_stage2_cells.py",
        286, "000361d5269adbf9ee1beb566e8b2c92f729c35eb374b81e99b0e29724501dca",
        {24: PYTHON, 27: "        --out-dir <out-dir>",
         207: '    ap.add_argument("--out-dir", default="cells",'}),
    "es/agi/code/unbiased/cells/build_agi_alpha12.py": (
        "c891ab6", "analysis/build_agi_alpha12.py",
        222, "216d981c79894002208601128f1afe4eaf38e1cd89efc40ef86105ab5847aafe",
        {15: PYTHON, 18: "        --out <out>/agi_alpha768_l12_built.data"}),
}

#: The AgI starting cells, copied unchanged from the run tree's stage2_runs/cells/.
CELLS = {
    "agi_st2_alpha512_built.data":
        "1b60aa1a63edcf0ad9aaec4f13feddea929c26a98efdc719492496a2d208e092",
    "agi_st2_cubic512_built.data":
        "773f7d011ff5c45a3ee968a1049089ab126e5805e2b7949e012c7461c2da8e4d",
    "agi_st2_hcp432_built.data":
        "7270c4fa000ef721a4d88898be9485a05ca1b608e2d8a70fad492d38ba4b339a",
}
CELL_OF = {"alpha": "agi_st2_alpha512_built.data", "cubic": "agi_st2_cubic512_built.data",
           "hcp": "agi_st2_hcp432_built.data"}
RUN_OF = {"alpha": "alpha_380K_npt", "cubic": "cubic_380K_npt", "hcp": "hcp_380K_npt"}

#: docs/md.md, "The three unbiased runs": TK 380 for both jobs; traj_full holds steps 0 to
#: 1100000 every 10 (job 2 restarted at step 500000 and ran 600000 steps); job 1's
#: frames are kept up to its last whole frame (514680 / 512630 / 515870) and job 2's
#: from the next step on, so the count, not the split, is pinned here.
AGI_TK = 380
AGI_STEPS = 500000 + 600000
BUILDER_SEED = 20260814


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(system):
    doc = yaml.safe_load((MD / system / "results" / "manifest.yaml").read_text())
    return {r["name"]: r for r in doc["runs"]}


def _norm(line: str) -> str:
    """A LAMMPS line, comment stripped, whitespace collapsed (a `print` keeps its text:
    its quotes may hold a '#')."""
    s = line if line.lstrip().startswith("print") else line.split("#")[0]
    return " ".join(s.split())


def _active(path: Path) -> list[str]:
    """A deck's command lines, as `_norm` leaves them."""
    return [s for s in map(_norm, path.read_text().splitlines()) if s]


def _cmd(lines, *head):
    """The one active line starting with the tokens `head`, as tokens."""
    hits = [l.split() for l in lines if l.split()[:len(head)] == list(head)]
    assert len(hits) == 1, (head, hits)
    return hits[0]


# ---------------------------------------------------------------- committed

def test_committed_the_folders_hold_the_copies_and_nothing_else():
    """code/unbiased/ holds the copies and the cells."""
    have = {p.relative_to(MD).as_posix() for p in AGI.rglob("*")
            if p.is_file()}
    want = set(COPIES) | {f"es/agi/code/unbiased/cells/{c}" for c in CELLS}
    assert have == want


@pytest.mark.parametrize("rel", sorted(COPIES))
def test_committed_each_copy_is_pinned_with_its_placeholders(rel):
    commit, source, n_lines, sha_copy, repl = COPIES[rel]
    data = (MD / rel).read_bytes()
    assert _sha(data) == sha_copy, rel
    # replacement is line for line: the copy has the original's line count
    assert data.count(b"\n") == n_lines
    lines = data.decode().split("\n")
    for n, new in repl.items():
        assert lines[n - 1] == new, (rel, n)
    # a placeholder appears nowhere else in the file
    placeholders = set(repl.values())
    assert [i + 1 for i, l in enumerate(lines) if l in placeholders] == sorted(repl)


@pytest.mark.parametrize("name", sorted(CELLS))
def test_committed_each_cell_is_pinned(name):
    data = (AGI / "cells" / name).read_bytes()
    assert _sha(data) == CELLS[name]
    assert len(data) < 1024 * 1024


def test_committed_the_builder_rebuilds_the_committed_cells(tmp_path):
    """docs/md.md's recipe ("Rebuilding the starting cells"): the builder imports its helper module as
    stage1_graphvamp_cv.analysis.build_agi_alpha12, so that layout is made in tmp. It
    writes all four cells, then stops at the fourth (864-atom, not used by the runs)
    cell's self-test, whose audit module is not copied."""
    pkg = tmp_path / "pkg" / "stage1_graphvamp_cv" / "analysis"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    shutil.copy(AGI / "cells" / "build_agi_alpha12.py", pkg)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "pkg"), OMP_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-B", str(AGI / "cells" / "build_agi_stage2_cells.py"),
                        "--seed", str(BUILDER_SEED), "--out-dir", str(out)],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode != 0 and "agi_stacking_audit" in p.stderr, p.stdout + p.stderr
    for name, sha in CELLS.items():
        assert _sha((out / name).read_bytes()) == sha, name


def _cell_header(path: Path):
    """(atoms, {type: mass}, (lx, ly, lz), (xy, xz, yz)) of a cell file."""
    text = path.read_text().splitlines()
    n = int(next(l.split()[0] for l in text if l.endswith(" atoms")))
    lo_hi = [float(l.split()[1]) for l in text if re.search(r" [xyz]lo [xyz]hi$", l)]
    tilt = next(tuple(map(float, l.split()[:3])) for l in text if l.endswith("xy xz yz"))
    i = text.index("Masses")
    masses = {}
    for l in text[i + 2:]:
        if not l.strip():
            break
        t, m = l.split()[:2]
        masses[int(t)] = float(m)
    return n, masses, tuple(lo_hi), tilt


def test_committed_the_agi_decks_agree_with_the_manifest():
    runs = _manifest("es/agi")
    first, cont = _active(AGI / "mh1_agi_ctrl390.in"), _active(AGI / "mh1_agi_ctrl390_cont.in")
    for deck in (first, cont):
        dt_fs = float(_cmd(deck, "timestep")[1]) * 1000
        dump = _cmd(deck, "dump")
        stride = int(dump[4])
        npt = _cmd(deck, "fix", "ens")
        assert npt[3:] == ["npt", "temp", "${TK}", "${TK}", "0.1", "tri", "1.0", "1.0", "1.0"]
        assert _cmd(deck, "pair_coeff") == ["pair_coeff", "*", "*", "Ag", "I"]
        assert dump[6:] == ["id", "type", "x", "y", "z", "vx", "vy", "vz"]
        for phase, name in RUN_OF.items():
            r = runs[name]
            assert r["integration_timestep_fs"] == dt_fs == 1
            assert r["timestep_fs"] == stride * dt_fs == 10
            assert r["temperature_K"] == AGI_TK and r["pressure_bar"] == 1.0
            assert r["ensemble"].startswith("NPT") and "triclinic (tri)" in r["ensemble"]
            assert "0.1 ps" in r["ensemble"] and "1.0 ps" in r["ensemble"]
            assert r["type_map"] == {1: "Ag", 2: "I"} and r["has_velocities"] is True
            assert r["n_frames"] == AGI_STEPS // stride + 1
    for phase, name in RUN_OF.items():
        n, masses, _, _ = _cell_header(AGI / "cells" / CELL_OF[phase])
        assert n == runs[name]["n_atoms"]
        assert masses == {1: 107.8682, 2: 126.90447}       # type 1 Ag, type 2 I


def test_committed_the_seed_rule_gives_the_seeds_the_manifest_records():
    pbs = (AGI / "pbs_mh1_agi_ctrl390.pbs").read_text()
    case = re.search(r'case "\$ph" in (.*?) esac', pbs).group(1)
    index, cell = {}, {}
    for ph, path, pi in re.findall(r"(\w+)\) start=\$CELLS/(\S+?); pi=(\d);;", case):
        index[ph], cell[ph] = int(pi), path
    base, step = map(int, re.search(r'SD\+=\("\$\(\((\d+) \+ (\d+)\*pi \+ n\)\)"\)',
                                    pbs).groups())
    runs = _manifest("es/agi")
    assert cell == CELL_OF
    for ph, name in RUN_OF.items():
        seed = base + step * index[ph] + 1                  # n = 1: the arms <phase>_s1
        assert f"velocity seed {seed})" in runs[name]["notes"], (ph, seed)
        assert runs[name]["files"] == [f"es/unbiased/agi380_{ph}_s1/traj_full.lammpstrj"]


def _frames(steps, x, torn_last=False):
    out = []
    for i, s in enumerate(steps):
        rows = [f"{a} 1 {x + s} 0.0 0.0 0.0 0.0 0.0" for a in (1, 2)]
        if torn_last and i == len(steps) - 1:
            rows = rows[:1]
        out += ["ITEM: TIMESTEP", str(s), "ITEM: NUMBER OF ATOMS", "2",
                "ITEM: BOX BOUNDS pp pp pp", "0 1", "0 1", "0 1",
                "ITEM: ATOMS id type x y z vx vy vz"] + rows
    return "\n".join(out) + "\n"


def test_committed_the_join_keeps_job_one_up_to_its_last_whole_frame(tmp_path):
    """Job 1 dumps 0..40 and is torn at 40; job 2 restarts at 20 and dumps 20..60: the
    joined file is job 1's 0, 10, 20, 30 and job 2's 40, 50, 60 (x marks the job)."""
    (tmp_path / "traj.lammpstrj").write_text(_frames([0, 10, 20, 30, 40], 1000,
                                                     torn_last=True))
    (tmp_path / "traj_part2.lammpstrj").write_text(_frames([20, 30, 40, 50, 60], 2000))
    p = subprocess.run([sys.executable, "-B", str(AGI / "concat_lammps_dumps.py"),
                        str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    lines = (tmp_path / "traj_full.lammpstrj").read_text().splitlines()
    steps = [int(lines[i + 1]) for i, l in enumerate(lines) if l == "ITEM: TIMESTEP"]
    xs = [float(lines[i + 1].split()[2]) for i, l in enumerate(lines)
          if l.startswith("ITEM: ATOMS")]
    assert steps == [0, 10, 20, 30, 40, 50, 60]
    assert xs == [1000, 1010, 1020, 1030, 2040, 2050, 2060]


# ---------------------------------------------------------------- archive



def _echo_check(deck: Path, log: Path, potential_file: str):
    """Every active line of the copy is echoed in the log, except `log lmp.log` (its
    echo goes to log.lammps) and the model line, whose original the log echoes."""
    echoed = {_norm(l) for l in log.read_text(errors="replace").splitlines()}
    for line in _active(deck):
        if line == "log lmp.log":
            continue
        if line.startswith("variable model getenv"):
            hits = [e for e in echoed if e.startswith("variable model index ")
                    and e.endswith("/" + potential_file)]
            assert len(hits) == 1, hits
            continue
        assert line in echoed, (deck.name, line)
    return echoed


