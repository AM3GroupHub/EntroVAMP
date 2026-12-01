#!/usr/bin/env bash
# The launch step: one AgI metadynamics run with the repository's deck (run/04_deck.sh) and the
# released CV files (or CV_DIR's), from the campaign's start configuration, on the campaign's
# potential and engine input (run/md/es_agi.in). Usage:
#
#   bash run/07_md.sh <family>_s<N> [--dry-run]      # family: halpha, path_hcp, path_cubic
#
# NTHERMO steps of unbiased NPT-tri at 380 K (velocity seed 95000 + N), reset_timestep 0, then
# NSTEPS biased steps (fix plumed before fix npt), dumping every DUMP_STRIDE steps. With the
# defaults it is the campaign's run, command for command. Transcribed from the campaign's
# launcher (md/es/agi/code/biased/es_agi_bundle.pbs), one run per call, in
# the foreground; the run folder gets launch.json, with the sha256 of everything the run read.
# --dry-run does everything but launch: the checks, the staged run folder and launch.json.
#
# ENVIRONMENT
#   ENTROVAMP_LMP        required: LAMMPS with KOKKOS (CUDA), ML-IAP + PYTHON, PLUMED (runtime),
#                        BUILD_MPI=OFF (env/build_lammps.sh); one process, no mpirun
#   ENTROVAMP_POTENTIAL  required: the ML-IAP export named in system.yaml es.md.potential, not
#                        shipped (docs/env_es.md); refused unless its sha256 is that one
#   ENTROVAMP_POTENTIAL_SHA256  optional: the sha256 of an export of your own, then accepted with
#                        a warning; launch.json records potential_is_campaigns: false
#   ENTROVAMP_DATA       an existing folder, the read-only data root; unset (a clone): the
#                        repository's data/released/, whose CV files then serve when CV_DIR
#                        is unset and holds none of the deck's
#   RUNS_OUT             required: the run folder is $RUNS_OUT/es380_agi_<family>_s<N>, new or
#                        empty; refused inside the data root, md/, the repository (but
#                        experiments/es_agi/_runs/), the inputs' real folders and the folders
#                        of the links on their paths, and the trees $ENTROVAMP_MD and the
#                        ENTROVAMP_LINK_* roots name when set
#   ENV_SETUP            a script sourced before the engine runs (library paths, PLUMED_KERNEL,
#                        MLIAPPY_PYTHON; docs/env_es.md, "The engine's Python"); the engine's
#                        Python must import lammps and torch
#   CV_DIR               default _check/: cv_s_<phase>_metatomic.pt, or cv_agi_mh1_<phase>.pt
#   DECK_DIR             default _deck/: plumed_agi_mh1_<family>_380.dat
#   NTHERMO, NSTEPS, DUMP_STRIDE   defaults 10000, 1000000, 100 (the campaign's)
#   ENTROVAMP_PY         the package's interpreter (default: python)
# The start configuration is md/es/agi's alpha_380K_npt, companion start_data
# (system.yaml es.md.start; `python md/link_results.py es/agi`, or, in a clone with no data
# root, run/01_fetch.sh's link to the released one).
#
# Cost (campaign, one A100 per run): 10000 thermalisation steps 451 s,
# 1000000 biased steps 15.0 h; a dump of ~290 MB at stride 100. The checks, the staging and the
# engine call are in scripts/es_launch.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../../scripts/es_launch.sh
source "$REPO/scripts/es_launch.sh"
es_launch_setup "bash run/07_md.sh <family>_s<N> [--dry-run]" "$@"
export ES_NTHERMO="${NTHERMO:-10000}" ES_NSTEPS="${NSTEPS:-1000000}"
export ES_DUMP_STRIDE="${DUMP_STRIDE:-100}"
# every check, then the staged run folder and launch.json; prints the run folder, or exits 2
RUNDIR="$({ es_launch_py_common; cat <<'PY'
from entrovamp.data import read_md_run

m = re.fullmatch(r"([a-z_]+)_s([1-9][0-9]*)", arm)
if not m or m.group(1) not in es["decks"]:
    refuse(f"arm {arm!r} is not <family>_s<N> with family in {sorted(es['decks'])}")
    family, seed = None, None
else:
    family, seed = m.group(1), int(m.group(2))

counts = check_counts((("nthermo", "ES_NTHERMO", 0), ("nsteps", "ES_NSTEPS", 1),
                       ("dumpstride", "ES_DUMP_STRIDE", 1)))
lmp = check_engine()

# the engine input, and the seed rule it carries
inp = Path("run/md/es_agi.in")
want = f"variable        vseed equal {md['velocity_seed_offset']}+${{seed}}"
if want not in inp.read_text().splitlines():
    refuse(f"{inp} has no line {want!r}: es.md.velocity_seed_offset disagrees with it")

pot, campaign_sha, pot_sha, pot_is_campaigns = check_potential()

# the start configuration: an md/ companion
start = None
try:
    start = read_md_run(md["start"]["md_run"]).companion(md["start"]["companion"])[0]
except Exception as exc:  # noqa: BLE001 -- every refusal is listed, then the launch stops
    refuse(f"start configuration {md['start']['md_run']} {md['start']['companion']}: "
           f"{type(exc).__name__}: {exc}")


# the deck, and the CV files it loads: cv_agi_mh1_<phase>.pt from CV_DIR's
# cv_s_<phase>_metatomic.pt or under the campaign's own name; with no data root and no
# CV_DIR, the released CV file of that name when CV_DIR holds neither
RELEASED_CV = Path(E["ENTROVAMP_DATA"]) / "checkpoints/enhanced_sampling/cv/agi380"


def candidates(name):
    ph = re.fullmatch(r"cv_agi_mh1_([a-z]+)\.pt", name)
    cands = [Path(E["ES_CV_DIR"]) / f"cv_s_{ph.group(1)}_metatomic.pt"] if ph else []
    cands.append(Path(E["ES_CV_DIR"]) / name)
    if (E.get("ES_DATA_IS_RELEASED") == "1" and not E.get("CV_DIR")
            and not any(c.is_file() for c in cands)):
        cands.append(RELEASED_CV / name)
    return cands


deck = find_deck(es["decks"][family]) if family is not None else None
cvs = deck_cv_files(deck, candidates, "them")

rundir = check_run_folder(es["arm_prefix"], pot, [pot, start, deck, *cvs.values()])
stop_if_refused()

stage(rundir, inp, deck, cvs)
start_real = Path(start).resolve()
velocity_seed = md["velocity_seed_offset"] + seed
argv = [str(lmp), "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on",
        "neigh", "half", "-in", "es_agi.in", "-var", "seed", str(seed),
        "-var", "plumedfile", deck.name, "-var", "TK", str(md["temperature_K"]),
        "-var", "startfile", str(start_real), "-var", "model", str(pot.absolute()),
        "-var", "nthermo", str(counts["nthermo"]), "-var", "nsteps", str(counts["nsteps"]),
        "-var", "dumpstride", str(counts["dumpstride"])]
commit, dirty = repository_state()
record = {
    "arm": arm, "family": family, "seed": seed, "velocity_seed": velocity_seed,
    "temperature_K": md["temperature_K"], **counts,
    "potential_is_campaigns": pot_is_campaigns, "potential_sha256": pot_sha,
    "campaign_potential_sha256": campaign_sha,
    "dry_run": E["ES_DRY"] == "1", "repository_commit": commit,
    "repository_has_uncommitted_changes": dirty,
    "run_07_md_sh_sha256": sha256("run/07_md.sh"),
    "argv": argv, "cwd": str(rundir),
    **engine_record(lmp),
    "inputs": {
        "es_agi.in": {"from": str(inp.resolve()), "sha256": sha256(rundir / "es_agi.in")},
        deck.name: {"from": str(deck.resolve()), "sha256": sha256(rundir / deck.name)},
        **{n: {"from": str(Path(s).resolve()), "sha256": sha256(rundir / n)}
           for n, s in cvs.items()},
        "startfile": {"from": str(start_real), "sha256": sha256(start_real)},
        "model": {"from": str(pot.absolute()), "sha256": pot_sha,
                  "name": md["potential"]["name"]},
    },
}
(rundir / "launch.json").write_text(json.dumps(record, indent=1) + "\n")
print(f"  {arm}: seed {seed} (velocity seed {velocity_seed}), TK {md['temperature_K']}, "
      f"nthermo {counts['nthermo']}, nsteps {counts['nsteps']}, dump every "
      f"{counts['dumpstride']}", file=sys.stderr)
print(f"  deck {deck} ({record['inputs'][deck.name]['sha256'][:16]}), CV files "
      + ", ".join(f"{n} <- {s}" for n, s in cvs.items()), file=sys.stderr)
print(f"  start {start_real}, potential sha256 {pot_sha[:16]}... ok", file=sys.stderr)
warn_if_not_campaigns(pot_is_campaigns, pot_sha, campaign_sha)
print(rundir)
PY
} | "$PY" - | tail -n 1)" || exit $?

es_launch_engine
