#!/usr/bin/env bash
# The latent campaign's launch step: one AgI metadynamics run with the bias inside the pair
# style (run/08_mliap_latent.sh's model file and deck), from the campaign's start
# configuration, on the campaign's potential and engine (run/md/es_agi_latent.in). Usage:
#
#   bash run/09_md_latent.sh <family>_s<N> [--dry-run]   # family: halpha, path_hcp, path_cubic
#
# NTHERMO steps of unbiased NPT-tri at 380 K with the plain potential (velocity seed
# 95000 + N), reset_timestep 0, `pair_style none`, then the biased model and NSTEPS biased
# steps, dumping every DUMP_STRIDE steps. With the defaults it is the campaign's run. It shares
# every check and the engine call with run/07_md.sh (scripts/es_launch.sh); it reads no CV
# file and no `fix plumed`, but the model file with its build manifest, the deck through
# MLES_DECK, the timestep through MLES_DT_PS, and src/ on the engine's PYTHONPATH (the model
# pickles this package's classes). Transcribed from the latent campaign's launcher, one
# run per call; the model's test
# hooks MLES_HILLS_IN, MLES_FP_LOG and MLES_LATENT_PROBE are refused when set.
#
# ENVIRONMENT: as run/07_md.sh (its header), and
#   LATENT_MODEL         the in-model file (default _mliap_latent/mles_ml380mlp64.pt); its
#                        manifest <file>.json beside it
#   DECK_DIR             default _deck_latent/ (run/08_mliap_latent.sh)
#   ENTROVAMP_POTENTIAL  the plain potential of the thermalisation, also the model's
# CV_DIR is not read.
#
# Cost (campaign, one A100 per run): 10000 thermalisation steps about 460 s, 1000000 biased
# steps about 13 h.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../../scripts/es_launch.sh
source "$REPO/scripts/es_launch.sh"
for v in MLES_HILLS_IN MLES_FP_LOG MLES_LATENT_PROBE; do
    if [ -n "${!v+x}" ]; then
        echo "REFUSE: $v is set ('${!v}'): a test hook of the biased model, not a launch" \
             "option (restart is not supported) -- unset it" >&2
        echo "=== REFUSING ===" >&2
        exit 2
    fi
done
LATENT_MODEL_SET="${LATENT_MODEL:-}"
es_launch_setup "bash run/09_md_latent.sh <family>_s<N> [--dry-run]" "$@"
[ -n "${DECK_DIR:-}" ] || export ES_DECK_DIR=_deck_latent
export ES_DECK_WRITER="bash run/08_mliap_latent.sh"     # the latent decks' writer
if [ -n "$LATENT_MODEL_SET" ]; then
    export ES_LATENT_MODEL="$(es_abs "$LATENT_MODEL_SET")"
else
    export ES_LATENT_MODEL=""
fi
export ES_NTHERMO="${NTHERMO:-10000}" ES_NSTEPS="${NSTEPS:-1000000}"
export ES_DUMP_STRIDE="${DUMP_STRIDE:-100}"
# the engine's Python must also import the model's classes from this checkout
ES_MODEL_IMPORT_ERROR="$(
    es_engine_environment
    if [ -n "$ES_ENGINE_PYTHONHOME" ]; then export PYTHONHOME="$ES_ENGINE_PYTHONHOME"; fi
    export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
    if [ -z "$ES_ENGINE_PY" ]; then
        echo "no engine Python"
    elif ! out="$("$ES_ENGINE_PY" -c 'import entrovamp.models.feature_mliap_mace' 2>&1)"; then
        printf '%s\n' "$out" | grep -v '^\s*$' | tail -n 1
    fi
)" || true
export ES_MODEL_IMPORT_ERROR

RUNDIR="$({ es_launch_py_common; cat <<'PY'
from entrovamp.data import read_md_run

mcfg = yaml.safe_load(open("configs/mliap_latent.yaml"))
launch = mcfg["launch"]
families = launch["decks"]

m = re.fullmatch(r"([a-z_]+)_s([1-9][0-9]*)", arm)
if not m or m.group(1) not in families:
    refuse(f"arm {arm!r} is not <family>_s<N> with family in {sorted(families)}")
    family, seed = None, None
else:
    family, seed = m.group(1), int(m.group(2))

counts = check_counts((("nthermo", "ES_NTHERMO", 0), ("nsteps", "ES_NSTEPS", 1),
                       ("dumpstride", "ES_DUMP_STRIDE", 1)))
lmp = check_engine()
if E.get("ES_MODEL_IMPORT_ERROR"):
    refuse(f"the engine's Python {E.get('ES_ENGINE_PY')} cannot import "
           f"entrovamp.models.feature_mliap_mace with {E['ES_REPO']}/src on its PYTHONPATH "
           f"({E['ES_MODEL_IMPORT_ERROR']}): it needs mace-torch and this package's "
           f"dependencies (docs/env_es.md)")

# the engine input, and the seed rule it carries
inp = Path("run/md/es_agi_latent.in")
want = f"variable        vseed equal {md['velocity_seed_offset']}+${{seed}}"
if want not in inp.read_text().splitlines():
    refuse(f"{inp} has no line {want!r}: es.md.velocity_seed_offset disagrees with it")

pot, campaign_sha, pot_sha, pot_is_campaigns = check_potential()

start = None
try:
    start = read_md_run(md["start"]["md_run"]).companion(md["start"]["companion"])[0]
except Exception as exc:  # noqa: BLE001 -- every refusal is listed, then the launch stops
    refuse(f"start configuration {md['start']['md_run']} {md['start']['companion']}: "
           f"{type(exc).__name__}: {exc}")

# the deck: written by run/08 from the family's deck config
deck = None
if family is not None:
    dcfg = yaml.safe_load(open(Path("configs") / families[family]))
    deck = find_deck(Path(dcfg["out"]).name)

# the model file and its build manifest
model = Path(E["ES_LATENT_MODEL"] or Path(mcfg["out"]))
man, model_sha = None, None
if not model.is_file():
    refuse(f"the in-model file {model} is missing (bash run/08_mliap_latent.sh builds it; "
           f"LATENT_MODEL moves it)")
elif not Path(str(model) + ".json").is_file():
    refuse(f"the in-model file {model} has no build manifest {model}.json beside it")
else:
    man = json.loads(Path(str(model) + ".json").read_text())
    model_sha = sha256(model)
    if man.get("sha256") != model_sha:
        refuse(f"{model} has sha256 {model_sha}, its manifest says {man.get('sha256')}: "
               f"rebuild it (run/08_mliap_latent.sh)")
    # the keys read below; a manifest from an older builder, or edited, lacks one
    lacking = [k for k in ("potential", "runtime_modules_sha256", "labels") if k not in man]
    if "potential" in man and "sha256" not in (man["potential"] or {}):
        lacking.append("potential.sha256")
    if lacking:
        refuse(f"the build manifest {model}.json has no {', '.join(lacking)}: "
               f"scripts/build_feature_mliap.py writes it (bash run/08_mliap_latent.sh "
               f"rebuilds the model and its manifest)")
    if pot_sha is not None and not lacking and man["potential"]["sha256"] != pot_sha:
        refuse(f"the model was built on the potential {man['potential']['sha256'][:16]}..., "
               f"the thermalisation potential is {pot_sha[:16]}...: the campaign ran one "
               f"potential for both")
    pkg = Path(E["ES_REPO"]) / "src" / "entrovamp"
    drift = [mm for mm, h in man.get("runtime_modules_sha256", {}).items()
             if sha256(pkg / mm) != h]
    if drift:
        refuse(f"the package modules the model file's classes live in changed since it was "
               f"built ({drift}); the engine would run this checkout's code: rebuild it "
               f"(run/08_mliap_latent.sh)")
    if deck is not None:
        from entrovamp.cv.deck import parse_deck
        spec = parse_deck(deck)
        bad = [x for x in spec.inputs if x not in man.get("labels", spec.inputs)]
        if bad:
            refuse(f"the deck {deck} declares {bad}, which the model does not compute "
                   f"({man['labels']})")
        if float(spec.metad.temp) != float(md["temperature_K"]):
            refuse(f"TK {md['temperature_K']} != METAD TEMP {spec.metad.temp} of {deck}")

rundir = check_run_folder(launch["run_prefix"], pot, [pot, start, deck, model])
stop_if_refused()

stage(rundir, inp, deck, {})
start_real = Path(start).resolve()
velocity_seed = md["velocity_seed_offset"] + seed
argv = [str(lmp), "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on",
        "neigh", "half", "-in", inp.name, "-var", "seed", str(seed),
        "-var", "TK", str(md["temperature_K"]), "-var", "startfile", str(start_real),
        "-var", "model", str(pot.absolute()), "-var", "biasmodel", str(model.absolute()),
        "-var", "nthermo", str(counts["nthermo"]), "-var", "nsteps", str(counts["nsteps"]),
        "-var", "dumpstride", str(counts["dumpstride"])]
engine_env = {"MLES_DECK": deck.name, "MLES_DT_PS": repr(float(es["md_timestep_ps"])),
              "PYTHONPATH (in front)": str(Path(E["ES_REPO"]).resolve() / "src")}
commit, dirty = repository_state()
rec_engine = engine_record(lmp)
rec_engine["launch_code_sha256"] = {"run/09_md_latent.sh": sha256("run/09_md_latent.sh"),
                                    **{k: v for k, v in rec_engine["launch_code_sha256"].items()
                                       if k != "run/07_md.sh"}}
record = {
    "arm": arm, "family": family, "seed": seed, "velocity_seed": velocity_seed,
    "temperature_K": md["temperature_K"], **counts,
    "potential_is_campaigns": pot_is_campaigns, "potential_sha256": pot_sha,
    "campaign_potential_sha256": campaign_sha,
    "dry_run": E["ES_DRY"] == "1", "repository_commit": commit,
    "repository_has_uncommitted_changes": dirty,
    "argv": argv, "cwd": str(rundir), "engine_env": engine_env,
    **rec_engine,
    "inputs": {
        "es_agi_latent.in": {"from": str(inp.resolve()), "sha256": sha256(rundir / inp.name)},
        deck.name: {"from": str(deck.resolve()), "sha256": sha256(rundir / deck.name)},
        "startfile": {"from": str(start_real), "sha256": sha256(start_real)},
        "model": {"from": str(pot.absolute()), "sha256": pot_sha,
                  "name": md["potential"]["name"]},
        "biasmodel": {"from": str(model.absolute()), "sha256": model_sha,
                      "manifest": man, "archived_sha256": mcfg["archived"]["sha256"]},
    },
}
(rundir / "launch.json").write_text(json.dumps(record, indent=1) + "\n")
(rundir / "engine_env.sh").write_text(
    f"export MLES_DECK={engine_env['MLES_DECK']}\n"
    f"export MLES_DT_PS={engine_env['MLES_DT_PS']}\n")
print(f"  {arm}: seed {seed} (velocity seed {velocity_seed}), TK {md['temperature_K']}, "
      f"nthermo {counts['nthermo']}, nsteps {counts['nsteps']}, dump every "
      f"{counts['dumpstride']}", file=sys.stderr)
print(f"  deck {deck} -> MLES_DECK={deck.name}, MLES_DT_PS={engine_env['MLES_DT_PS']}",
      file=sys.stderr)
print(f"  model {model} (sha256 {model_sha[:16]}..., CVs {man['labels']}), start "
      f"{start_real}, potential sha256 {pot_sha[:16]}... ok", file=sys.stderr)
warn_if_not_campaigns(pot_is_campaigns, pot_sha, campaign_sha)
print(rundir)
PY
} | "$PY" - | tail -n 1)" || exit $?

# the engine's own variables, in its subshell (scripts/es_launch.sh es_launch_engine)
es_launch_engine_extra_env() {
    # shellcheck disable=SC1091
    source "$RUNDIR/engine_env.sh"
    export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
}
es_launch_engine
