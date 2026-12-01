# The shared part of the enhanced-sampling launch steps, sourced (never run) by both
# es_agi's run/07_md.sh, run/09_md_latent.sh and run/08_mliap_latent.sh.
# It defines functions only; a launch script calls them in this order:
#
#   es_launch_setup "<usage>" "$@"   data root, absolute paths, cd to the experiment,
#                                    arm and --dry-run, required variables, ENV_SETUP
#   { es_launch_py_common; cat <<'PY' ... PY } | "$PY" -
#                                    the checks and the staging (common part, then the
#                                    experiment's own)
#   es_launch_engine                 the dry-run exit, or the engine in its subshell
#
# Set by the caller before es_launch_setup: HERE (the experiment folder), REPO.

# a relative path in the environment is relative to the caller's folder
es_abs() { case "$1" in /*|"") printf '%s' "$1" ;; *) printf '%s' "$CALLER/$1" ;; esac; }

es_launch_setup() {
    local usage="$1" v refuse=0
    shift
    CALLER="$PWD"
    # the data root first, before any path is resolved or anything staged; with none set
    # (a clone), the released set in the repository is the data root, and the CV files a
    # deck loads may come from it (ES_DATA_IS_RELEASED)
    export ES_DATA_IS_RELEASED=0
    if [ -z "${ENTROVAMP_DATA:-}" ]; then
        export ENTROVAMP_DATA="$REPO/data/released" ES_DATA_IS_RELEASED=1
        echo "no data root: the released set in the repository (data/released/) is the" \
             "data root; the output folder is checked against it" >&2
    fi
    # a mistyped data root would protect nothing
    if [ ! -d "$(es_abs "$ENTROVAMP_DATA")" ]; then
        echo "REFUSE: ENTROVAMP_DATA=$ENTROVAMP_DATA is not an existing directory: the" \
             "output folder is checked against the data root, and a mistyped one would" \
             "leave the real one unprotected; with no data root, set it to any existing" \
             "folder of your own that is not the output root" >&2
        echo "=== REFUSING ===" >&2
        exit 2
    fi
    for v in ENTROVAMP_LMP ENTROVAMP_POTENTIAL RUNS_OUT ENV_SETUP CV_DIR DECK_DIR \
             ENTROVAMP_DATA ENTROVAMP_MD ENTROVAMP_LINK_ES_RUNS_ROOT ENTROVAMP_LINK_ES_REPO_ROOT; do
        [ -z "${!v:-}" ] || export "$v=$(es_abs "${!v}")"
    done
    case "${ENTROVAMP_PY:-}" in */*) ENTROVAMP_PY="$(es_abs "$ENTROVAMP_PY")" ;; esac
    cd "$HERE"
    PY="${ENTROVAMP_PY:-python}"

    ARM="${1:-}"
    DRY=0
    if [ "${2:-}" = "--dry-run" ]; then
        DRY=1
    elif [ -n "${2:-}" ]; then
        echo "REFUSE: unknown argument '$2' (only --dry-run)" >&2; exit 2
    fi
    [ -n "$ARM" ] || { echo "REFUSE: no arm; usage: $usage" >&2; refuse=1; }
    for v in ENTROVAMP_LMP ENTROVAMP_POTENTIAL RUNS_OUT; do
        [ -n "${!v:-}" ] || { echo "REFUSE: $v not set (see this script's header)" >&2; refuse=1; }
    done
    [ "$refuse" = 0 ] || { echo "=== REFUSING ===" >&2; exit 2; }
    if [ -n "${ENV_SETUP:-}" ] && [ ! -f "$ENV_SETUP" ]; then
        echo "REFUSE: ENV_SETUP=$ENV_SETUP is not a file" >&2; exit 2
    fi

    export ES_ARM="$ARM" ES_DRY="$DRY" ES_REPO="$REPO"
    export ES_CV_DIR="${CV_DIR:-_check}" ES_DECK_DIR="${DECK_DIR:-_deck}"
    es_engine_python
}

# The engine's Python (docs/env_es.md, "The engine's Python"): the caller's PYTHONHOME,
# PYTHONPATH and VIRTUAL_ENV are dropped and ENV_SETUP is sourced; the engine's Python is
# then PYTHONHOME, else MLIAPPY_PYTHON (PYTHONHOME exported as its sys.prefix), else the
# first python3 on PATH; it must import lammps and torch and match the engine's libpython.
# es_engine_python exports the result as ES_ENGINE_PY* (ES_ENV_SETUP_STOPPED: ENV_SETUP
# stopped the probe's shell; ES_CALLER_PY_DROPPED: the caller's names dropped).

# the engine's environment, in a subshell; ENV_SETUP is sourced with set +e +u +o pipefail
# (it may read unset variables), its output to stderr, then set -u is restored
es_engine_environment() {
    unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
    set +e +u +o pipefail
    # shellcheck disable=SC1090
    if [ -n "${ENV_SETUP:-}" ]; then source "$ENV_SETUP" >&2; fi
    set +e -u +o pipefail
}

ES_PROBE_END="es_engine_python: end of probe"

es_engine_python() {
    local probe="" probe_rc=0 v
    # names only, for launch.json
    ES_CALLER_PY_DROPPED=""
    for v in PYTHONHOME PYTHONPATH VIRTUAL_ENV; do
        [ -z "${!v+x}" ] || ES_CALLER_PY_DROPPED="${ES_CALLER_PY_DROPPED:+$ES_CALLER_PY_DROPPED }$v"
    done
    # do not write `probe="$(...)" || ...`: inside an || list bash ignores ENV_SETUP's set -e
    set +e
    probe="$(
        es_engine_environment
        interp="" from="" home="" err="" out="" prefix="" version=""
        if [ -n "${PYTHONHOME:-}" ]; then
            home="$PYTHONHOME"
            if [ -n "${MLIAPPY_PYTHON:-}" ]; then
                interp="$MLIAPPY_PYTHON" from="PYTHONHOME and MLIAPPY_PYTHON"
            else
                interp="$PYTHONHOME/bin/python3" from="PYTHONHOME"
            fi
        elif [ -n "${MLIAPPY_PYTHON:-}" ]; then
            interp="$MLIAPPY_PYTHON" from="MLIAPPY_PYTHON"
            home="$("$interp" -c 'import sys; print(sys.prefix)' 2>/dev/null)" || home=""
            [ -z "$home" ] || export PYTHONHOME="$home"
        else
            interp="$(command -v python3 2>/dev/null)" || interp=""
            from="python3 on PATH, the engine's own default"
        fi
        if [ -z "$interp" ]; then
            err="no python3 on the engine's PATH"
        elif out="$("$interp" -c 'import sys, lammps, torch; print(sys.prefix); print(sys.version.split()[0])' 2>&1)"; then
            prefix="$(printf '%s\n' "$out" | sed -n 1p)"
            version="$(printf '%s\n' "$out" | sed -n 2p)"
        else
            err="$(printf '%s\n' "$out" | grep -v '^\s*$' | tail -n 1)"
            [ -n "$err" ] || err="it exits non-zero"
        fi
        printf '%s\n' "$interp" "$from" "$home" "$err" "$prefix" "$version" "$ES_PROBE_END"
    )"
    probe_rc=$?
    set -e
    ES_ENGINE_PY="" ES_ENGINE_PY_FROM="" ES_ENGINE_PYTHONHOME="" ES_ENGINE_PY_ERROR=""
    ES_ENGINE_PY_PREFIX="" ES_ENGINE_PY_VERSION="" ES_ENV_SETUP_STOPPED=""
    {
        IFS= read -r ES_ENGINE_PY || true
        IFS= read -r ES_ENGINE_PY_FROM || true
        IFS= read -r ES_ENGINE_PYTHONHOME || true
        IFS= read -r ES_ENGINE_PY_ERROR || true
        IFS= read -r ES_ENGINE_PY_PREFIX || true
        IFS= read -r ES_ENGINE_PY_VERSION || true
        IFS= read -r v || v=""
    } <<< "$probe"
    if [ "$v" != "$ES_PROBE_END" ]; then
        # the subshell stopped before its end: ENV_SETUP exited or failed under set -e
        ES_ENV_SETUP_STOPPED="$probe_rc"
        ES_ENGINE_PY="" ES_ENGINE_PY_PREFIX=""
    fi
    export ES_ENGINE_PY ES_ENGINE_PY_FROM ES_ENGINE_PYTHONHOME ES_ENGINE_PY_ERROR \
           ES_ENGINE_PY_PREFIX ES_ENGINE_PY_VERSION ES_ENV_SETUP_STOPPED ES_CALLER_PY_DROPPED
}

# The common Python of the checks and the staging; every check adds to `refusals`, and
# stop_if_refused() lists them and exits 2 before anything is staged.
es_launch_py_common() {
    cat <<'PY'
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

E = os.environ
refusals: list[str] = []


def refuse(msg: str) -> None:
    refusals.append(msg)


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


es = yaml.safe_load(open("system.yaml"))["es"]
md = es["md"]
arm = E["ES_ARM"]


def check_counts(spec) -> dict:
    """spec: (launch.json key, ES_ variable, lowest value) per step count."""
    counts = {}
    for key, var, lo in spec:
        v = E[var]
        if not re.fullmatch(r"[0-9]+", v) or int(v) < lo:
            refuse(f"{var[3:]}={v!r} must be an integer >= {lo}")
        else:
            counts[key] = int(v)
    return counts


def check_engine() -> Path:
    lmp = Path(E["ENTROVAMP_LMP"])
    if not (lmp.is_file() and os.access(lmp, os.X_OK)):
        refuse(f"ENTROVAMP_LMP={lmp} is not an executable file")
    check_engine_python(lmp)
    return lmp


#: where the engine's Python is named, said in every refusal about it
NAME_IT = ("set MLIAPPY_PYTHON to the Python the engine was built against (the one whose "
           "site-packages hold lammps and torch), or PYTHONHOME to its prefix, in ENV_SETUP "
           "(MLIAPPY_PYTHON exported by the caller works too; a PYTHONHOME of the caller is "
           "dropped)")


def engine_libpython(lmp: Path, why: list | None = None):
    """The libpythonX.Y the engine links (readelf -d), or None when that cannot be read
    (no readelf, not an ELF file, no libpython among its NEEDED entries); the reason is
    appended to ``why`` when given."""
    try:
        out = subprocess.run(["readelf", "-d", str(lmp)], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        if why is not None:
            why.append(f"readelf could not be run ({type(exc).__name__})")
        return None
    m = re.search(r"\(NEEDED\)\s+Shared library: \[(libpython(\d+\.\d+)[^\]]*)\]", out)
    if not m and why is not None:
        why.append("no libpython among the engine's NEEDED entries" if "(NEEDED)" in out
                   else "readelf -d lists no NEEDED entries (not a dynamic ELF file)")
    return (m.group(1), m.group(2)) if m else None


def engine_links(lmp: Path) -> str:
    """For launch.json: the libpython the engine links, or "not read: <why>"."""
    why: list[str] = []
    links = engine_libpython(lmp, why)
    return links[0] if links else f"not read: {why[0]}"


def check_engine_python(lmp: Path) -> None:
    """The engine's Python (es_engine_python in scripts/es_launch.sh): ENV_SETUP must
    not stop the shell it is sourced in; the interpreter must import lammps and torch;
    its version must be the libpython's the engine links, when that can be read."""
    if E.get("ES_ENV_SETUP_STOPPED"):
        refuse(f"ENV_SETUP={E.get('ENV_SETUP')} stopped the shell it was sourced in (exit "
               f"status {E['ES_ENV_SETUP_STOPPED']}) before the engine's Python could be "
               f"checked: a script that is sourced must not exit, nor leave `set -e` on "
               f"with a command that then fails")
        return
    default = E.get("ES_ENGINE_PY_FROM", "").startswith("python3 on PATH")
    if not E.get("ES_ENGINE_PY_PREFIX"):
        home = E.get("ES_ENGINE_PYTHONHOME") or "not set"
        what = (f"the engine's Python {E['ES_ENGINE_PY']} (from {E['ES_ENGINE_PY_FROM']}, "
                f"PYTHONHOME {home})" if E.get("ES_ENGINE_PY") else
                "the engine's Python (none: neither MLIAPPY_PYTHON nor PYTHONHOME after "
                "ENV_SETUP, and no python3 on PATH)")
        why = ("; the engine might still fall back to its build-time prefix, which this "
               "script cannot see, so it asks you to name the Python" if default else "")
        refuse(f"{what} cannot import lammps and torch "
               f"({E.get('ES_ENGINE_PY_ERROR') or 'the check printed nothing'}){why}: "
               f"{NAME_IT}")
        return
    links = engine_libpython(lmp)
    have = ".".join(E["ES_ENGINE_PY_VERSION"].split(".")[:2])
    if links and links[1] != have:
        refuse(f"the engine {lmp} links {links[0]}, but the engine's Python "
               f"{E['ES_ENGINE_PY']} (from {E['ES_ENGINE_PY_FROM']}) is Python "
               f"{E['ES_ENGINE_PY_VERSION']}: {NAME_IT}")


def check_potential():
    """The potential: named by checksum, never shipped. STRICT by default; a file of
    your own only through ENTROVAMP_POTENTIAL_SHA256, which must be that file's
    sha256. Returns (path, campaign sha256, its sha256, is the campaign's)."""
    pot = Path(E["ENTROVAMP_POTENTIAL"])
    campaign_sha = md["potential"]["sha256"]
    own_sha = E.get("ENTROVAMP_POTENTIAL_SHA256", "")
    pot_sha, pot_is_campaigns = None, None
    if own_sha and not re.fullmatch(r"[0-9a-f]{64}", own_sha):
        refuse(f"ENTROVAMP_POTENTIAL_SHA256={own_sha!r} is not a sha256 (64 lower-case hex)")
    if not pot.is_file():
        refuse(f"ENTROVAMP_POTENTIAL={pot} is not a file")
    else:
        pot_sha = sha256(pot)
        pot_is_campaigns = pot_sha == campaign_sha
        if own_sha and pot_sha != own_sha:
            refuse(f"ENTROVAMP_POTENTIAL={pot} has sha256 {pot_sha}, not "
                   f"ENTROVAMP_POTENTIAL_SHA256={own_sha}: that variable accepts exactly the "
                   f"file whose checksum it names")
        elif not own_sha and not pot_is_campaigns:
            refuse(f"ENTROVAMP_POTENTIAL={pot} has sha256 {pot_sha}; system.yaml "
                   f"es.md.potential.sha256 is {campaign_sha} "
                   f"({md['potential']['name']}, {md['potential']['file']}). For an export of "
                   f"your own, set ENTROVAMP_POTENTIAL_SHA256={pot_sha} (the run is then not "
                   f"the campaign's)")
    return pot, campaign_sha, pot_sha, pot_is_campaigns


def find_deck(name: str):
    deck = Path(E["ES_DECK_DIR"]) / name
    if not deck.is_file():
        refuse(f"deck {deck} missing ({E.get('ES_DECK_WRITER', 'bash run/04_deck.sh')} "
               f"writes it; DECK_DIR moves it)")
        return None
    return deck


def deck_cv_files(deck, candidates, them: str) -> dict:
    """The CV files the deck loads (MODEL=, outside comments), each found in CV_DIR
    under one of ``candidates(name)``; ``them`` is the pronoun of the refusal."""
    cvs = {}
    if deck is None:
        return cvs
    models = [mm.group(1) for line in deck.read_text().splitlines()
              if not line.lstrip().startswith("#")
              for mm in re.finditer(r"\bMODEL=(\S+)", line)]
    if not models:
        refuse(f"deck {deck} loads no MODEL=")
    for name in models:
        # a bare file name only: it is joined to CV_DIR and to the run folder
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            refuse(f"the deck {deck} loads MODEL={name}: only a bare file name is "
                   f"accepted (it is looked up in CV_DIR and copied into the run folder)")
            continue
        cands = candidates(name)
        have = [c for c in cands if c.is_file()]
        if len(have) == 1:
            cvs[name] = have[0]
        elif not have:
            refuse(f"the deck loads {name}; none of {[str(c) for c in cands]} exists "
                   f"(CV_DIR names the folder that holds {them})")
        else:
            refuse(f"the deck loads {name}; both {[str(c) for c in have]} exist in "
                   f"CV_DIR: ambiguous, point CV_DIR at a folder with one of them")
    return cvs


def _guard():
    """scripts/es_output_guard.py, the output-folder guard check C uses too."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "es_output_guard", Path(E["ES_REPO"]) / "scripts" / "es_output_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_run_folder(prefix: str, pot: Path, inputs) -> Path:
    """Where the run goes (scripts/es_output_guard.py): never into a read-only archive
    (the data root and the source roots as whole trees, md/, the potential's real
    folder, every folder an input is reached through by a link), never into the
    repository but experiments/<experiment>/_runs/; never through a link, never into
    a non-empty folder."""
    out = Path(os.path.normpath(Path(E["RUNS_OUT"]).absolute()))
    rundir = out / f"{prefix}{arm}"
    for r in _guard().output_refusals(out, rundir, E["ES_REPO"], E, pot, inputs):
        refuse(r)
    if rundir.is_symlink():
        refuse(f"run folder {rundir} is a link (to {os.path.realpath(rundir)}): the run "
               f"would be staged wherever it points; remove it or choose another RUNS_OUT")
    elif rundir.exists() and (not rundir.is_dir() or any(rundir.iterdir())):
        refuse(f"run folder {rundir} exists and is not empty")
    return rundir


def stop_if_refused() -> None:
    if refusals:
        for r in refusals:
            print(f"REFUSE: {r}", file=sys.stderr)
        print("=== REFUSING ===", file=sys.stderr)
        sys.exit(2)


def stage(rundir: Path, inp: Path, deck: Path, cvs: dict) -> None:
    """The input, the deck and the CV files under the names the deck loads."""
    rundir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(inp, rundir / inp.name)
    shutil.copyfile(deck, rundir / deck.name)
    for name, src in cvs.items():
        shutil.copyfile(src, rundir / name)


def repository_state():
    """(commit, has uncommitted changes) of the repository, (None, None) outside git."""
    repo = Path(E["ES_REPO"]).resolve()
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain",
                                     "--untracked-files=no"], capture_output=True,
                                    text=True, check=True).stdout.strip())
    except Exception:  # noqa: BLE001 -- not a git checkout: the record says so
        commit, dirty = None, None
    return commit, dirty


def engine_record(lmp: Path) -> dict:
    """The engine and the environment it runs under, so two launches can be shown to
    have used the same ones."""
    repo = Path(E["ES_REPO"])
    return {
        "engine": {"path": str(lmp), "real_path": os.path.realpath(lmp), "sha256": sha256(lmp)},
        "env_setup": ({"path": E["ENV_SETUP"], "sha256": sha256(E["ENV_SETUP"])}
                      if E.get("ENV_SETUP") else None),
        # the interpreter the engine's embedded Python is set from, and the PYTHONHOME
        # the engine is started with (None: not set, the engine's own default)
        "engine_python": {"interpreter": E["ES_ENGINE_PY"], "from": E["ES_ENGINE_PY_FROM"],
                          "pythonhome": E["ES_ENGINE_PYTHONHOME"] or None,
                          "sys_prefix": E["ES_ENGINE_PY_PREFIX"],
                          "version": E["ES_ENGINE_PY_VERSION"],
                          # the libpython the engine links, or "not read: <why>"
                          "engine_links": engine_links(lmp),
                          # the caller's variables not passed on: names only, no values
                          "caller_variables_dropped": E["ES_CALLER_PY_DROPPED"].split()},
        # the launch code itself: the script and this shared file
        "launch_code_sha256": {"run/07_md.sh": sha256("run/07_md.sh"),
                               "scripts/es_launch.sh": sha256(repo / "scripts" / "es_launch.sh")},
    }


def warn_if_not_campaigns(pot_is_campaigns, pot_sha, campaign_sha) -> None:
    if not pot_is_campaigns:
        print(f"WARNING: the potential is NOT the campaign's (sha256 {pot_sha}, the campaign's "
              f"{campaign_sha}); accepted through ENTROVAMP_POTENTIAL_SHA256, and launch.json "
              f"records potential_is_campaigns: false", file=sys.stderr)
PY
}

# The dry-run exit, or the engine in a subshell: output in <run folder>/<arm>.out, exit
# status in <arm>.rc and as the script's own.
es_launch_engine() {
    local rc
    readarray -t ARGV < <("$PY" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["argv"]))' "$RUNDIR/launch.json")
    echo "  run folder $RUNDIR"
    echo "  engine: (cd $RUNDIR && ${ARGV[*]})"
    if [ "$DRY" = 1 ]; then
        echo "=== dry run: staged and recorded, not launched ==="
        exit 0
    fi
    set +e
    (
        # the check's environment, sourced in the same folder so relative paths agree
        es_engine_environment
        cd "$RUNDIR"
        if [ -n "$ES_ENGINE_PYTHONHOME" ]; then export PYTHONHOME="$ES_ENGINE_PYTHONHOME"; fi
        # a launch script's own engine variables, when it defines them
        if declare -F es_launch_engine_extra_env > /dev/null; then es_launch_engine_extra_env; fi
        export OMP_NUM_THREADS=1
        # one process, no mpirun: the engine is built BUILD_MPI=OFF
        exec "${ARGV[@]}"
    ) > "$RUNDIR/$ARM.out" 2>&1
    rc=$?
    set -e
    echo "$rc" > "$RUNDIR/$ARM.rc"
    echo "=== $ARM: engine exited $rc (log $RUNDIR/lmp.log, output $RUNDIR/$ARM.out) ==="
    exit "$rc"
}
