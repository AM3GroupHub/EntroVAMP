# The shared part of every experiment's run/reproduce.sh, sourced (never run): one entry that
# runs the experiment's own run/ steps in order, with a preflight (--check), a dry run and a
# range. It defines functions only. The entry sets HERE (the experiment folder), REPO, RP_PY
# (the interpreter its steps use) and RP_PY_HOW, defines
#
#   rp_head      the first lines of --help: what the experiment reproduces
#   rp_options   optional: rp_option for each option of its own
#   rp_declare   rp_step / rp_skip for every step script, then per route rp_route, rp_cmd
#                (and rp_env, rp_mkdir for the last rp_cmd), rp_note
#   rp_check_<step>  optional, one per step (the script's name without .sh): its
#                prerequisites, through rp_ok / rp_missing and the probes below
#   RP_EXAMPLE_STEP  optional: the step --help gives as the --from/--to example (default:
#                the first route's last step)
#
# and ends with `rp_main "$@"`. A copy of an experiment folder under experiments/ finds this
# file at the same place, $HERE/../../scripts/. Every step runs from the caller's folder,
# as `bash <experiment>/run/<step>.sh`, so a relative path in a variable or an argument
# means what it means to the caller, as when the step is run by hand.

RP_CALLER="$PWD"
RP_US=$'\x1f'                      # joins a command's words in one string
RP_RELEASED="$REPO/data/released"  # the released enhanced-sampling set, when in the clone

declare -gA RP_STEP_WHAT=() RP_STEP_NEEDS=() RP_STEP_COST=() RP_OPT=() RP_ROUTE_DESC=() \
    RP_NOTE=() RP_SEEN=() RP_WHOLE=()
declare -ga RP_STEPS=() RP_SKIPS=() RP_OPT_NAMES=() RP_OPT_HELP=() RP_ROUTES=() \
    RP_C_ROUTE=() RP_C_STEP=() RP_C_ARGS=() RP_C_ENV=() RP_C_MKDIR=() RP_C_APPLIED=() RP_SEL=()
RP_ROUTE="" RP_MISSING=0 RP_NOK=0

rp_step() {    # <step> <what> <needs> <cost>: one step script, run/<step>.sh
    RP_STEPS+=("$1"); RP_STEP_WHAT[$1]="$2"; RP_STEP_NEEDS[$1]="$3"; RP_STEP_COST[$1]="$4"
}
rp_skip() { RP_SKIPS+=("$1.sh: $2"); }          # <step> <why>: a step no route runs
rp_option() {  # <name> <default> <help line>: --<name> VALUE, read as ${RP_OPT[<name>]}
    RP_OPT_NAMES+=("$1"); RP_OPT[$1]="$2"; RP_OPT_HELP+=("$3")
}
rp_route() { RP_ROUTES+=("$1"); RP_ROUTE_DESC[$1]="$2"; RP_CUR_ROUTE="$1"; }
rp_cmd() {     # <step> [args...]: run/<step>.sh with these arguments, in the current route
    local step="$1" a joined=""; shift
    for a in "$@"; do joined+="$a$RP_US"; done
    RP_C_ROUTE+=("$RP_CUR_ROUTE"); RP_C_STEP+=("$step"); RP_C_ARGS+=("$joined")
    RP_C_ENV+=(""); RP_C_MKDIR+=(""); RP_C_APPLIED+=("")
}
rp_env() {     # <NAME> <value>: in the environment of the last rp_cmd only
    local i=$((${#RP_C_STEP[@]} - 1))
    RP_C_ENV[$i]+="$1=$2$RP_US"
}
rp_mkdir() { local i=$((${#RP_C_STEP[@]} - 1)); RP_C_MKDIR[$i]+="$1$RP_US"; }
# <NAME> <value>: rp_env for a variable the caller left unset, said at the start of a run
rp_default() { rp_env "$1" "$2"; rp_applied "$1=$(rp_show "$2") (you left $1 unset)"; }
# <text>: a default the last rp_cmd applies, said at the start of a run
rp_applied() { local i=$((${#RP_C_STEP[@]} - 1)); RP_C_APPLIED[$i]+="$1$RP_US"; }
rp_note() { RP_NOTE[$RP_CUR_ROUTE]="$1"; }       # printed after the route's last step
# <step>: when every stage of the current route is selected, run/<step>.sh alone runs the
# route (a script that runs those steps itself)
rp_whole() { RP_WHOLE[$RP_CUR_ROUTE]="$1"; }

rp_num() { local n="${1%%_*}"; printf '%d' "$((10#$n))"; }

rp_selected() {   # <step>: true when the selected stages run it
    local i
    for i in "${RP_SEL[@]}"; do [ "${RP_C_STEP[$i]}" = "$1" ] && return 0; done
    return 1
}

rp_stage_env() {  # <step> <array name>: the env assignments of the step's selected stage
    local -n out_ref="$2"
    local i
    out_ref=()
    for i in "${RP_SEL[@]}"; do
        if [ "${RP_C_STEP[$i]}" = "$1" ]; then
            IFS="$RP_US" read -r -a out_ref <<< "${RP_C_ENV[$i]}"
            return
        fi
    done
}

# a path as the commands print it: relative to the caller's folder when inside it
rp_rel() {
    case "$1" in
        "$RP_CALLER") printf '.' ;;
        "$RP_CALLER"/*) printf '%s' "${1#"$RP_CALLER"/}" ;;
        *) printf '%s' "$1" ;;
    esac
}
rp_show() {
    local w="$1"
    case "$w" in
        [A-Z]*=*) w="${w%%=*}=$(rp_rel "${w#*=}")" ;;
        *) w="$(rp_rel "$w")" ;;
    esac
    case "$w" in *[[:space:]\'\"\$\\]*) printf '%q' "$w" ;; *) printf '%s' "$w" ;; esac
}

rp_cmdline() {    # <stage index>: the command as printed
    local i="$1" w line="" envs args
    IFS="$RP_US" read -r -a envs <<< "${RP_C_ENV[$i]}"
    IFS="$RP_US" read -r -a args <<< "${RP_C_ARGS[$i]}"
    for w in ${envs[@]+"${envs[@]}"}; do line+="$(rp_show "$w") "; done
    line+="bash $(rp_show "$HERE/run/${RP_C_STEP[$i]}.sh")"
    for w in ${args[@]+"${args[@]}"}; do line+=" $(rp_show "$w")"; done
    printf '%s' "$line"
}

rp_help() {
    local r i nums o example="${RP_EXAMPLE_STEP:-}"
    # the --from/--to example: the entry's RP_EXAMPLE_STEP, else its first route's last step
    if [ -z "$example" ]; then
        for i in "${!RP_C_STEP[@]}"; do
            [ "${RP_C_ROUTE[$i]}" = "${RP_ROUTES[0]}" ] && example="${RP_C_STEP[$i]}"
        done
    fi
    rp_head
    printf 'usage: bash %s [--check | --dry-run | --no-check] [--route R] [--from N] [--to N]' \
        "$(rp_show "$HERE/run/reproduce.sh")"
    for o in ${RP_OPT_NAMES[@]+"${RP_OPT_NAMES[@]}"}; do printf ' [--%s V]' "$o"; done
    printf '\n'
    echo "  --check: one line per prerequisite (ok / missing: what -- how), exit 0 only if all are there"
    echo "  (the default when one is missing); --dry-run: print the commands, run nothing; --no-check: no"
    echo "  preflight (each step still checks its inputs); --from/--to: a step ($example), or a number (all its steps)"
    echo "exit: 0 done, 1 a prerequisite missing, 2 a bad argument; else the failing step's status"
    for o in ${RP_OPT_HELP[@]+"${RP_OPT_HELP[@]}"}; do echo "  $o"; done
    for r in "${RP_ROUTES[@]}"; do
        nums=""
        for i in "${!RP_C_STEP[@]}"; do
            [ "${RP_C_ROUTE[$i]}" = "$r" ] && nums+=" ${RP_C_STEP[$i]}"
        done
        printf 'route %-8s%s: %s\n' "$r" "$nums" "${RP_ROUTE_DESC[$r]}"
    done
    for r in "${RP_STEPS[@]}"; do
        printf '  %-18s %s [%s; %s]\n' "$r.sh" "${RP_STEP_WHAT[$r]}" "${RP_STEP_NEEDS[$r]}" \
            "${RP_STEP_COST[$r]}"
    done
    for r in ${RP_SKIPS[@]+"${RP_SKIPS[@]}"}; do echo "  not run here: $r"; done
    if declare -F rp_tail > /dev/null; then rp_tail; fi
}

rp_ok() {
    [ -z "${RP_SEEN[$1]:-}" ] || return 0
    RP_SEEN[$1]=1; RP_NOK=$((RP_NOK + 1))
    printf 'ok       %s\n' "$1"
}
rp_missing() {    # <what> <how>
    [ -z "${RP_SEEN[$1]:-}" ] || return 0
    RP_SEEN[$1]=1; RP_MISSING=$((RP_MISSING + 1))
    printf 'missing: %s -- %s\n' "$1" "$2"
}

rp_have_py() {    # the steps' interpreter imports the package (checked once)
    if [ -z "${RP_PY_OK:-}" ]; then
        if "$RP_PY" -c 'import entrovamp, yaml, torch' > /dev/null 2>&1; then RP_PY_OK=1; else RP_PY_OK=0; fi
    fi
    [ "$RP_PY_OK" = 1 ]
}

rp_check_python() {
    if rp_have_py; then
        rp_ok "the steps' Python ($RP_PY) imports entrovamp and torch"
    else
        rp_missing "the steps' Python ($RP_PY) imports entrovamp and torch" "$RP_PY_HOW"
    fi
}

rp_var() {        # <NAME> <what> <how> [file|exec|dir]: a variable, set (and what it names)
    local name="$1" what="$1: $2" how="$3" kind="${4:-}" v="${!1:-}"
    if [ -z "$v" ]; then rp_missing "$what" "$how"; return 1; fi
    case "$kind" in
        file) [ -f "$v" ] || { rp_missing "$what ($name=$v is not a file)" "$how"; return 1; } ;;
        exec) [ -f "$v" ] && [ -x "$v" ] || { rp_missing "$what ($name=$v is not an executable file)" "$how"; return 1; } ;;
        dir)  [ -d "$v" ] || { rp_missing "$what ($name=$v is not a folder)" "$how"; return 1; } ;;
    esac
    rp_ok "$what"
}

rp_plumed() {     # ENTROVAMP_PLUMED: an executable plumed whose metatomic module is on
    local how="bash env/setup_env.sh builds it; export ENTROVAMP_PLUMED=<its plumed>"
    local v="${ENTROVAMP_PLUMED:-}"
    if [ -n "$v" ] && [ -f "$v" ] && [ -x "$v" ] && ! "$v" config module metatomic > /dev/null 2>&1; then
        rp_missing "ENTROVAMP_PLUMED: a plumed with the metatomic module ($v config module metatomic fails)" "$how"
        return 1
    fi
    rp_var ENTROVAMP_PLUMED "a plumed with the metatomic module" "$how" exec
}

rp_probe() {      # scripts/reproduce_probe.py <args>: its ok / missing lines, forwarded
    local line kind what how
    rp_have_py || return 0
    while IFS=$'\t' read -r kind what how; do
        case "$kind" in
            ok) rp_ok "$what" ;;
            missing) rp_missing "$what" "$how" ;;
        esac
    done < <("$RP_PY" "$REPO/scripts/reproduce_probe.py" "$@" 2>&1 || true)
}

rp_gpu() {        # <how>: a CUDA device the steps' Python sees
    rp_have_py || return 0
    rp_probe gpu --how "$1"
}

rp_engine_python() {   # the MD engine's Python, as the launch finds it (es_engine_python)
    local probe
    probe="$(
        CALLER="$RP_CALLER"
        # shellcheck source=es_launch.sh
        source "$REPO/scripts/es_launch.sh"
        [ -z "${ENV_SETUP:-}" ] || ENV_SETUP="$(es_abs "$ENV_SETUP")"
        es_engine_python
        printf '%s|%s' "$ES_ENGINE_PY_PREFIX" "${ES_ENGINE_PY:-none} (from $ES_ENGINE_PY_FROM)"
    )" || probe="|the probe stopped"
    if [ -n "${probe%%|*}" ]; then
        rp_ok "the engine's Python imports lammps and torch: ${probe#*|}"
    else
        rp_missing "the engine's Python imports lammps and torch" \
            "name it with MLIAPPY_PYTHON in ENV_SETUP (docs/env_es.md, The engine's Python); now ${probe#*|}"
        return 1
    fi
}

# The launch's own dry run (scripts/es_launch.sh): every refusal it prints is a missing
# prerequisite, except those matching a pattern given (inputs a step earlier in the
# route writes). A run folder the dry run staged is removed, so the launch finds it new.
rp_launch_check() {   # <step> <arm> <run folder> [<refusal pattern provided earlier>...]
    local step="$1" arm="$2" rundir="$3" existed=0 out rc line msg re skip n=0 refused=0
    shift 3
    local -a envs=()
    rp_stage_env "$step" envs
    [ -e "$rundir" ] && existed=1
    set +e
    out="$(cd "$RP_CALLER" && env ${envs[@]+"${envs[@]}"} bash "$HERE/run/$step.sh" "$arm" --dry-run 2>&1)"
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
        rp_ok "the launch's own dry run (bash run/$step.sh $arm --dry-run) passes"
        if [ "$existed" = 0 ] && [ -d "$rundir" ] && [ ! -L "$rundir" ] \
           && grep -q '"dry_run": true' "$rundir/launch.json" 2>/dev/null; then
            rm -rf -- "$rundir"
        fi
        return 0
    fi
    while IFS= read -r line; do
        case "$line" in "REFUSE: "*) ;; *) continue ;; esac
        refused=1
        msg="${line#REFUSE: }" skip=0
        for re in "$@"; do if [[ "$msg" =~ $re ]]; then skip=1; fi; done
        [ "$skip" = 1 ] && continue
        rp_missing "the launch refuses: $msg" "run/$step.sh's header; docs/env_es.md"
        n=$((n + 1))
    done <<< "$out"
    if [ "$refused" = 0 ]; then
        rp_missing "the launch's own dry run (bash run/$step.sh $arm --dry-run) exits $rc: $(tail -n 1 <<< "$out")" \
            "its output above; docs/env_es.md"
    elif [ "$n" = 0 ]; then
        rp_ok "the launch's own dry run (bash run/$step.sh $arm --dry-run): only inputs of earlier steps are not there yet"
    fi
}

rp_preflight() {  # every prerequisite of the selected stages, once
    local i step done_steps=" "
    RP_MISSING=0 RP_NOK=0
    rp_check_python
    for i in "${RP_SEL[@]}"; do
        step="${RP_C_STEP[$i]}"
        case "$done_steps" in *" $step "*) continue ;; esac
        done_steps+="$step "
        if declare -F "rp_check_$step" > /dev/null; then "rp_check_$step"; fi
    done
}

rp_usage_error() { echo "reproduce.sh: $1 (bash run/reproduce.sh --help)" >&2; exit 2; }

# <the route's stage indices> <bound> <from|to>: the position the bound names, a step number
# (the first stage at or after it, or the last at or before it) or a step name
rp_bound() {
    local -n idx_ref="$1"
    local bound="$2" side="$3" k pick=-1
    for k in "${!idx_ref[@]}"; do
        local s="${RP_C_STEP[${idx_ref[$k]}]}"
        if [[ "$bound" =~ ^[0-9]+$ ]]; then
            if [ "$side" = from ] && [ "$(rp_num "$s")" -ge "$((10#$bound))" ]; then pick="$k"; break; fi
            if [ "$side" = to ] && [ "$(rp_num "$s")" -le "$((10#$bound))" ]; then pick="$k"; fi
        elif [ "$s" = "$bound" ] || [ "$s" = "${bound%.sh}" ]; then
            pick="$k"
            [ "$side" = to ] || break
        fi
    done
    if [ "$pick" = -1 ] && ! [[ "$bound" =~ ^[0-9]+$ ]]; then
        rp_usage_error "route $RP_ROUTE has no step '$bound'"
    fi
    RP_BOUND="$pick"
}

rp_set_mode() {   # <mode> <current>: one of --help, --check, --dry-run
    [ "$2" = run ] || [ "$2" = "$1" ] || rp_usage_error "give one of --help, --check, --dry-run"
}

rp_main() {
    local mode=run from="" to="" check=1 i o r n=0 rc start
    if declare -F rp_options > /dev/null; then rp_options; fi
    while [ $# -gt 0 ]; do
        case "$1" in
            -h|--help) rp_set_mode help "$mode"; mode=help ;;
            --check) rp_set_mode check "$mode"; mode=check ;;
            --dry-run) rp_set_mode dry "$mode"; mode=dry ;;
            --no-check) check=0 ;;
            --route|--from|--to)
                [ $# -ge 2 ] || rp_usage_error "$1 needs a value"
                case "$1" in
                    --route) RP_ROUTE="$2" ;;
                    --from) from="$2" ;;
                    --to) to="$2" ;;
                esac
                shift ;;
            --*)
                o="${1#--}"
                [ -n "${RP_OPT[$o]+x}" ] || rp_usage_error "unknown option $1"
                [ $# -ge 2 ] || rp_usage_error "$1 needs a value"
                RP_OPT[$o]="$2"; shift ;;
            *) rp_usage_error "unknown argument $1" ;;
        esac
        shift
    done
    for o in "$from" "$to"; do
        [[ -z "$o" || "$o" =~ ^[0-9]+$ || "$o" =~ ^[0-9]+_[a-z_]+(\.sh)?$ ]] \
            || rp_usage_error "--from/--to take a step number or a step name, not '$o'"
    done
    rp_declare
    [ -n "$RP_ROUTE" ] || RP_ROUTE="${RP_ROUTES[0]}"
    [ -n "${RP_ROUTE_DESC[$RP_ROUTE]+x}" ] || rp_usage_error "no route '$RP_ROUTE' (${RP_ROUTES[*]})"
    if [ "$mode" = help ]; then rp_help; exit 0; fi
    local -a route=()
    for i in "${!RP_C_STEP[@]}"; do
        [ "${RP_C_ROUTE[$i]}" = "$RP_ROUTE" ] && route+=("$i")
    done
    local lo=0 hi=$((${#route[@]} - 1))
    if [ -n "$from" ]; then rp_bound route "$from" from; lo="$RP_BOUND"; fi
    if [ -n "$to" ]; then rp_bound route "$to" to; hi="$RP_BOUND"; fi
    if [ "$lo" != -1 ] && [ "$hi" != -1 ]; then
        for ((n = lo; n <= hi; n++)); do RP_SEL+=("${route[$n]}"); done
    fi
    [ ${#RP_SEL[@]} -gt 0 ] || rp_usage_error "route $RP_ROUTE has no step in that range"
    local steps=""
    for i in "${RP_SEL[@]}"; do steps+=" ${RP_C_STEP[$i]}"; done
    # what runs: the selected stages, or the route's own whole-route script
    local -a run=("${RP_SEL[@]}")
    local whole="${RP_WHOLE[$RP_ROUTE]:-}" count=0 last=-1 to_end=0
    for i in "${!RP_C_STEP[@]}"; do
        if [ "${RP_C_ROUTE[$i]}" = "$RP_ROUTE" ]; then count=$((count + 1)); last="$i"; fi
    done
    # the route's note is about its end: said only when its last step is selected
    [ "${RP_SEL[-1]}" != "$last" ] || to_end=1
    if [ -n "$whole" ] && [ "${#RP_SEL[@]}" -eq "$count" ]; then
        RP_C_ROUTE+=(""); RP_C_STEP+=("$whole"); RP_C_ARGS+=(""); RP_C_ENV+=(""); RP_C_MKDIR+=("")
        run=("$((${#RP_C_STEP[@]} - 1))")
    fi

    if [ "$mode" = dry ]; then
        echo "reproduce.sh --dry-run: route $RP_ROUTE, steps$steps; the commands, from this folder:"
        for i in "${run[@]}"; do
            if [ -n "${RP_C_MKDIR[$i]}" ]; then
                local d dirs
                IFS="$RP_US" read -r -a dirs <<< "${RP_C_MKDIR[$i]}"
                for d in "${dirs[@]}"; do echo "  mkdir -p $(rp_show "$d")"; done
            fi
            echo "  $(rp_cmdline "$i")"
        done
        [ "$to_end" = 0 ] || [ -z "${RP_NOTE[$RP_ROUTE]:-}" ] || echo "then: ${RP_NOTE[$RP_ROUTE]}"
        exit 0
    fi

    if [ "$mode" = check ] || [ "$check" = 1 ]; then
        echo "reproduce.sh --check: route $RP_ROUTE, steps$steps"
        rp_preflight
        if [ "$RP_MISSING" -gt 0 ]; then
            echo "$RP_MISSING missing, $RP_NOK ok: a full run of these steps needs every one"
            [ "$mode" = check ] || echo "reproduce.sh: nothing was run" >&2
            exit 1
        fi
        echo "every prerequisite is there ($RP_NOK checked)"
        [ "$mode" = run ] || exit 0
    fi

    start=$SECONDS
    local -A said=()
    local -a applied
    local d
    for i in "${RP_SEL[@]}"; do
        IFS="$RP_US" read -r -a applied <<< "${RP_C_APPLIED[$i]}"
        for d in ${applied[@]+"${applied[@]}"}; do
            [ -n "${said[$d]:-}" ] || { echo "reproduce.sh: default for ${RP_C_STEP[$i]}.sh: $d"; said[$d]=1; }
        done
    done
    local k=0 total=${#run[@]} envs args dirs d s
    for i in "${run[@]}"; do
        k=$((k + 1)); s="${RP_C_STEP[$i]}"
        echo "== [$k/$total] $(rp_cmdline "$i"): ${RP_STEP_WHAT[$s]} [${RP_STEP_COST[$s]}]"
        IFS="$RP_US" read -r -a envs <<< "${RP_C_ENV[$i]}"
        IFS="$RP_US" read -r -a args <<< "${RP_C_ARGS[$i]}"
        IFS="$RP_US" read -r -a dirs <<< "${RP_C_MKDIR[$i]}"
        set +e
        (
            cd "$RP_CALLER" || exit 1
            for d in ${dirs[@]+"${dirs[@]}"}; do mkdir -p "$d" || exit 1; done
            exec env ${envs[@]+"${envs[@]}"} bash "$HERE/run/$s.sh" ${args[@]+"${args[@]}"}
        )
        rc=$?
        set -e
        if [ "$rc" -ne 0 ]; then
            if [ "$s" = "$whole" ]; then
                echo "reproduce.sh: stopped at run/$s.sh, exit status $rc (its message is above);" \
                     "rerun it" >&2
            else
                echo "reproduce.sh: stopped at run/$s.sh, exit status $rc (its message is above);" \
                     "rerun from it with --from $s" >&2
            fi
            exit "$rc"
        fi
    done
    [ "$to_end" = 0 ] || [ -z "${RP_NOTE[$RP_ROUTE]:-}" ] || echo "then: ${RP_NOTE[$RP_ROUTE]}"
    echo "reproduce.sh: route $RP_ROUTE, steps$steps done in $((SECONDS - start)) s"
}
