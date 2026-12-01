# The own-data mode of the entropy experiments' steps, sourced (never run) by their run/
# 02_train.sh, 02_encode.sh, 03_analyze.sh, 04_diagnose.sh and 04_svib.sh. With OWN_DATA=1:
#
#   inputs   your trajectories under $ENTROVAMP_DATA, under the names the train configs and
#            system.yaml give; the frames a model is trained on are the frames it is encoded
#            and analysed on (each train config's `data` block)
#   models   02_train.sh records the checkpoint each training selected (the CLI's last line)
#            in _reproduce/runs/<name>.ckpt, <name> the train config's without train_; the
#            later steps read the run folder from there (write that file yourself for a model
#            trained another way)
#   outputs  everything under _reproduce/ (git-ignored), never a committed report; the
#            encoding goes into the run folder, as `entrovamp encode` puts it
#   compare  a step that holds a value to a pinned one prints the difference and passes
#
# PHASES (space-separated names) limits the steps to those configs; TRAIN_SET, ENCODE_SET,
# ENTROPY_SET, DIAGNOSE_SET, SVIB_SET add `--set KEY=VALUE` overrides to the step's command
# (space-separated, so a YAML value is written without spaces: data.xyz_files=[a,b]).
# Unset OWN_DATA: every step does what it did before. The caller sets HERE and PY.

OWN_OUT="$HERE/_reproduce"

own_mode() { [ "${OWN_DATA:-0}" = 1 ]; }

own_selected() {     # <name>: in PHASES, or PHASES unset
    [ -z "${PHASES:-}" ] && return 0
    case " $PHASES " in *" $1 "*) return 0 ;; esac
    return 1
}

own_sets() {         # <VARIABLE>: OWN_SETS=(--set k=v ...) from it
    local w
    local -a words=()
    OWN_SETS=()
    # split on blanks, never glob-expanded
    IFS=' ' read -r -a words <<< "${!1:-}"
    for w in ${words[@]+"${words[@]}"}; do OWN_SETS+=(--set "$w"); done
}

own_ckpt() {         # <name>: the recorded checkpoint, or a refusal naming the record
    local rec="$OWN_OUT/runs/$1.ckpt" ckpt
    if [ ! -f "$rec" ]; then
        echo "own data: no model recorded for $1 ($rec): run OWN_DATA=1 bash run/02_train.sh, or write the checkpoint's path there" >&2
        return 1
    fi
    ckpt="$(cat "$rec")"
    [ -f "$ckpt" ] || { echo "own data: $rec names $ckpt, which is not a file" >&2; return 1; }
    printf '%s' "$ckpt"
}

own_run_dir() {      # <name>: the run folder of the recorded checkpoint (<run>/models/<ckpt>)
    local ckpt
    ckpt="$(own_ckpt "$1")" || return 1
    (cd "$(dirname "$ckpt")/.." && pwd -P)
}

own_train() {        # <train config>: train it, record the selected checkpoint
    local cfg="$1" name log
    name="$(basename "$cfg" .yaml)"; name="${name#train_}"
    own_sets TRAIN_SET
    mkdir -p "$OWN_OUT/runs" "$OWN_OUT/logs"
    log="$OWN_OUT/logs/train_$name.out"
    "$PY" -m entrovamp.cli train -c "$cfg" ${OWN_SETS[@]+"${OWN_SETS[@]}"} | tee "$log"
    # the CLI prints the selected checkpoint's path as its last line
    tail -n 1 "$log" > "$OWN_OUT/runs/$name.ckpt"
    own_ckpt "$name" > /dev/null
    echo "own data: $name -> $(cat "$OWN_OUT/runs/$name.ckpt") (recorded in _reproduce/runs/$name.ckpt)"
}

own_encode() {       # <name> <train config> <encode config>: encode the run, cache the positions
    local name="$1" train="$2" enc="$3" ckpt data dev
    ckpt="$(own_ckpt "$name")"
    own_sets ENCODE_SET
    # the train config's data block, the frames the model saw
    data="$("$PY" - "$train" <<'PY'
import sys
import yaml
d = yaml.safe_load(open(sys.argv[1]))["data"]
keep = {k: d[k] for k in ("data_root", "xyz_files", "type_map", "max_frames", "contiguous")
        if d.get(k) is not None}
print(yaml.safe_dump(keep, default_flow_style=True, width=10**6).strip())
PY
)"
    dev="$("$PY" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
    "$PY" -m entrovamp.cli encode -c "$enc" --set "checkpoint=$ckpt" --set "data=$data" \
        --set "device=$dev" ${OWN_SETS[@]+"${OWN_SETS[@]}"}
    mkdir -p "$OWN_OUT/traj"
    # the positions of the same frames, for the entropy and the diagnosis
    "$PY" - "$train" "$OWN_OUT/traj/$name.npz" <<'PY'
import sys
from pathlib import Path

import yaml

from entrovamp.data import write_traj_npz
from entrovamp.paths import resolve

d = yaml.safe_load(open(sys.argv[1]))["data"]
root = resolve(d["data_root"])
write_traj_npz([root / f for f in d["xyz_files"]], Path(sys.argv[2]),
               {int(k): int(v) for k, v in d["type_map"].items()},
               max_frames=d.get("max_frames"), overwrite=True)
PY
    echo "own data: $name encoded into $(own_run_dir "$name")/encode_cache/, positions in _reproduce/traj/$name.npz"
}

own_entropy() {      # <name> <entropy config>: S_config of the run's encoding
    local name="$1" cfg="$2" run
    run="$(own_run_dir "$name")"
    own_sets ENTROPY_SET
    mkdir -p "$OWN_OUT"
    "$PY" -m entrovamp.cli entropy -c "$cfg" --set "run_dir=$run/encode_cache" \
        --set "traj_file=$OWN_OUT/traj/$name.npz" --set "out=$OWN_OUT/entropy_$name.json" \
        ${OWN_SETS[@]+"${OWN_SETS[@]}"}
    echo "own data: S_config of $name -> _reproduce/entropy_$name.json"
}

own_diagnose() {     # <name> <config>: the diagnosis of the run's encoding
    local name="$1" cfg="$2" run
    run="$(own_run_dir "$name")"
    own_sets DIAGNOSE_SET
    mkdir -p "$OWN_OUT/diagnose"
    "$PY" -m entrovamp.cli diagnose -c "$cfg" --set "run_dir=$run/encode_cache" \
        --set "traj_file=$OWN_OUT/traj/$name.npz" \
        --set "diagnose_out=$OWN_OUT/diagnose/entropy_$name.json" ${OWN_SETS[@]+"${OWN_SETS[@]}"}
    echo "own data: diagnosis of $name -> _reproduce/diagnose/entropy_$name.json"
}

own_compare() {      # <report> <pinned json> <dotted key> <label>: the difference, printed only
    "$PY" - "$@" <<'PY'
import json
import sys
from pathlib import Path

report, pinned, key, label = sys.argv[1:5]
got = float(json.loads(Path(report).read_text())["S_J_per_mol_K_of_dos"])
want = json.loads(Path(pinned).read_text())
for part in key.split("."):
    want = want[part]
want = float(want)
print(f"{label}: S_vib = {got:.4f}, pinned {want:.4f} ({pinned}), difference "
      f"{got - want:+.4f} J/(K mol of atoms); own data: reported, not checked")
PY
}

own_svib_sets() {    # <train config> <phase>: OWN_SETS for S_vib on the train config's frames,
    # or, with "-" for the config, on the phase's files of system.yaml
    local train="$1" ph="$2" w
    own_sets SVIB_SET
    local -a extra=()
    while IFS= read -r w; do extra+=(--set "$w"); done < <("$PY" - "$train" "$ph" "$HERE/system.yaml" <<'PY'
import sys
import yaml
train, ph, system = sys.argv[1], sys.argv[2], yaml.safe_load(open(sys.argv[3]))
phase = system["phases"][ph]
if train == "-":
    rel = list(phase["files"])
else:
    # absolute: an absolute traj_file passes through system.yaml's data_root unchanged,
    # whether or not the train files lie under it
    from entrovamp.paths import resolve
    d = yaml.safe_load(open(train))["data"]
    rel = [str(resolve(f"{d['data_root']}/{f}")) for f in d["xyz_files"]]
print("md_run=null")
print("traj_file=" + yaml.safe_dump(rel, default_flow_style=True, width=10**6).strip())
print(f"dt_fs={system['timestep_fs']}")
print(f"T_K={phase['temperature_K']}")
PY
)
    OWN_SETS=("${extra[@]}" ${OWN_SETS[@]+"${OWN_SETS[@]}"})
}
