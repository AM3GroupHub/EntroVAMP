#!/usr/bin/env bash
# Step 5: the vibrational entropy straight from the trajectory, no config: classical and
# quantum. -T is the temperature; --dt-fs the time between saved frames; --system gives the
# type map and checks --dt-fs. Report: _work/svib_hcp.json.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

logged 05_svib "$PY" -m entrovamp.cli svib "$INPUT_DUMP" -T 400 --dt-fs 10 \
    --system system.yaml --out "$WORK/svib_hcp.json"
LINE="$("$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); s = "S_J_per_mol_K_of_dos"; print("S_vib = {:.3f} classical, {:.3f} quantum J/(K mol atoms)".format(d["classical"][s], d["quantum"][s]))' "$WORK/svib_hcp.json")"
echo "05 svib:     $LINE -> _work/svib_hcp.json"
