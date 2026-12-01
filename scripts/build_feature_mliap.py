"""Build the in-model ML-IAP file of a feature-head CV campaign (the AgI latent one).

    python scripts/build_feature_mliap.py -c experiments/es_agi/configs/mliap_latent.yaml \
        [--potential FILE] [--potential-sha256 HEX] [--head FILE] [--out FILE]

Run under the MD engine's Python (needs ``mace-torch``) with ``src/`` on ``PYTHONPATH``,
as ``experiments/es_agi/run/08_mliap_latent.sh`` does. Writes the model (``torch.save``,
for ``pair_style mliap unified``) and ``<file>.json``: SHA-256 of the file, its inputs and
the package modules its pickle loads, and the CVs' constants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(msg: str) -> None:
    sys.exit(f"build_feature_mliap: {msg}")


def plan(config: Path, potential: str | None, potential_sha: str | None,
         head: str | None) -> dict:
    """Every input and every constant of the build, checked; nothing is built."""
    import torch

    from entrovamp.cv.floored_kl import build_log_q_eps
    from entrovamp.models.feature_head import read_feature_head
    from entrovamp.paths import resolve_run
    from entrovamp.runs import MODELS
    from entrovamp.spec import SystemSpec

    cfg = yaml.safe_load(config.read_text())
    here = config.resolve().parent
    spec_path = (here / cfg["system"]).resolve()
    spec = SystemSpec.from_yaml(spec_path)
    es = yaml.safe_load(spec_path.read_text())["es"]
    export_path = (here / cfg["export"]).resolve()
    exp = yaml.safe_load(export_path.read_text())

    pot =potential or os.environ.get("ENTROVAMP_POTENTIAL")
    if not pot:
        fail("no potential: set ENTROVAMP_POTENTIAL or pass --potential")
    pot = Path(pot)
    if not pot.is_file():
        fail(f"potential {pot} is not a file")
    want = es["md"]["potential"]["sha256"]
    got = sha256(pot)
    if potential_sha:
        if got != potential_sha:
            fail(f"potential {pot} has sha256 {got}, not --potential-sha256 {potential_sha}")
    elif got != want:
        fail(f"potential {pot} has sha256 {got}; system.yaml es.md.potential.sha256 is "
             f"{want} ({es['md']['potential']['name']}). For an export of your own pass "
             f"--potential-sha256 {got} (the file is then not the campaign's)")

    feat = exp["features"]
    head_path = Path(head) if head else resolve_run(feat["head_run"]) / MODELS / feat["head"]
    if not head_path.is_file():
        fail(f"feature head not found: {head_path} (export_latent.yaml features.head_run "
             f"{feat['head_run']!r}; run/01_fetch.sh links it, or pass --head)")
    raw = read_feature_head(head_path)
    if raw["classes"] is not None and raw["classes"] != spec.partition_list():
        fail(f"the head was trained with classes {raw['classes']}, system.yaml's "
             f"phase_partition in block order is {spec.partition_list()}")

    if exp.get("bake") != "recorded":
        fail(f"{export_path.name} bake is {exp.get('bake')!r}: only 'recorded' is built "
             "here (a measured q_ref needs the feature subset: run `entrovamp.cli "
             "export-cv` and build from its cv_params.pt instead)")
    refs = list(exp["references"])
    labels = [f"s_{ph}" for ph in refs]
    log_q, consts = {}, {}
    for ph, lab in zip(refs, labels):
        q = torch.as_tensor(exp["q_ref_recorded"][ph], dtype=torch.float64)
        states = list(spec.phase_partition[ph])
        eps = float(exp["eps"][ph])
        log_q[lab] = build_log_q_eps(q, torch.tensor(states), eps)
        consts[lab] = {"reference": ph, "ref_states": states, "eps": eps,
                       "q_ref": q.tolist(), "log_q_eps": log_q[lab].tolist()}
    return {"config": config, "potential": pot, "potential_sha256": got,
            "potential_is_campaigns": got == want, "head": head_path,
            "head_sha256": sha256(head_path), "symbol": str(exp["symbol"]),
            "labels": labels, "log_q_eps": log_q, "constants": consts, "cfg": cfg,
            "export": export_path}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", required=True, type=Path)
    ap.add_argument("--potential", help="the ML-IAP export (default: $ENTROVAMP_POTENTIAL)")
    ap.add_argument("--potential-sha256",
                    help="opt in to an export of your own: the sha256 of THAT file")
    ap.add_argument("--head", help="the head file (default: the export config's run folder)")
    ap.add_argument("--out", help="the model file (default: the config's out, relative to "
                                  "the experiment folder)")
    args = ap.parse_args(argv)

    import torch

    from entrovamp.models.feature_head import load_feature_head
    from entrovamp.models.feature_mliap_mace import RUNTIME_MODULES, build

    p = plan(args.config, args.potential, args.potential_sha256, args.head)
    out = Path(args.out) if args.out else args.config.resolve().parent.parent / p["cfg"]["out"]
    head = load_feature_head(p["head"])
    model = build(p["potential"], head, p["log_q_eps"], p["labels"], p["symbol"],
                  out_path=out)
    pkg = Path(sys.modules["entrovamp"].__file__).resolve().parent
    import mace
    manifest = {
        "file": out.name, "sha256": sha256(out),
        "built_by": "scripts/build_feature_mliap.py",
        "config": {"path": str(args.config), "sha256": sha256(args.config)},
        "export_config": {"path": str(p["export"]), "sha256": sha256(p["export"])},
        "potential": {"path": str(p["potential"]), "sha256": p["potential_sha256"],
                      "is_campaigns": p["potential_is_campaigns"]},
        "head": {"path": str(p["head"]), "sha256": p["head_sha256"], "K": int(head.K),
                 "hidden": list(head.hidden)},
        "symbol": p["symbol"], "labels": p["labels"],
        "feature_columns": int(model.feature_cols.numel()),
        "cvs": p["constants"],
        "runtime_modules_sha256": {m: sha256(pkg / m) for m in RUNTIME_MODULES},
        "torch": torch.__version__, "mace": mace.__version__,
        "python": sys.version.split()[0],
        "archived": p["cfg"].get("archived"),
    }
    Path(str(out) + ".json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out} (sha256 {manifest['sha256'][:16]}...), CVs {p['labels']} on "
          f"{p['symbol']}, {manifest['feature_columns']} feature columns; manifest "
          f"{out}.json", file=sys.stderr)
    if not p["potential_is_campaigns"]:
        print("WARNING: the potential is NOT the campaign's (accepted through "
              "--potential-sha256); the manifest says so", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
