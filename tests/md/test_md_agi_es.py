"""md/es/agi: the 380 K training runs and the 92 biased runs of the enhanced sampling.

`md/es/agi/results/manifest.yaml` (contract 2) names 95 runs (the AgI 400 K runs are md/agi's, tests/md/test_md_folder.py):

  * `alpha_380K_npt`, `cubic_380K_npt`, `hcp_380K_npt`: the unbiased 380 K NPT runs
    the joint CV was trained on; the alpha run carries the configuration every
    biased run starts from (`start_data`);
  * `gnn_<family>_s<N>`: 44 biased runs with the graph-network CV (halpha 20,
    path_hcp 20, path_cubic 4), each with colvar, hills, deck, cv_models (the two CV
    files the deck loads) and log;
  * `latent_<family>_s<N>`: 48 biased runs with the frozen MACE-latent CV (32 / 8 / 8),
    each with colvar, hills, deck and log (the CV is inside the ML-IAP model).

Bare clone (`test_committed_*`): the committed manifest -- names, fields, companions.
"""
import importlib.util
import re
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
MD = REPO / "md"
RES = MD / "es" / "agi" / "results"

_spec = importlib.util.spec_from_file_location("md_manifest_agi_es", MD / "manifest.py")
manifest = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = manifest
_spec.loader.exec_module(manifest)

FAMILIES = ("halpha", "path_hcp", "path_cubic")
GNN_COUNTS = {"halpha": 20, "path_hcp": 20, "path_cubic": 4}
LATENT_COUNTS = {"halpha": 32, "path_hcp": 8, "path_cubic": 8}
UNBIASED_ATOMS = {"alpha": 512, "cubic": 512, "hcp": 432}
_BIASED = re.compile(r"^(gnn|latent)_(halpha|path_hcp|path_cubic)_s([1-9][0-9]*)$")
# the two CV files each family's deck loads (its MODEL= lines); the third file the
# launch script copied into every folder is not loaded and not listed
CV_LOADED = {"halpha": ("cv_agi_mh1_alpha.pt", "cv_agi_mh1_hcp.pt"),
             "path_hcp": ("cv_agi_mh1_alpha.pt", "cv_agi_mh1_hcp.pt"),
             "path_cubic": ("cv_agi_mh1_alpha.pt", "cv_agi_mh1_cubic.pt")}


def _runs() -> dict:
    doc = manifest.load(RES / "manifest.yaml")
    return {r["name"]: r for r in doc["runs"]}


def _biased(runs, campaign):
    """{name: (family, N)} of the campaign's biased runs."""
    out = {}
    for name in runs:
        m = _BIASED.match(name)
        if m and m[1] == campaign:
            out[name] = (m[2], int(m[3]))
    return out


# ---------------------------------------------------------------- bare clone

def test_committed_the_es_runs_are_3_plus_44_plus_48():
    runs = _runs()
    unbiased = {n for n in runs if n.endswith("_380K_npt")}
    assert unbiased == {f"{ph}_380K_npt" for ph in UNBIASED_ATOMS}
    for campaign, counts in (("gnn", GNN_COUNTS), ("latent", LATENT_COUNTS)):
        got = _biased(runs, campaign)
        for fam in FAMILIES:
            seeds = sorted(n for f, n in got.values() if f == fam)
            assert seeds == list(range(1, counts[fam] + 1)), (campaign, fam, seeds)
    gnn, latent = _biased(runs, "gnn"), _biased(runs, "latent")
    assert (len(unbiased), len(gnn), len(latent)) == (3, 44, 48)
    # nothing else: these 95 (the 400 K runs are md/agi's, not here)
    assert set(runs) - unbiased - set(gnn) - set(latent) == set()
    assert len(runs) == 95

    for ph, n_atoms in UNBIASED_ATOMS.items():
        r = runs[f"{ph}_380K_npt"]
        assert r["files"] == [f"es/unbiased/agi380_{ph}_s1/traj_full.lammpstrj"]
        assert (r["n_atoms"], r["timestep_fs"], r["integration_timestep_fs"]) == (n_atoms, 10, 1)
        assert (r["temperature_K"], r["pressure_bar"]) == (380, 1.0)
        assert r["ensemble"].split()[0].rstrip(",") == "NPT"
        assert r["n_frames"] == 110001 and r["has_velocities"] is True
        # t_eq_ps is the last equilibration frame on the 10 fs grid: the frames used
        # are 250.00 to 1100.00 ps inclusive, the paper's 250 ps cut
        assert manifest.frames_after_cut(r) == r["n_frames_used"] == 85001
        assert 249.99 <= r["t_eq_ps"] < 250.0
    for name, (fam, n) in {**gnn, **latent}.items():
        r = runs[name]
        tree = (f"es/gnn/es380_agi_{fam}_s{n}" if name.startswith("gnn_")
                else f"es/latent/esml380mlp64_agi_{fam}_s{n}")
        assert r["files"] == [f"{tree}/traj.lammpstrj"], name
        assert (r["n_atoms"], r["timestep_fs"], r["integration_timestep_fs"]) == (512, 100, 1)
        assert (r["temperature_K"], r["pressure_bar"]) == (380, 1.0)
        assert r["ensemble"].split()[0].rstrip(",") == "NPT"
        assert r["type_map"] == {1: "Ag", 2: "I"} and r["has_velocities"] is True
        assert isinstance(r["n_frames"], int) and r["n_frames"] <= 10001
        assert "t_eq_ps" not in r, f"{name}: a biased run has no equilibration cut"
    for r in runs.values():
        if not r["name"].endswith("_400K"):
            pot = r["potential"]
            assert re.fullmatch(r"sha256:[0-9a-f]{64}", pot["hash"]), r["name"]
            assert "/" not in pot["file"]


def test_committed_every_gnn_run_has_its_five_companions():
    runs = _runs()
    assert (len(_biased(runs, "gnn")), len(_biased(runs, "latent"))) == (44, 48)
    for name, (fam, n) in _biased(runs, "gnn").items():
        d = f"es/gnn/es380_agi_{fam}_s{n}"
        assert runs[name]["companions"] == {
            "colvar": f"{d}/COLVAR",
            "hills": f"{d}/HILLS",
            "deck": f"{d}/plumed_agi_mh1_{fam}_380.dat",
            "cv_models": [f"{d}/{cv}" for cv in CV_LOADED[fam]],
            "log": f"{d}/lmp.log",
        }, name
    for name, (fam, n) in _biased(runs, "latent").items():
        d = f"es/latent/esml380mlp64_agi_{fam}_s{n}"
        # the latent CV is inside the ML-IAP model: no CV file beside the deck
        assert runs[name]["companions"] == {
            "colvar": f"{d}/COLVAR", "hills": f"{d}/HILLS",
            "deck": f"{d}/plumed.dat", "log": f"{d}/lmp.log"}, name


def test_committed_the_alpha_run_carries_the_start_configuration():
    doc = manifest.load(RES / "manifest.yaml")
    assert doc["contract"] == 2
    runs = {r["name"]: r for r in doc["runs"]}
    assert runs["alpha_380K_npt"]["companions"] == {
        "start_data": "es/unbiased/agi380_alpha_s1/final2.data"}
    # the start file belongs to the run that wrote it; no other run repeats it
    holders = [r["name"] for r in doc["runs"] if "start_data" in manifest.companions_of(r)]
    assert holders == ["alpha_380K_npt"]
    for name in ("cubic_380K_npt", "hcp_380K_npt"):
        assert "companions" not in runs[name], name
    # the biased runs name the run that holds their start configuration
    for name in {**_biased(runs, "gnn"), **_biased(runs, "latent")}:
        assert "es/agi/alpha_380K_npt" in runs[name]["notes"], name
