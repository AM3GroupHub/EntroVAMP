"""The frozen-encoder (latent) CVs of es_agi: their CV numbers and their three decks.

The CVs are the floored-KL class CVs of a state head on stored per-atom features
(``kind: floored_kl`` with ``features:``, configs/export_latent.yaml); the decks are
computed from the RECORDED basin anchors (configs/deck_*_latent.yaml) and must be the
paper's decks token for token (fixtures, tests/fixtures/es_decks/).

Bare clone: the decks, the SI table's settings, and the features route end to end on a
synthetic store and a subset cut from it.
"""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from entrovamp import cli
from entrovamp.cv.floored_kl import (
    FeatureStore,
    anchor_frame_indices,
    build_log_q_eps,
    floored_kl,
    npy_header_sha256,
    q_ref_frame_indices,
)
from entrovamp.models.feature_head import FeatureHead

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
CONFIGS = EXP / "configs"
FIXTURES = REPO / "tests" / "fixtures" / "es_decks"
EXPORT = yaml.safe_load((CONFIGS / "export_latent.yaml").read_text())
FLAVOURS = ("halpha", "path_hcp", "path_cubic")
PHASES = ("alpha", "cubic", "hcp")


def _deck_cfg(flavour: str) -> dict:
    return yaml.safe_load((CONFIGS / f"deck_{flavour}_latent.yaml").read_text())


def _flat(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _flat(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _flat(v, f"{prefix}[{i}]")
    elif not isinstance(node, str):                 # labels such as route: features
        yield prefix, float(node)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def _cli_deck(tmp_path: Path, flavour: str, **override) -> Path:
    """A latent deck through ``python -m entrovamp.cli deck``, from a copy of its config
    in tmp_path (``export:`` made absolute)."""
    cfg = dict(_deck_cfg(flavour), out=str(tmp_path / f"{flavour}.dat"), system=None,
               **override)
    if cfg.get("kind") == "path":
        cfg["export"] = str(CONFIGS / "export_latent.yaml")
    path = tmp_path / f"deck_{flavour}_latent.yaml"
    path.write_text(yaml.safe_dump(cfg))
    res = subprocess.run([sys.executable, "-m", "entrovamp.cli", "deck", "-c", str(path)],
                         capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    return tmp_path / f"{flavour}.dat"


def _fixture(flavour: str) -> Path:
    return FIXTURES / f"plumed_agi_mh1_{flavour}_ml380mlp64.dat"


# ------------------------------------------------------------------ bare clone
def test_committed_the_latent_configs_exist_and_parse():
    """The four configs of this task parse, name their inputs explicitly, and the path
    decks state no computed number."""
    assert EXPORT["kind"] == "floored_kl" and EXPORT["bake"] == "recorded"
    assert EXPORT["features"] == {"subset": "agi_es/mace_mh1_latent_subset",
                                  "head_run": "agi_es/kag14_380_mlp64_s42", "head": "head.pt"}
    assert not {"checkpoint", "run", "npz_path"} & set(EXPORT)
    assert EXPORT["eps"] == {"alpha": 0.01, "cubic": 0.003, "hcp": 0.0001}
    assert EXPORT["device"] == "cpu"
    for flavour in FLAVOURS:
        cfg = _deck_cfg(flavour)
        models = ([cfg["plumed"]["model"]] + [m["model"] for m in cfg["plumed"]["monitors"]]
                  if cfg["kind"] == "metad" else [c["model"] for c in cfg["plumed"]["cvs"]])
        assert set(models) == {"IN_MODEL_LATENT_CV_NOT_A_FILE"}
        if cfg["kind"] == "path":
            p = cfg["plumed"]
            assert set(p["path"]) == {"label"} and set(p["perp"]) == {"label"}
            assert set(p["walls"]) == {"half_width"} and "sigma" not in p and "box" not in p
            assert cfg["anchors"] == {"source": "recorded"}
            assert cfg["export"] == "export_latent.yaml"


def test_committed_the_latent_decks_are_the_papers_tokens(tmp_path):
    """The three decks, written by the CLI from the RECORDED anchors, equal the paper's
    decks (fixtures) token for token (scripts/compare_plumed_decks.py --exact), and
    carry the paper's bias parameters."""
    want = {"halpha": ("SIGMA=0.0067239", None, None),
            "path_hcp": ("SIGMA=0.0025693", ("AT=+0.08", "KAPPA=510.0"),
                         ("GRID_MIN=-0.2300", "GRID_MAX=1.2000", "GRID_BIN=1700")),
            "path_cubic": ("SIGMA=0.0014925", ("AT=+0.11", "KAPPA=270.0"),
                           ("GRID_MIN=-0.2700", "GRID_MAX=1.1450", "GRID_BIN=2900"))}
    for flavour in FLAVOURS:
        deck = _cli_deck(tmp_path, flavour)
        res = subprocess.run([sys.executable, str(REPO / "scripts" / "compare_plumed_decks.py"),
                              "--exact", str(deck), str(_fixture(flavour))],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        assert "token for token" in res.stdout
        tokens = deck.read_text().split()
        sigma, walls, grid = want[flavour]
        assert sigma in tokens and "MODEL=IN_MODEL_LATENT_CV_NOT_A_FILE" in tokens
        for group in (walls, grid):
            for tok in group or ():
                assert tok in tokens, (flavour, tok)
        if grid is None:
            assert not any(t.startswith("GRID_") for t in tokens)


def test_committed_tab_es_latent_settings_are_the_computed_ones():
    """figures/si/tab_es/figdata/tab_es.json, latent column: the Gaussian width of h_alpha
    is sd(s_alpha | alpha)/3 from the recorded anchors, rounded as the table prints it
    (figures/si/tab_es/draw.py DECIMALS), and the runs are the latent h_alpha arms of
    md/es/agi/results/manifest.yaml. The table prints no path-CV setting."""
    spec = importlib.util.spec_from_file_location("figures_tab_es_draw_latent",
                                                  REPO / "figures" / "si" / "tab_es" / "draw.py")
    draw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(draw)
    dec = draw.DECIMALS
    table = json.loads((REPO / "figures" / "si" / "tab_es" / "figdata" / "tab_es.json").read_text())
    lat = table["latent"]

    def printed(value, what):
        return f"{value:.{dec[what]}f}"

    sd_alpha = EXPORT["anchors_recorded"]["alpha"]["s_alpha"]["sd"]
    assert printed(sd_alpha / 3, "gaussian_width") == "0.0067" == \
        printed(lat["gaussian_width"]["value"], "gaussian_width")
    manifest = yaml.safe_load((REPO / "md" / "es" / "agi" / "results" / "manifest.yaml").read_text())
    names = [r["name"] for r in manifest["runs"]]
    counts = {family: sum(1 for nm in names if nm.startswith(f"latent_{family}_s"))
              for family in FLAVOURS}
    assert counts == {"halpha": 32, "path_hcp": 8, "path_cubic": 8}
    assert counts["halpha"] == lat["runs"]["value"] == 32


# ------------------------------------------------------- the features route, synthetic
def _cut_subset(store: Path, npz: Path, out: Path, anchor_frames: int, symbol: str = "Ag",
                z: int = 47, val_frac: float = 0.1, test_frac: float = 0.1,
                q_ref_target_frames: int = 2000) -> None:
    """The rows of a feature store that the floored-KL CV numbers read, per block: the
    union of the q_ref test-tail frames and the basin-anchor frames, with the
    ``index.json`` FeatureStore reads (frames, block length, source header SHA-256)."""
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(npz)
    blocks = sorted(int(k[len("positions_"):]) for k in data.files if k.startswith("positions_"))
    index = {"symbol": symbol, "z": z, "npz": npz.name,
             "rule": {"val_frac": val_frac, "test_frac": test_frac,
                      "q_ref_target_frames": q_ref_target_frames,
                      "anchor_frames": anchor_frames}, "blocks": {}}
    for b in blocks:
        n_frames = data[f"positions_{b}"].shape[0]
        n_atoms = int((data[f"z_{b}"] == z).sum())
        src = store / f"block{b}_{symbol}.npy"
        feat = np.load(src, mmap_mode="r")
        assert feat.shape[:2] == (n_frames, n_atoms), (src, feat.shape)
        q_idx = q_ref_frame_indices(n_frames, val_frac, test_frac, q_ref_target_frames)
        a_idx = anchor_frame_indices(n_frames, anchor_frames)
        frames = np.union1d(q_idx, a_idx)
        np.save(out / src.name, np.asarray(feat[frames]))
        index["blocks"][str(b)] = {
            "file": src.name, "n_frames_in_block": int(n_frames), "frames": frames.tolist(),
            "n_q_ref_frames": len(q_idx), "n_anchor_frames": len(a_idx),
            "source": {"file": src.name, "shape": list(feat.shape), "dtype": str(feat.dtype),
                       "header_sha256": npy_header_sha256(src)}}
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")


def _synthetic(tmp_path: Path, n: int = 60, dim: int = 8, anchor_frames: int = 20):
    """A full store, its npz, a head run folder and the subset cut from it, under a run
    root tmp_path/runs. -> (runs root, head, store dir)."""
    rng = np.random.default_rng(7)
    runs = tmp_path / "runs"
    store = tmp_path / "store"
    store.mkdir()
    n_ag = {0: 4, 1: 4, 2: 3}
    npz = {}
    for b, na in n_ag.items():
        np.save(store / f"block{b}_Ag.npy",
                rng.normal(size=(n, na, dim)).astype(np.float16))
        npz[f"positions_{b}"] = np.zeros((n, 2 * na, 3), dtype=np.float32)
        npz[f"z_{b}"] = np.array([47] * na + [53] * na)
    np.savez(tmp_path / "joint.npz", **npz)
    torch.manual_seed(3)
    head = FeatureHead(torch.randn(dim), torch.rand(dim) + 0.5, K=14, hidden=(6,))
    hdir = runs / "agi_es" / "h" / "models"
    hdir.mkdir(parents=True)
    torch.save({"state_dict": head.state_dict(), "mu": head.mu, "sd": head.sd, "K": 14,
                "hidden": [6], "partition": [5, 5, 4],
                "config": {"data": {"val_frac": 0.1, "test_frac": 0.1},
                           "model": {"sd_floor": 1e-6}}}, hdir / "head.pt")
    _cut_subset(store, tmp_path / "joint.npz", runs / "agi_es" / "sub", anchor_frames)
    (runs / "agi_es" / "full").symlink_to(store)
    return runs, head, store


def _features_cfg(tmp_path: Path, subset: str, **override) -> dict:
    cfg = copy.deepcopy(EXPORT)
    cfg.update(system=str(EXP / "system.yaml"), bake="measured",
               features={"subset": subset, "head_run": "agi_es/h", "head": "head.pt"},
               out_dir=str(tmp_path / f"out_{subset.split('/')[-1]}"),
               manifest=str(tmp_path / f"out_{subset.split('/')[-1]}" / "m.json"),
               anchor_frames=20)
    cfg.update(override)
    return cfg


def test_committed_the_features_route_on_a_synthetic_store(tmp_path, monkeypatch):
    """The subset keeps exactly the q_ref and anchor frames, rows bit-identical to the
    store's; the export from the subset equals the export from the
    full store; q_ref and the anchors equal an independent float64 computation; the
    recorded bake writes build_log_q_eps of the recorded vectors."""
    runs, head, store = _synthetic(tmp_path)
    monkeypatch.setenv("ENTROVAMP_RUNS", str(runs))
    index = json.loads((runs / "agi_es" / "sub" / "index.json").read_text())
    for b in range(3):
        rec = index["blocks"][str(b)]
        frames = np.union1d(q_ref_frame_indices(60, 0.1, 0.1, 2000), anchor_frame_indices(60, 20))
        assert rec["frames"] == frames.tolist() and rec["n_frames_in_block"] == 60
        assert rec["source"]["header_sha256"] == npy_header_sha256(store / f"block{b}_Ag.npy")
        sub = np.load(runs / "agi_es" / "sub" / f"block{b}_Ag.npy")
        full = np.load(store / f"block{b}_Ag.npy")
        assert sub.dtype == np.float16 and np.array_equal(sub, full[frames])
    out = {}
    for subset in ("agi_es/sub", "agi_es/full"):
        cfg = _features_cfg(tmp_path, subset)
        cli._export_floored_kl(cfg, None)
        out[subset] = json.loads(Path(cfg["manifest"]).read_text())
    a, b = out["agi_es/sub"], out["agi_es/full"]
    assert a["q_ref"] == b["q_ref"] and a["anchors"] == b["anchors"]
    # independent: float64 head on the full store's frames
    h64 = copy.deepcopy(head).double()
    spec_blocks = {"alpha": 0, "cubic": 1, "hcp": 2}
    full = {blk: torch.as_tensor(np.load(store / f"block{blk}_Ag.npy")).double()
            for blk in range(3)}
    log_q = {}
    for ph, blk in spec_blocks.items():
        with torch.no_grad():
            lg = h64(full[blk][q_ref_frame_indices(60, 0.1, 0.1, 2000)])
        q = torch.softmax(lg, dim=-1).reshape(-1, 14).mean(0).numpy()
        got = np.asarray(a["q_ref"][ph]["q_ref"])
        assert np.max(np.abs(got - q) / q) <= 1e-12, ph
        assert a["q_ref"][ph]["route"] == "features" and a["q_ref"][ph]["n_frames"] == 6
        log_q[ph] = build_log_q_eps(torch.as_tensor(got), torch.tensor(
            a["models"][ph]["ref_states"]), EXPORT["eps"][ph])
    for ph, blk in spec_blocks.items():
        with torch.no_grad():
            lg = h64(full[blk][anchor_frame_indices(60, 20)])
        for c in PHASES:
            frame = floored_kl(lg, log_q[c]).mean(-1).numpy()
            assert _rel(a["anchors"][ph][f"s_{c}"]["mean"], frame.mean()) <= 1e-12
            assert _rel(a["anchors"][ph][f"s_{c}"]["sd"], frame.std(ddof=1)) <= 1e-12
    # recorded bake: cv_params.pt is build_log_q_eps of the recorded vectors
    cfg = _features_cfg(tmp_path, "agi_es/sub", bake="recorded", out_dir=str(tmp_path / "rec"),
                        manifest=None)
    cli._export_floored_kl(cfg, None)
    params = torch.load(tmp_path / "rec" / "cv_params.pt", weights_only=True)
    for ph in PHASES:
        want = build_log_q_eps(torch.as_tensor(EXPORT["q_ref_recorded"][ph],
                                               dtype=torch.float64),
                               torch.tensor(a["models"][ph]["ref_states"]), EXPORT["eps"][ph])
        assert torch.equal(params[ph], want)


def test_committed_the_features_route_refuses(tmp_path, monkeypatch):
    """A subset cut for other frames, a second answer (checkpoint/run/npz_path) beside
    features:, a head path instead of a file name, a missing head are refused."""
    runs, _head, _store = _synthetic(tmp_path)
    monkeypatch.setenv("ENTROVAMP_RUNS", str(runs))
    with pytest.raises(SystemExit, match="does not hold frames"):
        cli._export_floored_kl(_features_cfg(tmp_path, "agi_es/sub", anchor_frames=501), None)
    for key, value in (("checkpoint", "x.ckpt"), ("run", "agi_es/h"), ("npz_path", "x.npz")):
        with pytest.raises(SystemExit, match="second answer"):
            cli._export_floored_kl(_features_cfg(tmp_path, "agi_es/sub", **{key: value}), None)
    cfg = _features_cfg(tmp_path, "agi_es/sub")
    cfg["features"]["head"] = "models/head.pt"
    with pytest.raises(SystemExit, match="file name"):
        cli._export_floored_kl(cfg, None)
    cfg["features"]["head"] = "nope.pt"
    with pytest.raises(SystemExit, match="feature head not found"):
        cli._export_floored_kl(cfg, None)
    store = FeatureStore(runs / "agi_es" / "sub", "Ag")
    with pytest.raises(KeyError):
        store.rows(0, [1])                              # frame 1 is in neither set
    assert store.rows(0, [0, 3]).shape == (2, 4, 8)
