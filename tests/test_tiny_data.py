"""The committed tiny data, and the quickstart that runs on it.

A bare clone can run the whole entropy ladder with no
GPU, no training and no download. That promise is only worth anything if something
checks it, so this file is the quickstart in test form.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from entrovamp.data import EncodeCache
from entrovamp.entropy.pipeline import run_entropy
from entrovamp.paths import data_root

TINY = Path(__file__).resolve().parents[1] / "data" / "tiny"
RUN = "agi_hcp_400K"


def test_the_bundled_data_is_actually_there():
    """test_paths used to pass on an empty directory; this names the files."""
    assert (TINY / "hcp-AgI-400K-slice.dump").is_file()
    assert (TINY / RUN / "traj.npz").is_file()
    assert (TINY / RUN / "probs.npz").is_file()
    assert (TINY / "README.md").is_file(), "the tiny data must say what it is"


def test_the_slice_and_the_cache_cover_the_same_frames():
    """A cache longer than its trajectory mis-splits windows silently."""
    traj = np.load(TINY / RUN / "traj.npz")
    probs = np.load(TINY / RUN / "probs.npz")
    n = traj["positions"].shape[0]
    assert n == 182
    for key in (k for k in probs.files if k.startswith("probs__")):
        assert probs[key].shape[0] == n, key
    assert probs["traj_lengths"].tolist() == [n], (
        "traj_lengths must describe the SLICE, not the run it came from")


def test_the_dump_slice_is_frame_aligned_and_triclinic():
    text = (TINY / "hcp-AgI-400K-slice.dump").read_text()
    assert text.count("ITEM: TIMESTEP") == 182
    assert text.rstrip().endswith(tuple("0123456789")), "truncated mid-frame"
    # tilt factors present: the tiny data exercises the triclinic MIC path
    assert "xy xz yz" in text


def test_the_mobile_species_is_the_one_labelled_Ag():
    """Ties type_map to physics, because shapes cannot.

    hcp-AgI has 216 atoms of EACH element, so swapping the LAMMPS type map
    (type 1 is Ag, per the source registry) leaves every array shape identical and
    every ordering assertion intact while the geometry comes from the wrong
    sublattice. That is exactly the bug this data shipped with for one commit: 12
    tests passed on iodine positions paired with silver probabilities.

    AgI is a silver-ion conductor: Ag diffuses, the iodine sublattice does not.
    Measured here, Ag 1.32 A^2 against I 0.38 A^2 over 1.8 ps, a factor 3.5. On
    the swapped data that ratio inverts, so this fails.
    """
    traj = np.load(TINY / RUN / "traj.npz")
    z, pos = traj["atomic_numbers"], traj["positions"]
    msd = {}
    for number in (47, 53):
        moved = pos[:, z == number, :] - pos[0, z == number, :]
        msd[number] = float((moved[-1] ** 2).sum(-1).mean())
    assert msd[47] > 2.0 * msd[53], (
        f"Ag (Z=47) must be the mobile species: got Ag {msd[47]:.3f} A^2 vs "
        f"I {msd[53]:.3f} A^2. A swapped type_map looks exactly like this.")


def test_the_cache_loads_without_a_checkpoint_or_a_gpu():
    cache = EncodeCache(TINY / RUN, traj_file=TINY / RUN / "traj.npz", element="Ag")
    assert cache.K == 4
    assert cache.n_frames == 182
    assert cache.states.shape == (182, 216)
    assert cache.positions.shape[0] == 182


def test_the_quickstart_ladder_runs_and_writes_valid_json(tmp_path):
    out = tmp_path / "entropy.json"
    report = run_entropy({
        "run_dir": str(TINY / RUN),
        "traj_file": str(TINY / RUN / "traj.npz"),
        "element": "Ag",
        "m": 12,                      # hcp first shell, the published convention
        "out": str(out),
    })
    assert report["element"] == "Ag"
    assert report["m"] == 12 and report["m_source"] == "config"
    assert report["estimator"] in {"S_loc", "S_atom"}
    # the ladder's ordering, on real encoder output rather than synthetic states
    assert report["S_pool"] >= report["S_atom"] >= report["S_loc"] - 1e-9
    # this slice is undersampled, and the report must say so rather than hide it
    assert report["mm"] > 0.01
    # the m grid is information beside the quoted value, which is its m = 12 row
    row = next(r for r in report["m_scan"] if r["m"] == 12)
    assert row["S_loc"] == report["S_loc"] and row["mm"] == report["mm"]

    text = out.read_text()
    assert "NaN" not in text
    json.loads(text)                  # strict: a gated value must be null


def test_the_data_root_falls_back_to_the_bundled_tiny(monkeypatch):
    monkeypatch.delenv("ENTROVAMP_DATA", raising=False)
    monkeypatch.chdir(TINY.parents[1])
    root = data_root()
    assert root.is_dir() and root.name == "tiny"
    assert (root / RUN / "probs.npz").is_file(), (
        "the fallback must point at data that exists, not merely at a directory")


#: The reference page that holds the package's snippets (the estimator ladder's
#: EncodeCache block and the S_vib Python call); the top README keeps the S_vib command.
REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference.md"


def _readme_quickstart() -> str:
    """The python block from docs/reference.md that runs the estimator ladder.

    Extracted rather than copied: a copy drifts, and this one did. The shipped
    snippet used to read `EncodeCache("path/to/run")` while the test beside it
    passed `traj_file=` -- the one argument the snippet omits -- so the test was
    green and the documented code raised FileNotFoundError on a bare clone.
    """
    readme = REFERENCE.read_text()
    blocks = [b.split("```", 1)[0] for b in readme.split("```python\n")[1:]]
    hits = [b for b in blocks if "EncodeCache(" in b]
    assert len(hits) == 1, (
        f"expected exactly one README python block calling EncodeCache, got "
        f"{len(hits)}; the extractor below no longer knows which is the quickstart")
    return hits[0]


def test_the_readme_quickstart_runs_verbatim(monkeypatch, capsys):
    """Executes the README block as printed: no traj_file, no element, no edits.

    The quickstart resolves `agi_hcp_400K` through the data root, so this runs it
    the way a reader does -- from the repository with nothing configured, where
    `entrovamp.paths` falls back to the bundled `data/tiny`.
    """
    monkeypatch.delenv("ENTROVAMP_DATA", raising=False)
    monkeypatch.chdir(TINY.parents[1])
    source = _readme_quickstart()
    assert "traj_file" not in source and "element=" not in source, (
        "the point of this test is that the snippet needs neither; if the README "
        "now passes them, the bare-clone claim in data/tiny/README.md is what "
        "changed and this test should be rewritten, not relaxed")

    namespace: dict = {}
    exec(compile(source, "README.md::quickstart", "exec"), namespace)

    printed = capsys.readouterr().out.split()
    assert len(printed) == 2, printed
    assert float(printed[0]) >= 0.0
    assert printed[1] in {"S_loc", "S_atom"}
    report = namespace["report"]
    assert report["S_pool"] >= report["S_atom"] >= report["S_loc"] - 1e-9


# --- the README's "S_vib from your MD trajectory" (2026-11-14) -------------------------
# S_vib straight from a dump, two ways on the bundled slice: one command (the top-level
# quick start prints it) and a three-line Python call (docs/reference.md). Both are run
# here as printed.

def _readme_block(fence: str, marker: str, doc: Path | None = None) -> str:
    """The one ``fence`` block of ``doc`` (default: the top README) holding ``marker``."""
    readme = (doc or Path(__file__).resolve().parents[1] / "README.md").read_text()
    blocks = [b.split("```", 1)[0] for b in readme.split(f"```{fence}\n")[1:]]
    hits = [b for b in blocks if marker in b]
    assert len(hits) == 1, (f"expected exactly one README {fence} block containing "
                            f"{marker!r}, got {len(hits)}")
    return hits[0]


def test_the_readme_svib_snippet_runs_verbatim(monkeypatch, capsys):
    monkeypatch.delenv("ENTROVAMP_DATA", raising=False)
    monkeypatch.chdir(TINY.parents[1])
    source = _readme_block("python", "svib_from_trajectory(", REFERENCE)
    assert len([line for line in source.splitlines() if line.strip()]) == 3, (
        "the README promises three lines")
    namespace: dict = {}
    exec(compile(source, "README.md::svib", "exec"), namespace)
    printed = [float(x) for x in capsys.readouterr().out.split()]
    assert len(printed) == 2 and printed[1] > printed[0] > 0, printed


def test_the_readme_svib_command_runs_as_printed(tmp_path):
    """The `entrovamp svib` line, run from the repository root with `entrovamp` spelled
    `python -m entrovamp.cli` (the console script may not be on PATH under pytest)
    and its `--out` redirected into a temp directory."""
    import os
    import shlex
    import subprocess
    import sys

    import entrovamp

    # the quick start's command on the bundled slice (its block is on docs/reference.md,
    # the README prints it inline: the next test holds the two equal); the Command line section's
    # `entrovamp svib -c` line is another block
    block = _readme_block("bash", "entrovamp svib data/tiny/", REFERENCE)
    lines = [line for line in block.replace("\\\n", " ").splitlines()
             if line.strip().startswith("entrovamp svib ")]
    assert len(lines) == 1, block
    argv = shlex.split(lines[0].split("#", 1)[0])
    assert argv[:2] == ["entrovamp", "svib"] and "--out" in argv
    out = tmp_path / "svib.json"
    argv[argv.index("--out") + 1] = str(out)
    env = {k: v for k, v in os.environ.items() if k != "ENTROVAMP_DATA"}
    env["PYTHONPATH"] = str(Path(entrovamp.__file__).resolve().parents[1])
    proc = subprocess.run([sys.executable, "-m", "entrovamp.cli", *argv[1:]],
                          cwd=TINY.parents[1], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "classical" in proc.stdout and "quantum" in proc.stdout
    report = json.loads(out.read_text())
    assert report["settings"]["T_K"]["source"] == "stated"
    assert report["quantum"]["S_J_per_mol_K_of_dos"] > report["classical"][
        "S_J_per_mol_K_of_dos"]


def test_the_readme_quick_start_names_the_quickstart_experiment():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    quick = readme.split("## Quick start", 1)[1].split("\n## ", 1)[0]
    assert "bash experiments/quickstart/run/reproduce.sh" in quick
    assert "entrovamp svib " in quick
    # the README's one-line S_vib command, a line of its code block less its comment, is
    # the one the test above runs (the Python call is on docs/reference.md, run above too)
    command = _readme_block("bash", "entrovamp svib data/tiny/", REFERENCE).strip()
    assert command in quick, command
    lines = _readme_block("bash", "entrovamp svib data/tiny/").splitlines()
    assert command in [ln.split("#", 1)[0].strip() for ln in lines], command
    assert (TINY.parents[1] / "experiments" / "quickstart" / "run" / "reproduce.sh").is_file()


# --- the sizes the documents print, from the tracked files ------------------------------

def _tracked_mb(prefix: str) -> float:
    """Megabytes (10**6 bytes) of the tracked files under ``prefix``, from git's blobs."""
    import subprocess
    repo = TINY.parents[1]
    listing = subprocess.run(["git", "-C", str(repo), "ls-files", "-s", "--", prefix],
                             capture_output=True, text=True, check=True).stdout.split("\n")
    shas = [ln.split()[1] for ln in listing if ln.strip()]
    sizes = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-check=%(objectsize)"],
                           input="\n".join(shas) + "\n", capture_output=True, text=True,
                           check=True).stdout.split()
    return sum(int(s) for s in sizes) / 1e6


def test_the_documents_print_the_sizes_of_the_tracked_toy_data():
    """data/README.md and data/tiny/README.md give the sizes of what is tracked under
    data/tiny/, at the precision they print (0.1 MB)."""
    whole = _tracked_mb("data/tiny")
    demo = _tracked_mb("data/tiny/es_agi_demo_run")
    rest = whole - demo
    data = " ".join((TINY.parent / "README.md").read_text().split())
    tiny = " ".join((TINY / "README.md").read_text().split())
    assert f"**`data/tiny/`** ({whole:.1f} MB)" in data
    assert f"its encoding ({rest:.1f} MB)" in data and f"run ({demo:.1f} MB)" in data
    assert f"{rest:.1f} MB for the slice and its cache, {demo:.1f} MB for the" in tiny
