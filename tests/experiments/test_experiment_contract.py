"""The experiment contract and the figures contract, both enforced.

`experiments/README.md` states five required slots. `figures/` is the other half:
one tree parallel to `experiments/`, holding every paper figure and the plot-ready
arrays they read, under one hard rule -- **the figure code may not read a
trajectory, a checkpoint or a data root**. A rule that lives only in a README is a
rule that erodes; this repository already lost a design invariant that way, one
comment at a time, until seven violations had piled up.

figdata/ and figures/ used to be two of the experiment's own slots, so the same
plot-ready array could exist under two experiments and drift. They are now one tree:
each figure is a directory `figures/<dir>/` with its own `figdata/` beside its
`draw.py`.
The size caps and the forbidden-token scan moved to figures/ rather than being dropped.

These tests do two things:

1. check every real experiment directory and the real figures/ tree, and
2. check the CHECKERS, against a synthetic experiment and a synthetic figures tree
   that must pass, and a set of deliberately broken ones that must each fail.

(2) matters because a checker with nothing to check is green for the wrong reason.
Without it this file would stay green if the checker itself were broken.
"""
import json
import re
import textwrap
from pathlib import Path

import pytest
import yaml

from entrovamp.spec import SystemSpec

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "experiments"
FIGURES = REPO / "figures"

REQUIRED_SLOTS = ("README.md", "system.yaml", "configs", "run", "expected")
#: An enhanced-sampling experiment (`es_*`) has one more slot: `analysis/`, the
#: plain-Python readers and estimators (COLVAR, dump frames, order parameters, onset)
#: its `run/` steps drive. They are experiment code, not package code -- they
#: name a CV label, a threshold and a time origin that belong to one campaign -- and
#: `experiments/` is not a package, so tests load them by path (tests/_es.py).
ES_EXTRA_SLOTS = ("analysis",)
#: The enhanced-sampling experiments that must exist. Listed, not discovered, so that
#: deleting one is a red test rather than a smaller loop.
ES_EXPERIMENTS = ("es_agi",)

# WHAT FIGURE CODE MAY READ, stated positively first because the negative list below
# was once read as forbidding something it should not:
#
#   * everything under `figures/*/figdata/**` -- the plot-ready arrays, which is what
#     the producers write and what a figure draws; and
#   * `experiments/*/expected/*.json`, read-only -- a value an experiment pins there may
#     be read at draw time instead of being copied into figdata/, and the figure's
#     figdata/provenance.md names it. Some of those values this repository computes and
#     its tests reproduce against the pin (the AgI S_config and S_vib values of Fig. 2 and
#     fig:agi_hongliu); some it only carries (the Hong-Liu values of the same figures,
#     computed outside this repository, and the measured transition entropy of AgI, which
#     Fig. 2 reads and the AgI entropy table's reduction copies, pinned by sha256). Everything else a
#     figure shows is in its figdata/.
#
# The second allowance is DELIBERATE and it does not weaken anything. The property the
# rule protects is that a bare clone can redraw every panel; a golden table is
# committed, tiny and has no data behind it, so a clone still can. The alternative --
# copying those values into figdata/ as well -- would create a second copy of a pinned
# number, which is the drift this whole tree exists to remove. What is still
# forbidden is everything that needs DATA to exist: a trajectory, a checkpoint, a data
# root, $ENTROVAMP_DATA, and anything else under an experiment (its figdata/, its
# configs/, its system.yaml, its run/). A figure that reads a config is reading a
# declaration it cannot check; a figure that reads an experiment's figdata/ is reading
# the copy this move deleted.
#
# Note on `resolve`: the data-root resolver is entrovamp.paths.resolve, but
# `Path(__file__).resolve()` is both harmless and idiomatic, and figure code needs it
# to find figdata/. So the rule names the resolver's module and its import, not every
# method called resolve -- the broader pattern produced a false positive on the first
# real figure script written against it.
FORBIDDEN_IN_FIGURES = (
    "EncodeCache", "parse_lammps_dump", "load_xyz_trajectories",
    "entrovamp.paths", "import resolve", "data_root(",
    "torch.load", "load_model",
    ".dump", ".xyz", ".ckpt", "/scratch/", "/home/",
    # a data root, however it is spelled
    "ENTROVAMP_DATA",
    # every config, spec and grid in this repository is YAML, and figure code has no
    # business reading a declaration: it draws numbers, it does not re-derive them
    ".yaml", ".yml",
    "checkpoints", "encode_cache",
)

#: The same rule again, as paths rather than as tokens: a reference INTO an experiment
#: is allowed only when its next component is `expected`. Two forms, because there are
#: two ways to write the same read, and both must be caught:
#:
#:   1. a Path join out of quoted literals -- `EXPERIMENTS / "entropy_agi" / "expected"`
#:      is allowed, `EXPERIMENTS / "entropy_agi" / "figdata"` is not;
#:   2. one string literal carrying the whole path, when it ends in a data extension --
#:      `"experiments/entropy_agi/figdata/panel.json"`.
#:
#: Both are deliberately anchored on syntax a READ has and PROSE does not: quotes
#: around each joined component, or a data extension at the end. A `draw.py` and the
#: notebook both name `experiments/*/run/03_analyze.sh` in a message, to tell the reader
#: where a missing report comes from, and a rule that could not tell that from a read
#: would make the honest message the violation.
FORBIDDEN_FIGURE_PATHS = (
    (re.compile(r"""(?i)experiments["']?\s*/\s*["'][^"'\n]+["']\s*/\s*["']"""
                r"""(?!expected["'])([^"'\n]+)["']"""),
     "joins a path to something other than expected/ under an experiment"),
    (re.compile(r"""(?i)experiments/[^"'\s/]+/(?!expected/)"""
                r"""[^"'\s]*\.(?:json|npz|npy|csv)"""),
     "names a data file under an experiment that is not in expected/"),
)


MAX_FIGDATA_FILE = 5 * 1024 * 1024
MAX_FIGDATA_TOTAL = 50 * 1024 * 1024
#: figures/paper_figures.ipynb is committed EXECUTED, its outputs stored (the PNGs it
#: shows, downscaled to 110 dpi): a reader sees every figure without running anything.
#: The cap keeps those pictures from growing into a second copy of the figures.
MAX_NOTEBOOK = 4 * 1024 * 1024
#: The groups of figures/ that hold artifact directories one level down
#: (figures/common/paper.py GROUPS): si/<name>/ and earlier/<name>/.
FIGURE_GROUPS = ("si", "earlier")
#: Text a stored output must not carry: a machine's path, of any root (an absolute path,
#: "/<dir>/...", or a home-relative "~/..." one, at the start of a word), and whatever
#: tests/test_package_invariants.py calls a machine path or an account id (imported, so
#: the two guards cannot drift apart). Units such as "J/mol/K" do not start a word with "/".
_OUTPUT_PATH = re.compile(r"(?:^|(?<=[\s\"'(=:,]))(?:/[\w.@+-]+/|~/)")


def output_hits(text: str) -> list[str]:
    """The machine paths and account ids in a stored output's text (none: [])."""
    from test_package_invariants import machine_path_hits
    hits = [m.group(0) for m in _OUTPUT_PATH.finditer(text)]
    for line in text.splitlines():
        hits += machine_path_hits(line)
    return hits


def check_experiment(path: Path) -> list[str]:
    """Return a list of contract violations for one experiment directory."""
    problems = []

    slots = REQUIRED_SLOTS + (ES_EXTRA_SLOTS if path.name.startswith("es_") else ())
    for slot in slots:
        target = path / slot
        if not target.exists():
            problems.append(f"missing slot: {slot}")
        elif slot.endswith(".md") or slot.endswith(".yaml"):
            if not target.is_file():
                problems.append(f"{slot} must be a file")
        elif not target.is_dir():
            problems.append(f"{slot} must be a directory")

    spec_path = path / "system.yaml"
    if spec_path.is_file():
        try:
            SystemSpec.from_yaml(spec_path)
        except Exception as exc:                      # the schema is the gate
            problems.append(f"system.yaml does not validate: {exc}")

    # No shipped analysis config may declare `m: 0`. It is not a coordination
    # number: it is the pipeline's UNCONDITIONED sentinel ("run the scan, report the
    # unconditioned S_atom"), and it was used in two configs to mean something else
    # entirely -- "this phase is exchangeable" -- which the SIEVE decides from the
    # data, on the decision window, before m is read. The two were conflated in the
    # configs, the run scripts and a README before the CN moved into system.yaml's
    # first_shell_cn, where a phase with no first shell simply has no entry. A
    # nonzero m is still allowed here: that is the sensitivity-scan override.
    configs = path / "configs"
    if configs.is_dir():
        for cfg_path in sorted(configs.rglob("*.yaml")):
            try:
                cfg = yaml.safe_load(cfg_path.read_text()) or {}
            except Exception as exc:
                problems.append(f"configs/{cfg_path.name} is not valid YAML: {exc}")
                continue
            if isinstance(cfg, dict) and cfg.get("m") == 0:
                problems.append(
                    f"configs/{cfg_path.name} declares m: 0. That is the "
                    f"unconditioned sentinel, not 'this phase is exchangeable' -- "
                    f"the sieve decides that. A phase with no first shell gets no "
                    f"first_shell_cn entry in system.yaml instead")

    problems += svib_unstated(path)
    return problems


def svib_unstated(path: Path) -> list[str]:
    """svib configs whose ``kind`` or ``quadrature`` would come from a driver default.

    Every report carries both kinds, but the top-level S_vib is the SELECTED kind's,
    and the driver's default kind moved (quantum -> classical, 2026-11-14). A shipped
    number must not move with a default, so every ``configs/svib_*.yaml`` states
    ``kind`` and ``quadrature``, or inherits them from its ``system.yaml``
    (``svib_kind`` / ``svib_quadrature``).
    """
    problems = []
    spec_data = {}
    spec_path = path / "system.yaml"
    if spec_path.is_file():
        spec_data = yaml.safe_load(spec_path.read_text()) or {}
    for cfg_path in sorted((path / "configs").glob("svib_*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        for key in ("kind", "quadrature"):
            # `kind: null` is "not stated" to the driver, so it is here too
            if cfg.get(key) is None and spec_data.get(f"svib_{key}") is None:
                problems.append(
                    f"configs/{cfg_path.name} states no {key!r} and system.yaml no "
                    f"'svib_{key}': its S_vib would follow the driver's default")
    return problems


#: What a `figures/<dir>/figdata/` is allowed to contain, as `<dir>/<file>`. A whitelist
#: rather than a pattern, because the failure this guards is a file arriving under the
#: name a PRODUCER generates instead of the artifact name committed here --
#: `entropy_alpha.json` beside `tab_agi_entropy.json` is two copies of one number,
#: and the second one is the one nothing reads and nothing updates. Every figdata/ may
#: also hold its `provenance.md`, the note saying where its arrays came from.
#:
#: The LPS grid is the one pattern entry: `entropy_<phase>_<element>_<T>K.json` was the
#: name an earlier grid driver wrote into figdata/. No step writes such a file under
#: figures/ now, so the pattern only keeps such a name from being called a stray copy.
FIGDATA_ARTIFACTS = {
    "fig2_toy_agi/toy.npz": "Fig. 2 (a-d): the three-well model",
    "fig2_toy_agi/rdf_states.npz": "Fig. 2 (e): Ag-Ag g(r) of the gamma-AgI states",
    "fig2_toy_agi/cells.npz": "Fig. 2 (e): the size of the state cell renders",
    "fig2_toy_agi/cell_sigma0.png": "Fig. 2 (e): VESTA cell of a state, at its embedded size",
    "fig2_toy_agi/cell_sigma1.png": "Fig. 2 (e): VESTA cell of a state, at its embedded size",
    "fig2_toy_agi/cell_sigma2.png": "Fig. 2 (e): VESTA cell of a state, at its embedded size",
    "fig2_toy_agi/cell_sigma3.png": "Fig. 2 (e): VESTA cell of a state, at its embedded size",
    "fig2_toy_agi/cell_sigma4.png": "Fig. 2 (e): VESTA cell of a state, at its embedded size",
    "fig2_toy_agi/legend_sphere_I.png": "Fig. 2 (e): the key's I sphere",
    "fig2_toy_agi/legend_sphere_Ag.png": "Fig. 2 (e): the key's Ag sphere",
    "fig2_toy_agi/legend_sphere_centralAg.png": "Fig. 2 (e): the key's central-Ag sphere",
    "fig3_lps/fig3_lps.npz": "Fig. 3 (b-e): S_config(Li), 450 K eigenvalues, Li timescales, free energies",
    "fig3_lps/structure_gamma.png": "Fig. 3 (a): the gamma render, cropped and resized as drawn",
    "fig3_lps/structure_beta.png": "Fig. 3 (a): the beta render, cropped and resized as drawn",
    "fig3_lps/structure_alpha.png": "Fig. 3 (a): the alpha render, cropped and resized as drawn",
    "fig4_agi_es/fig4_agi_es.npz": "Fig. 4 (b, c): strips, pre-binned per-Ag CV maps, tracks, snapshots",
    "fig4_agi_es/schematic.pdf": "Fig. 4 (a): the manuscript's method schematic, a static vector file",
    "ed1_sd_gallery/ed1_sd_gallery.npz":
        "Extended Data Fig. 1: the eight gallery panels (iodine discs, letters, camera) and the 18 sd runs",
    "ed2_agi_es_latent/ed2_agi_es_latent.npz":
        "Extended Data Fig. 2 (b, c): Fig. 4's arrays on the latent runs",
    "ed2_agi_es_latent/schematic.pdf":
        "Extended Data Fig. 2 (a): the manuscript's method schematic for it, a static vector file",
    "si/lps_potential/si_lps_potential.npz":
        "fig:si_lps_potential: energies and forces of the fine-tuned potential against DFT, held-out set",
    "si/agi_msd/si_agi_msd.npz": "fig:Ag_msd: the MSD of Ag and I in the three AgI phases at 400 K",
    "si/alanine/molecule.png": "fig:alanine (a): the alanine dipeptide as the research script rendered it",
    "si/alanine/molecule_atoms.npz": "fig:alanine (a): atom centres of that render",
    "si/alanine/fes.npz": "fig:alanine (b): F(phi, psi) of the raw MD",
    "si/alanine/eigenvalues_k8.npz": "fig:alanine (c): eigenvalues of the K = 8 model",
    "si/alanine/states_k4.npz": "fig:alanine (d): phi, psi and the K = 4 state of every frame",
    "si/agi_ksel/eigenvalues.npz": "fig:agi_ksel: the Ag transition-matrix eigenvalues of six AgI models",
    "si/lps_nstates/si_lps_nstates.npz":
        "fig:si_lps_nstates: the number of Li and S states of the three Li3PS4 polymorphs",
    "si/lps_lagscan_gamma/si_lps_lagscan_gamma.npz":
        "fig:si_lps_lagscan_gamma: Li eigenvalues against lag of the K and K + 1 models, gamma",
    "si/lps_lagscan_beta/si_lps_lagscan_beta.npz":
        "fig:si_lps_lagscan_beta: Li eigenvalues against lag of the K and K + 1 models, beta",
    "si/lps_lagscan_alpha/si_lps_lagscan_alpha.npz":
        "fig:si_lps_lagscan_alpha: Li eigenvalues against lag of the K and K + 1 models, alpha",
    "si/lps_md/si_lps_md.npz":
        "fig:si_lps_md: U, V, S_vib and D_Li against T, and the gamma P-P g(r), of Li3PS4",
    "si/lps_sconfig/si_lps_sconfig.npz":
        "fig:si_lps_sconfig: S_config of the Li3PS4 cell and its Li and S parts",
    "si/lps_mscan/si_lps_mscan.npz":
        "fig:si_lps_mscan: S_loc of Li against m at 350-700 K",
    "si/lps_sitemap/si_lps_sitemap.npz":
        "fig:si_lps_sitemap: shares of each learned Li state on the Li site families, 350 and 450 K",
    "si/agi_hongliu/hong_liu_windows.npz": "fig:agi_hongliu: the Hong-Liu window scan of AgI",
    "si/lps_timescales/si_lps_timescales.npz":
        "fig:si_lps_timescales: short-visit shares of Li and the Li partial spectra at 300-800 K",
    "si/lps_directsum/si_lps_directsum.npz":
        "fig:si_lps_directsum: excess entropy rows, onsets, integrated and direct-sum F",
    "si/lps_t0scan/si_lps_t0scan.npz": "fig:si_lps_t0scan: F - F_gamma and F_alpha - F_beta for four T0",
    "si/tab_agi_entropy/tab_agi_entropy.json":
        "tab:agi_entropy: every number it prints, per block and row",
    "si/tab_es/tab_es.json": "tab:es: every cell of the enhanced-sampling settings",
    "si/tab_es_products/tab_es_products.json":
        "Table S7 (tab:es_products): products of the h_alpha runs, a row per encoder",
}
#: The figdata files allowed over MAX_FIGDATA_FILE, each with its own cap and the reason.
#: An exception is listed here, by name, rather than avoided by splitting a file in two:
#: the cap is a statement about what is committed, and a split would only hide the size.
FIGDATA_SIZE_EXCEPTIONS = {
    "si/alanine/states_k4.npz": (
        8 * 1024 * 1024,
        "fig:alanine (d) draws all 750 000 frames with a density-scaled opacity, so every point "
        "changes the picture: every 2nd frame alone moves 14 522 px at 200 dpi. float32 "
        "angles and int8 states are 6.75 MB (6 750 768 bytes), stored uncompressed"),
}
LPS_GRID_POINT = re.compile(r"^entropy_(alpha|beta|gamma)_[A-Z][a-z]?_\d+K\.json$")


def check_figures_tree(path: Path) -> list[str]:
    """Return a list of contract violations for one `figures/` tree.

    Two rules, both of which used to be checked per experiment and are now checked
    once: the figure code (every `figures/<dir>/draw.py`, `figures/si/<dir>/draw.py`,
    `figures/earlier/<dir>/draw.py`, `figures/common/*.py` and the notebook's cells)
    reads figdata/ and an experiment's expected/*.json, nothing else, and the figdata/
    directories stay small enough to commit. The size caps are the experiment's old
    ones, unchanged: per file, and over every figdata/ of the tree together. The
    notebook is committed executed: its stored outputs come from one run of every cell
    in order, carry no machine path, and the file stays under MAX_NOTEBOOK.
    """
    problems = []

    groups = [g for g in FIGURE_GROUPS if (path / g).is_dir()]
    scripts = (list(path.glob("*.py")) + list(path.glob("*.ipynb"))
               + list(path.glob("*/*.py"))
               + [s for g in groups for s in path.glob(f"{g}/*/*.py")])
    for script in sorted(scripts):
        name = script.relative_to(path).as_posix()
        text = script.read_text()
        if script.suffix == ".ipynb":
            try:                       # the cells' code and text, not the stored pictures
                text = "\n".join("".join(c.get("source", ""))
                                  for c in json.loads(text).get("cells", []))
            except ValueError:
                pass
        for token in FORBIDDEN_IN_FIGURES:
            if token in text:
                problems.append(
                    f"{name} reads data ({token!r}): figure code may read "
                    f"figdata/ and experiments/*/expected/*.json, nothing else")
        for pattern, why in FORBIDDEN_FIGURE_PATHS:
            hit = pattern.search(text)
            if hit:
                problems.append(
                    f"{name} {why} ({hit.group(0)!r}): figure code may read "
                    f"figdata/ and experiments/*/expected/*.json, nothing else")

    notebooks = sorted(path.glob("*.ipynb"))
    for nb_path in notebooks:
        try:
            nb = json.loads(nb_path.read_text())
        except Exception as exc:
            problems.append(f"{nb_path.name} is not valid JSON: {exc}")
            continue
        cells = nb.get("cells", [])
        code = [c for c in cells if c.get("cell_type") == "code"]
        counts = [c.get("execution_count") for c in code]
        if any(c is not None for c in counts) or any(c.get("outputs") for c in code):
            if counts != list(range(1, len(code) + 1)):
                problems.append(
                    f"{nb_path.name}: its stored outputs are not those of one run of every "
                    f"cell in order (execution counts {counts}); rerun it top to bottom")
        for i, cell in enumerate(cells):
            for out in cell.get("outputs", []):
                shown = "".join(out.get("text", "")) + "".join(
                    "".join(v) for k, v in out.get("data", {}).items()
                    if k.startswith("text/"))
                shown += "".join(out.get("traceback", []))
                for hit in sorted(set(output_hits(shown))):
                    problems.append(
                        f"{nb_path.name} cell {i}: a stored output names a machine "
                        f"path or an account id ({hit!r})")
                if out.get("output_type") == "error":
                    problems.append(f"{nb_path.name} cell {i}: a stored output is an error")
        if nb_path.stat().st_size > MAX_NOTEBOOK:
            problems.append(
                f"{nb_path.name} is {nb_path.stat().st_size / 1e6:.1f} MB, over the "
                f"{MAX_NOTEBOOK / 1e6:.0f} MB cap: show its figures smaller")

    folders = sorted(p for p in path.glob("*/figdata") if p.is_dir())
    folders += sorted(p for g in groups for p in path.glob(f"{g}/*/figdata") if p.is_dir())
    if not folders:
        problems.append("missing figdata/: no figures/<dir>/figdata/ in the tree")
        return problems

    total = 0
    for figdata in folders:
        owner = figdata.parent.relative_to(path).as_posix()
        for f in sorted(figdata.rglob("*")):
            if not f.is_file() or f.name == ".gitkeep":
                continue
            rel = f"{owner}/figdata/{f.relative_to(figdata).as_posix()}"
            size = f.stat().st_size
            total += size
            cap = FIGDATA_SIZE_EXCEPTIONS.get(f"{owner}/{f.name}", (MAX_FIGDATA_FILE,))[0]
            if size > cap:
                problems.append(
                    f"{rel} is {size / 1e6:.1f} MB, over the "
                    f"{cap / 1e6:.0f} MB per-file cap; it belongs outside the repository")
            if (f"{owner}/{f.name}" not in FIGDATA_ARTIFACTS
                    and f.name != "provenance.md"
                    and not LPS_GRID_POINT.match(f.name)):
                problems.append(
                    f"{rel} is not a known paper artifact. A figdata/ is named by "
                    f"artifact; a file under a producer's own name is the second copy "
                    f"of a number, which is what this tree exists to prevent. Either add "
                    f"it to FIGDATA_ARTIFACTS or repoint the producer's `out:` at the "
                    f"artifact name")
    if total > MAX_FIGDATA_TOTAL:
        problems.append(
            f"figdata/ totals {total / 1e6:.1f} MB over every figure, over the "
            f"{MAX_FIGDATA_TOTAL / 1e6:.0f} MB cap")

    return problems


# --------------------------------------------------------------------------
# 1. the real experiments
# --------------------------------------------------------------------------

def _real_experiments():
    if not EXPERIMENTS.is_dir():
        return []
    return [d for d in sorted(EXPERIMENTS.iterdir())
            if d.is_dir() and not d.name.startswith((".", "_"))]


def test_every_experiment_satisfies_the_contract():
    """Loops rather than parametrizes: an empty parametrize auto-SKIPS, and a
    skip here would mean the contract silently stops being checked the moment the
    directory is empty -- precisely what tests/conftest.py forbids."""
    failures = {}
    for path in _real_experiments():
        problems = check_experiment(path)
        if problems:
            failures[path.name] = problems
    assert not failures, "\n".join(
        f"{name}:\n  " + "\n  ".join(ps) for name, ps in failures.items())


def test_every_enhanced_sampling_experiment_exists_and_has_its_analysis_slot():
    """The `es_*` shape, on the experiments that must have it. A loop over the
    discovered directories cannot notice one that is missing, so they are named."""
    for name in ES_EXPERIMENTS:
        path = EXPERIMENTS / name
        assert path.is_dir(), f"experiments/{name} does not exist"
        assert check_experiment(path) == [], (name, check_experiment(path))
        assert (path / "analysis").is_dir(), f"{name} has no analysis/ slot"


def test_the_checker_requires_the_analysis_slot_only_for_es_experiments(tmp_path):
    es = _make_experiment(tmp_path / "es_demo")
    assert "missing slot: analysis" in check_experiment(es)
    (es / "analysis").mkdir()
    assert check_experiment(es) == []
    assert check_experiment(_make_experiment(tmp_path / "entropy_demo")) == []


def test_the_real_figures_tree_satisfies_the_contract():
    """The other half of the contract, on the tree that actually exists."""
    assert FIGURES.is_dir(), "figures/ is where every paper figure lives; it must exist"
    problems = check_figures_tree(FIGURES)
    assert not problems, "figures/:\n  " + "\n  ".join(problems)


def test_the_experiments_directory_documents_the_contract():
    """The README is the human half of this file; it must not drift away."""
    readme = EXPERIMENTS / "README.md"
    assert readme.is_file(), "experiments/README.md is the contract; it must exist"
    text = readme.read_text()
    for slot in REQUIRED_SLOTS:
        assert slot in text, f"README does not document the {slot} slot"
    # the two facts a reader most needs, and the one honest exclusion
    assert "figdata" in text and "may not read" in text
    assert "figures/" in text, "the README must say where figures now live"
    assert "Figma" in text, "Fig. 1 is hand-drawn; the README must say so"


# --------------------------------------------------------------------------
# 2. the checker itself, against known-good and known-bad experiments
# --------------------------------------------------------------------------

_GOOD_SPEC = {
    "name": "Demo",
    "data_root": "demo",
    "timestep_fs": 10,
    "type_map": {1: 47, 2: 53},
    "phases": {"alpha": {"files": ["alpha-400K.dump"], "temperature_K": 400}},
}


def _make_experiment(root: Path, *, spec=None, skip_slots=()):
    root.mkdir(parents=True, exist_ok=True)
    for slot in REQUIRED_SLOTS:
        if slot in skip_slots:
            continue
        if slot == "README.md":
            (root / slot).write_text("# demo\n")
        elif slot == "system.yaml":
            (root / slot).write_text(yaml.safe_dump(spec if spec is not None
                                                    else _GOOD_SPEC))
        else:
            (root / slot).mkdir(exist_ok=True)
    if "expected" not in skip_slots:
        (root / "expected" / "numbers.json").write_text(json.dumps({"S_config": 1.0}))
    return root


#: A notebook the checker must accept: never run (no outputs, no execution counts).
_CLEAN_NOTEBOOK = {
    "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
               "outputs": [], "source": ["import paper\n"]},
              {"cell_type": "markdown", "metadata": {}, "source": ["# demo\n"]}],
    "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
}


def _make_figures_tree(root: Path, *, panels_body="", notebook=None,
                       figdata=("tab_agi_entropy.json",)):
    """A synthetic figures/ tree: one figure directory, si/tab_agi_entropy/, whose figdata/
    holds ``figdata`` and whose draw.py is ``panels_body``."""
    figure = root / "si" / "tab_agi_entropy"
    (figure / "figdata").mkdir(parents=True, exist_ok=True)
    for name in figdata:
        (figure / "figdata" / name).write_text(json.dumps({"S_config": 1.0}))
    if panels_body:
        (figure / "draw.py").write_text(textwrap.dedent(panels_body))
    if notebook is not None:
        (root / "paper_figures.ipynb").write_text(json.dumps(notebook))
    return root


def test_the_checker_passes_a_well_formed_experiment(tmp_path):
    assert check_experiment(_make_experiment(tmp_path / "demo")) == []


def test_every_shipped_svib_config_states_its_kind_and_quadrature():
    """No S_vib in the repository depends on a driver default. Listed as well as
    checked: a loop that found no svib config would pass for the wrong reason."""
    found = sorted(p.relative_to(EXPERIMENTS).as_posix()
                   for p in EXPERIMENTS.glob("*/configs/svib_*.yaml"))
    assert {"entropy_agi/configs/svib_alpha.yaml", "entropy_agi/configs/svib_cubic.yaml",
            "entropy_agi/configs/svib_hcp.yaml"} <= set(found), found
    problems = [p for exp in _real_experiments() for p in svib_unstated(exp)]
    assert not problems, "\n".join(problems)


def test_the_checker_catches_an_svib_config_that_leans_on_a_default(tmp_path):
    exp = _make_experiment(tmp_path / "demo")
    (exp / "configs" / "svib_alpha.yaml").write_text(
        yaml.safe_dump({"traj_file": "a.dump", "kind": "classical"}))
    problems = check_experiment(exp)
    assert len(problems) == 1 and "'quadrature'" in problems[0], problems
    # stating it in system.yaml, once for the system, is the other way to satisfy it
    (exp / "system.yaml").write_text(yaml.safe_dump(
        {**_GOOD_SPEC, "svib_quadrature": "exact"}))
    assert check_experiment(exp) == []
    (exp / "configs" / "svib_alpha.yaml").write_text(
        yaml.safe_dump({"traj_file": "a.dump"}))
    assert ["'kind'" in p for p in check_experiment(exp)] == [True]
    # `kind: null` is "not stated" to the driver, so it is to the checker too
    (exp / "configs" / "svib_alpha.yaml").write_text(
        yaml.safe_dump({"traj_file": "a.dump", "kind": None}))
    assert ["'kind'" in p for p in check_experiment(exp)] == [True]


def test_the_figures_checker_passes_a_well_formed_tree(tmp_path):
    good = _make_figures_tree(tmp_path / "figures", notebook=_CLEAN_NOTEBOOK,
                              panels_body="""
        import numpy as np
        from pathlib import Path
        # Path.resolve() is how draw.py finds figdata/. It must not be confused
        # with the package's data-root resolver -- it was, once, and the rule now
        # names that module rather than every method called resolve. (This comment
        # deliberately does not spell the module name: the checker scans comments
        # too, which is the safer default.)
        here = Path(__file__).resolve().parent
        d = np.load(here / "figdata" / "panel.npz")
        print(d["x"])
    """)
    assert check_figures_tree(good) == []


@pytest.mark.parametrize("slot", REQUIRED_SLOTS)
def test_the_checker_catches_every_missing_slot(tmp_path, slot):
    bad = _make_experiment(tmp_path / f"no_{slot}", skip_slots=(slot,))
    problems = check_experiment(bad)
    assert any(slot in p for p in problems), f"missing {slot} was not reported"


@pytest.mark.parametrize("line", [
    'from entrovamp.data import EncodeCache',
    'cache = EncodeCache("run")',
    'traj = parse_lammps_dump("a.dump", type_map={1: 47})',
    'import torch; torch.load("best.ckpt")',
    'p = "/scratch/users/someone/Data/AgI/alpha.dump"',
    'from entrovamp.paths import resolve',
    'from entrovamp.paths import data_root; data_root()',
])
def test_the_checker_catches_figure_code_reading_data(tmp_path, line):
    """Once for a draw.py and once for the notebook: the notebook is figure code too,
    and a cell that opened a trajectory would defeat the rule just as completely."""
    bad = _make_figures_tree(tmp_path / "leaky", panels_body=f"{line}\n")
    assert any("may read figdata/" in p for p in check_figures_tree(bad)), line

    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": [line]}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    bad_nb = _make_figures_tree(tmp_path / "leaky_nb", notebook=nb)
    assert any("may read figdata/" in p
               for p in check_figures_tree(bad_nb)), line


#: The one read outside figdata/ that the rule allows, and the near-misses that must
#: still fail. Every entry is a line of figure code; True means the checker must accept
#: the tree it sits in.
_FIGURE_READS = [
    # ALLOWED: the golden table, which is committed, tiny, and the only copy of the
    # constants this repository does not compute
    ('T = EXPERIMENTS / "entropy_agi" / "expected" / "agi_entropy.json"', True),
    ('T = Path("../experiments/entropy_agi/expected/agi_entropy.json")', True),
    # ALLOWED: prose naming where a missing report comes from. A draw.py and the
    # notebook both do this, and a rule that called it a read would make the honest
    # message the violation.
    ('# regenerate with experiments/entropy_agi/run/03_analyze.sh', True),
    ('raise SystemExit("run experiments/entropy_agi/run/04_svib.sh first")', True),
    # FORBIDDEN: the experiment-local figdata this move deleted -- reading it is
    # reading the second copy of a quoted number
    ('d = EXPERIMENTS / "entropy_agi" / "figdata" / "entropy_alpha.json"', False),
    ('d = Path("../experiments/entropy_agi/figdata/entropy_alpha.json")', False),
    # FORBIDDEN: a declaration. A figure draws numbers; it does not re-derive them,
    # and everything declarative in this repository is YAML.
    ('cfg = yaml.safe_load(open("../experiments/entropy_agi/configs/svib_alpha.yaml"))',
     False),
    ('spec = EXPERIMENTS / "entropy_agi" / "system.yaml"', False),
    # FORBIDDEN: a data root, however it is spelled
    ('root = os.environ["ENTROVAMP_DATA"]', False),
    ('cache = Path(root) / "checkpoints" / "run" / "encode_cache"', False),
]


@pytest.mark.parametrize("line,allowed", _FIGURE_READS,
                         ids=[f"{'ok' if a else 'no'}:{l[:40]}"
                              for l, a in _FIGURE_READS])
def test_the_checker_allows_the_golden_table_and_nothing_else_outside_figdata(
        tmp_path, line, allowed):
    """The rule is `figdata/**` plus `experiments/*/expected/*.json`, read-only.

    The second allowance exists because the alternative is worse: a figure draws values
    an experiment pins in expected/ (the Hong-Liu values, which this repository never
    computes), and transcribing them into figdata/ would make a second copy of a quoted number -- the
    exact drift the one figures/ tree was created to remove. A golden table is
    committed, so a bare clone still redraws every panel, which is the property the
    rule protects. Nothing else under an experiment is readable.
    """
    tree = _make_figures_tree(tmp_path / ("ok" if allowed else "bad"),
                              panels_body=f"{line}\n")
    problems = check_figures_tree(tree)
    if allowed:
        assert problems == [], f"{line} must be allowed"
    else:
        assert any("may read figdata/" in p for p in problems), f"{line} must fail"


def test_the_checker_catches_an_invalid_system_yaml(tmp_path):
    bad = _make_experiment(tmp_path / "badspec", spec={"name": "X"})  # no phases
    problems = check_experiment(bad)
    assert any("does not validate" in p for p in problems)


def test_the_checker_catches_a_config_that_declares_m_zero(tmp_path):
    """The known-bad case for the rule above, so the rule is not vacuous.

    A nonzero m must still pass: an analysis config overriding the spec's CN is how
    a sensitivity scan on m is expressed, and forbidding that would make the rule
    about spelling rather than about the conflation it exists to prevent.
    """
    exp = _make_experiment(tmp_path / "demo")
    cfg = exp / "configs" / "entropy_alpha.yaml"
    cfg.write_text(yaml.safe_dump({"run_dir": "x", "element": "Ag", "m": 0}))
    assert any("m: 0" in p for p in check_experiment(exp)), check_experiment(exp)

    cfg.write_text(yaml.safe_dump({"run_dir": "x", "element": "Ag", "m": 12}))
    assert not [p for p in check_experiment(exp) if "m: 0" in p]

    cfg.write_text(yaml.safe_dump({"run_dir": "x", "element": "Ag"}))
    assert check_experiment(exp) == []


def test_the_checker_catches_an_oversized_figdata_file(tmp_path):
    big = _make_figures_tree(tmp_path / "heavy")
    (big / "si" / "tab_agi_entropy" / "figdata" / "tab_agi_entropy.json").write_bytes(
        b"\0" * (MAX_FIGDATA_FILE + 1))
    problems = check_figures_tree(big)
    assert any("per-file cap" in p for p in problems)


def test_a_size_exception_is_named_reasoned_and_still_capped(tmp_path):
    """An exception lifts the cap for its own file only, to its own allowance, and every
    one carries a reason and names a file that is committed."""
    for name, (cap, why) in FIGDATA_SIZE_EXCEPTIONS.items():
        assert cap > MAX_FIGDATA_FILE and why.strip(), name
        owner, fname = name.rsplit("/", 1)
        assert (FIGURES / owner / "figdata" / fname).is_file(), name
        assert name in FIGDATA_ARTIFACTS, name
    tree = _make_figures_tree(tmp_path / "exc", figdata=())
    alanine = tree / "si" / "alanine" / "figdata"
    alanine.mkdir(parents=True)
    cap = FIGDATA_SIZE_EXCEPTIONS["si/alanine/states_k4.npz"][0]
    (alanine / "states_k4.npz").write_bytes(b"\0" * (MAX_FIGDATA_FILE + 1))
    assert check_figures_tree(tree) == []
    (alanine / "states_k4.npz").write_bytes(b"\0" * (cap + 1))
    assert any("per-file cap" in p for p in check_figures_tree(tree))
    # the same size under another name is not excused
    (alanine / "states_k4.npz").unlink()
    (tree / "si" / "tab_agi_entropy" / "figdata" / "tab_agi_entropy.json").write_bytes(
        b"\0" * (MAX_FIGDATA_FILE + 1))
    assert any("per-file cap" in p for p in check_figures_tree(tree))


def test_the_checker_catches_an_oversized_figdata_total(tmp_path):
    big = _make_figures_tree(tmp_path / "bulk")
    for i in range(11):                       # 11 x 4.9 MB > 50 MB
        (big / "si" / "tab_agi_entropy" / "figdata" / f"entropy_alpha_Li_{300 + i}K.json").write_bytes(
            b"\0" * (49 * 1024 * 1024 // 10))
    problems = check_figures_tree(big)
    assert any("totals" in p and "cap" in p for p in problems)


def test_the_checker_catches_a_figdata_file_under_a_producers_own_name(tmp_path):
    """The drift this whole directory exists to prevent, made concrete.

    `entropy_alpha.json` is what AgI's run/03_analyze.sh writes today. If it lands in
    figures/si/tab_agi_entropy/figdata/ beside the committed `tab_agi_entropy.json`, the same number
    exists twice and only one of them is read. An LPS grid point must still pass: those
    names are generated by the driver, not chosen here.
    """
    bad = _make_figures_tree(tmp_path / "stale",
                             figdata=("tab_agi_entropy.json",
                                      "entropy_alpha.json"))
    assert any("not a known paper artifact" in p for p in check_figures_tree(bad))

    ok = _make_figures_tree(tmp_path / "grid",
                            figdata=("entropy_beta_Li_475K.json",
                                     "entropy_gamma_S_800K.json"))
    assert check_figures_tree(ok) == []


def _code(count, outputs=(), source="print(1)"):
    return {"cell_type": "code", "execution_count": count, "metadata": {},
            "outputs": list(outputs), "source": [source]}


_PRINTED = {"output_type": "stream", "name": "stdout", "text": ["4.958\n"]}


def test_the_checker_accepts_a_notebook_run_top_to_bottom(tmp_path):
    """The notebook is committed executed (figures/README.md): outputs of one run of
    every cell, in order, are what a reader opening it should see."""
    nb = {"cells": [_code(1, [_PRINTED]), {"cell_type": "markdown", "metadata": {},
                                           "source": ["# x\n"]}, _code(2)],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    good = _make_figures_tree(tmp_path / "ran", notebook=nb)
    assert check_figures_tree(good) == []


@pytest.mark.parametrize("cells, says", [
    ([_code(None, [_PRINTED]), _code(None)], "one run of every cell"),
    ([_code(1), _code(3)], "one run of every cell"),
    ([_code(1), _code(None)], "one run of every cell"),
    ([_code(1, [{"output_type": "stream", "name": "stdout",
                 # built at run time, so the planted path is not a path in this file
                 "text": ["wrote " + "/scr" "atch/users/x/out.pdf\n"]}])], "machine path"),
    # a path of another root, a home-relative one, an account id (built from pieces, as
    # tests/test_package_invariants.py plants its own)
    ([_code(1, [{"output_type": "stream", "name": "stdout",
                 "text": ["read /mnt/data/run7/x.npz\n"]}])], "machine path"),
    ([_code(1, [{"output_type": "stream", "name": "stderr",
                 "text": ["cache in " + "~" "/runs/x\n"]}])], "machine path"),
    ([_code(1, [{"output_type": "display_data", "metadata": {},
                 "data": {"text/plain": ["owner " + "e0" "123456"]}}])], "account id"),
    ([_code(1, [{"output_type": "error", "ename": "E", "evalue": "", "traceback": []}])],
     "an error"),
])
def test_the_checker_catches_a_notebook_not_run_cleanly(tmp_path, cells, says):
    """Stored outputs that are not one clean top-to-bottom run, or that name a machine's
    path, are a picture nobody can reproduce from the file it sits in."""
    nb = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    bad = _make_figures_tree(tmp_path / "dirty", notebook=nb)
    problems = check_figures_tree(bad)
    assert any(says in p for p in problems), problems


def test_the_checker_catches_an_oversized_notebook(tmp_path):
    nb = {"cells": [_code(1, [{"output_type": "display_data", "metadata": {},
                               "data": {"image/png": "A" * (MAX_NOTEBOOK + 1)}}])],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    big = _make_figures_tree(tmp_path / "big", notebook=nb)
    assert any("MB cap" in p for p in check_figures_tree(big))


def test_the_checker_reads_the_groups_of_figures(tmp_path):
    """figures/si/<name>/ and figures/earlier/<name>/ are figure directories too: their
    draw.py is scanned and their figdata/ named and capped."""
    tree = _make_figures_tree(tmp_path / "grouped")
    leaky = tree / "si" / "demo"
    (leaky / "figdata").mkdir(parents=True)
    (leaky / "draw.py").write_text("import torch\ntorch.load('x')\n")
    (leaky / "figdata" / "stray.json").write_text("{}")
    problems = check_figures_tree(tree)
    assert any(p.startswith("si/demo/draw.py reads data") for p in problems), problems
    assert any(p.startswith("si/demo/figdata/stray.json is not a known") for p in problems)


def test_the_figures_checker_catches_a_missing_figdata(tmp_path):
    bare = tmp_path / "nofigdata"
    bare.mkdir()
    assert any("missing figdata/" in p for p in check_figures_tree(bare))
