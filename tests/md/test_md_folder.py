"""md/: the per-system MD folder -- layout, manifest contract, loader, linker.

`md/<system>/results/` holds symlinks to multi-GB trajectories that live outside
the repository, plus a committed `manifest.yaml` that says what each file is.
Everything here runs on a bare clone (synthetic manifests and tiny synthetic
dumps in a temp tree) except `test_the_linked_results_pass_check`, which reads
the headers of the real linked files, a registered skip when the links are absent.
"""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
MD = REPO / "md"
SYSTEMS = ("agi", "es/agi", "li3ps4")
ONE_MB = 1024 * 1024


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, MD / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


manifest = _load("manifest")
link_results = _load("link_results")


# ---------------------------------------------------------------- synthetic data

def _run(name="r1", files=("r1.dump",), **over):
    run = {
        "name": name,
        "files": list(files),
        "format": "lammps-dump-text",
        "n_atoms": 4,
        "type_map": {1: "Ag", 2: "I"},
        "timestep_fs": 10,
        "integration_timestep_fs": 1,
        "temperature_K": 400,
        "ensemble": "NVT",
        "n_frames": None,
        "has_velocities": True,
        "potential": {"name": "toy", "hash": None},
        "produced_by": "the test suite",
    }
    run.update(over)
    return run


def _manifest(system="toy", runs=None):
    return {"contract": 1, "system": system, "runs": runs if runs is not None else [_run()]}


def _dump_text(steps=(0, 10), n_atoms=4, types=(1, 1, 2, 2), vel=True,
               triclinic=False):
    cols = "id type xu yu zu" + (" vx vy vz" if vel else "")
    out = []
    for s in steps:
        out += ["ITEM: TIMESTEP", str(s), "ITEM: NUMBER OF ATOMS", str(n_atoms)]
        if triclinic:
            out += ["ITEM: BOX BOUNDS xy xz yz pp pp pp"] + ["0.0 10.0 0.0"] * 3
        else:
            out += ["ITEM: BOX BOUNDS pp pp pp"] + ["0.0 10.0"] * 3
        out.append("ITEM: ATOMS " + cols)
        for i in range(n_atoms):
            row = [str(i + 1), str(types[i % len(types)]), "1.0", "2.0", "3.0"]
            if vel:
                row += ["0.1", "0.2", "0.3"]
            out.append(" ".join(row))
    return "\n".join(out) + "\n"


def _tree(tmp_path, doc, system="toy"):
    """A minimal md/ root with one system holding `doc` as its manifest."""
    md_root = tmp_path / "md"
    res = md_root / system / "results"
    res.mkdir(parents=True)
    (res / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return md_root


def _sources(tmp_path, files, **dump_kw):
    """One synthetic dump per file; file i starts at step 20*i, so consecutive files
    meet at a clean seam (last step of one + 10 = first step of the next)."""
    src = tmp_path / "src"
    for i, rel in enumerate(files):
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        kw = dict(dump_kw)
        kw["steps"] = tuple(20 * i + s for s in kw.get("steps", (0, 10)))
        p.write_text(_dump_text(**kw))
    return src


# ---------------------------------------------------------------- layout

@pytest.mark.parametrize("system", SYSTEMS)
def test_each_system_folder_has_its_readme_manifest_and_inputs(system):
    for rel in ("README.md", "results/manifest.yaml", "results/.gitkeep"):
        assert (MD / system / rel).is_file(), f"md/{system}/{rel} is missing"
    # code/ holds the inputs that generated the MD; size and symlink rules are enforced
    # for every file under md/ by the git tests below.
    assert any(p.is_file() for p in (MD / system / "code").rglob("*")), \
        f"md/{system}/code/ is empty"


#: The headings every system README has, in this order (.github/CONTRIBUTING.md).
SYSTEM_README_HEADINGS = ["## Runs", "## Files", "## Usage", "## Protocol"]


@pytest.mark.parametrize("system", SYSTEMS)
def test_each_system_has_one_readme_of_the_common_shape(system):
    """One README per system, at most 60 lines, titled by the system and with the same
    headings in the same order; no other document beside it and no README under code/
    (what they held is in the README or in docs/md.md)."""
    lines = (MD / system / "README.md").read_text().splitlines()
    assert len(lines) <= 60, f"md/{system}/README.md has {len(lines)} lines"
    assert lines[0].startswith(f"# {system}: "), lines[0]
    assert [l for l in lines if l.startswith("## ")] == SYSTEM_README_HEADINGS
    # the Protocol ends with what is not recorded
    protocol = lines[lines.index("## Protocol") + 1:]
    assert [l for l in protocol if l.startswith("- ")][-1].startswith("- Not recorded:")
    assert sorted(p.name for p in (MD / system).glob("*.md")) == ["README.md"]
    assert [p for p in (MD / system / "code").rglob("README.md")] == []


#: Headings ruled out (plain headings only), matched without case and as
#: whole words (``is_forbidden``): invented, narrative or teasing titles. The second group
#: are the ones docs/ held until they were renamed to plain titles; listed so that they
#: cannot come back.
FORBIDDEN_HEADINGS = ("not here yet", "results contract", "NOT recorded", "known oddities",
                      "records that disagree", "what the copies changed",
                      "two things to know", "known inconsistencies", "what you get",
                      "what is not", "how to run it",
                      "two traps", "not exercised", "what it did not", "sentence is wrong",
                      "actually bit",
                      "had to be found", "rare, real", "not here", "version question",
                      "cheap to rebuild", "local convenience", "a second 1-ulp effect, this")

_FORBIDDEN = re.compile("|".join(r"(?<!\w)" + re.escape(f) + r"(?!\w)"
                                 for f in FORBIDDEN_HEADINGS), re.I)


def heading_lines(text: str) -> list[str]:
    """The heading lines of a Markdown text, outside fenced code (``` or ~~~), where a
    ``#`` line is a comment."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced and re.match(r"^#{1,6} ", line):
            out.append(line)
    return out


#: a heading is a short noun phrase: it does not start with a question word, nor end as a
#: question
_QUESTION_WORD = re.compile(r"^(what|how|why|which|where|when)\b", re.I)


def is_forbidden(heading: str) -> bool:
    """Whether a heading (with or without its ``#`` marks) holds a phrase of
    FORBIDDEN_HEADINGS as whole words, without case ("two traps" is caught, "Vacancy
    traps" is not), starts with What, How, Why, Which, Where or When, or ends with "?"."""
    title = heading.lstrip("#").strip()
    return bool(_FORBIDDEN.search(title) or _QUESTION_WORD.match(title)
                or title.endswith("?"))


def test_the_forbidden_list_matches_whole_words_only():
    """MUTATION: every phrase of the list, as a heading, fails; plain headings that hold
    one of its words inside a longer word or phrase pass."""
    for f in FORBIDDEN_HEADINGS:
        assert is_forbidden(f"## {f.upper()}"), f
    for honest in ("## Bootstraps and error bars", "## Wrong numbers",
                   "## Noted values", "## Vacancy traps in alpha-AgI",
                   "## Somewhat noisy runs", "## Showcase"):
        assert not is_forbidden(honest), honest
    for question in ("## What each figdata holds", "## How it works", "### Why pinned",
                     "## Which K is drawn", "## where the package looks", "## When to rerun",
                     "## `diagnose`: are the states usable?", "## Converged?"):
        assert is_forbidden(question), question
    for fence in ("```", "~~~"):                # a comment in a code block is no heading
        assert heading_lines(f"# T\n{fence}bash\n# what you get\n{fence}\n") == ["# T"]


def test_no_md_document_has_a_forbidden_heading():
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "md", "docs/md.md"],
                             capture_output=True, text=True, check=True).stdout.split()
    docs = [REPO / f for f in tracked if f.endswith(".md")]
    assert REPO / "docs" / "md.md" in docs and REPO / "md" / "README.md" in docs
    bad = [f"{p.relative_to(REPO)}: {l}" for p in docs
           for l in heading_lines(p.read_text()) if is_forbidden(l)]
    assert bad == []


def test_the_top_level_files_exist_and_only_the_three_systems_are_kept():
    """md/agi and md/li3ps4 (the entropy table), and md/es/agi (the enhanced
    sampling): a system is the folder's path under md/, one or two deep. The rules for
    adding MD inputs are .github/CONTRIBUTING.md's."""
    for rel in ("README.md", "manifest.py", "link_results.py",
                "results_map.example.yaml"):
        assert (MD / rel).is_file(), f"md/{rel} is missing"
    rules = " ".join((REPO / ".github" / "CONTRIBUTING.md").read_text().split())
    for rule in ("No file over 1 MB under `md/`.", "`md/<system>/code/`",
                 "Runs, Files, Usage, Protocol, in at most 60 lines",
                 "never a person", "python md/manifest.py --check <system>",
                 "pytest tests/md tests/test_package_invariants.py"):
        assert rule in rules, rule
    dirs = lambda d: sorted(p.name for p in d.iterdir()
                            if p.is_dir() and p.name != "__pycache__")
    assert dirs(MD) == ["agi", "es", "li3ps4"]
    assert dirs(MD / "es") == ["agi"]
    assert not (MD / "es" / "results").exists()
    assert manifest.systems(MD) == sorted(SYSTEMS)


def test_the_example_map_names_every_system_and_parses():
    entries = link_results.load_map(MD / "results_map.example.yaml", MD)
    assert sorted(entries) == sorted(SYSTEMS)


# ---------------------------------------------------------------- the committed manifests

@pytest.mark.parametrize("system", SYSTEMS)
def test_every_committed_manifest_satisfies_the_contract(system):
    doc = manifest.load(MD / system / "results" / "manifest.yaml")
    assert doc["system"] == system
    for run in doc["runs"]:
        assert run["timestep_fs"] > 0 and run["temperature_K"] > 0 and run["n_atoms"] > 0
        for rel in run["files"]:
            assert not os.path.isabs(rel) and ".." not in Path(rel).parts


def test_the_agi_manifest_is_the_three_400K_nvt_runs():
    # the 380 K and enhanced-sampling runs are md/es/agi's: tests/md/test_md_agi_es.py
    doc = manifest.load(MD / "agi" / "results" / "manifest.yaml")
    assert len(doc["runs"]) == 3
    runs = {r["name"]: r for r in doc["runs"] if r["name"].endswith("_400K")}
    assert sorted(runs) == ["alpha_400K", "cubic_400K", "hcp_400K"]
    assert {r["n_atoms"] for r in runs.values()} == {512, 432}
    assert runs["hcp_400K"]["n_atoms"] == 432
    for r in runs.values():
        assert r["type_map"] == {1: "Ag", 2: "I"}
        assert r["timestep_fs"] == 10 and r["temperature_K"] == 400
        assert r["ensemble"].split()[0].rstrip(",") == "NVT" and r["has_velocities"] is True


def test_the_li3ps4_manifest_is_75_chains_of_four_ordered_chunks():
    doc = manifest.load(MD / "li3ps4" / "results" / "manifest.yaml")
    runs = {r["name"]: r for r in doc["runs"]}
    temps = list(range(300, 801, 25)) + [850, 900, 950, 1000]
    assert sorted(runs) == sorted(f"{p}_{t}K" for p in ("alpha", "beta", "gamma")
                                  for t in temps)
    for name, r in runs.items():
        assert r["files"] == [f"{name}/{name}_c{i}_traj.dump" for i in (1, 2, 3, 4)]
        assert r["type_map"] == {1: "Li", 2: "P", 3: "S"}
        assert r["timestep_fs"] == 6 and r["n_atoms"] == 512
        assert r["ensemble"].split()[0].rstrip(",") == "NPT"
        assert r["n_frames"] == 833334
        assert manifest.frames_after_cut(r) == r["n_frames_used"]
    by_teq = {}
    for name, r in runs.items():
        by_teq.setdefault(r["t_eq_ps"], set()).add(name)
    assert {t: len(v) for t, v in by_teq.items()} == {0.0: 62, 100.0: 1, 350.0: 1,
                                                       500.0: 10, 1500.0: 1}
    assert by_teq[500.0] == {"alpha_350K", "alpha_375K", "alpha_400K", "alpha_475K",
                             "beta_400K", "beta_500K", "beta_950K", "beta_1000K",
                             "gamma_850K", "gamma_900K"}
    # The one chain whose cut lies past the first chunk (c1 is 0-1000 ps): the S_vib
    # used the frames with t > 1500 ps, 583333 of them.
    assert (runs["alpha_300K"]["t_eq_ps"], runs["alpha_300K"]["n_frames_used"]) == \
        (1500.0, 583333)


# ---------------------------------------------------------------- the validator

def test_a_valid_synthetic_manifest_has_no_problems():
    assert manifest.validate(_manifest()) == []


@pytest.mark.parametrize("mutate, needle", [
    (lambda r: r.pop("type_map"), "type_map"),
    (lambda r: r.update(n_atoms=0), "n_atoms"),
    (lambda r: r.update(n_atoms=True), "n_atoms"),
    (lambda r: r.update(timestep_fs=-6), "timestep_fs"),
    (lambda r: r.update(temperature_K="300"), "temperature_K"),
    (lambda r: r.update(format="xyz"), "format"),
    (lambda r: r.update(ensemble="Langevin"), "ensemble"),
    (lambda r: r.update(has_velocities="yes"), "has_velocities"),
    (lambda r: r.update(type_map={0: "Ag"}), "type_map"),
    (lambda r: r.update(type_map={1: "silver"}), "type_map"),
    (lambda r: r.update(potential={"hash": None}), "potential"),
    (lambda r: r.update(produced_by=""), "produced_by"),
    (lambda r: r.update(files=[]), "files"),
    (lambda r: r.update(files=["/abs/path.dump"]), "files"),
    (lambda r: r.update(files=["../escape.dump"]), "files"),
    (lambda r: r.update(files=["manifest.yaml"]), "files"),
    (lambda r: r.update(n_frames=[10, 20]), "n_frames"),
    (lambda r: r.update(n_frames=-1), "n_frames"),
    (lambda r: r.update(t_eq_ps=-1), "t_eq_ps"),
    (lambda r: r.update(n_frames_used=0), "n_frames_used"),
    (lambda r: r.update(n_frames=101, t_eq_ps=0.5, n_frames_used=100), "n_frames_used"),
    (lambda r: r.update(analysis_start_ps=0.2), "analysis_start_ps"),
    (lambda r: r.update(colour="blue"), "colour"),
])
def test_the_validator_names_the_broken_field(mutate, needle):
    run = _run()
    mutate(run)
    problems = manifest.validate(_manifest(runs=[run]))
    assert problems and any(needle in p for p in problems), problems


def test_files_must_be_unique_across_the_whole_manifest():
    doc = _manifest(runs=[_run("a", ["x.dump"]), _run("b", ["x.dump"])])
    assert any("x.dump" in p for p in manifest.validate(doc))


def test_run_names_must_be_unique():
    doc = _manifest(runs=[_run("a", ["x.dump"]), _run("a", ["y.dump"])])
    assert any("'a'" in p for p in manifest.validate(doc))


def test_n_frames_used_counts_frames_strictly_after_t_eq():
    # 101 frames every 10 fs; t_eq 0.5 ps = frame 50: frames 51..100 are used.
    assert manifest.validate(_manifest(runs=[_run(n_frames=101, t_eq_ps=0.5,
                                                   n_frames_used=50)])) == []
    # The real case: 833334 frames every 6 fs, t_eq 1500 ps -> 583333 used.
    r = _run(n_frames=833334, timestep_fs=6, t_eq_ps=1500.0, n_frames_used=583333)
    assert manifest.frames_after_cut(r) == 583333
    r.update(t_eq_ps=0.0, n_frames_used=833333)
    assert manifest.frames_after_cut(r) == 833333


def test_load_raises_with_every_problem(tmp_path):
    p = tmp_path / "manifest.yaml"
    p.write_text(yaml.safe_dump(_manifest(runs=[_run(n_atoms=0, timestep_fs=0)])))
    with pytest.raises(manifest.ManifestError) as e:
        manifest.load(p)
    assert "n_atoms" in str(e.value) and "timestep_fs" in str(e.value)


# ---------------------------------------------------------------- the loader

def test_run_files_returns_absolute_paths_in_manifest_order(tmp_path):
    files = ["r/c2.dump", "r/c1.dump", "r/c10.dump"]   # deliberately not sorted
    md_root = _tree(tmp_path, _manifest(runs=[_run("r", files)]))
    res = md_root / "toy" / "results"
    for rel in files:
        (res / rel).parent.mkdir(parents=True, exist_ok=True)
        (res / rel).write_text("x")
    got = manifest.run_files("toy", "r", md_root=md_root)
    assert got == [res / rel for rel in files]
    assert all(p.is_absolute() for p in got)


def test_run_files_on_a_missing_link_says_to_run_link_results(tmp_path):
    md_root = _tree(tmp_path, _manifest(runs=[_run("r", ["r.dump"])]))
    with pytest.raises(manifest.MissingLinkError) as e:
        manifest.run_files("toy", "r", md_root=md_root)
    assert "python md/link_results.py" in str(e.value)
    assert "r.dump" in str(e.value)


def test_run_files_on_a_copy_of_a_real_manifest_without_links(tmp_path):
    """The committed manifest itself, in a tree where nothing is linked."""
    md_root = tmp_path / "md"
    (md_root / "agi" / "results").mkdir(parents=True)
    shutil.copy(MD / "agi" / "results" / "manifest.yaml",
                md_root / "agi" / "results" / "manifest.yaml")
    with pytest.raises(manifest.MissingLinkError, match="link_results.py"):
        manifest.run_files("agi", "alpha_400K", md_root=md_root)


def test_run_files_on_a_dangling_link_names_the_target(tmp_path):
    md_root = _tree(tmp_path, _manifest(runs=[_run("r", ["r.dump"])]))
    (md_root / "toy" / "results" / "r.dump").symlink_to(tmp_path / "gone.dump")
    with pytest.raises(manifest.MissingLinkError, match="gone.dump"):
        manifest.run_files("toy", "r", md_root=md_root)


def test_run_files_on_an_unknown_run_lists_the_known_ones(tmp_path):
    md_root = _tree(tmp_path, _manifest(runs=[_run("r", ["r.dump"])]))
    with pytest.raises(KeyError, match="'r'"):
        manifest.run_files("toy", "nope", md_root=md_root)


# ---------------------------------------------------------------- --check on synthetic dumps

def _checked(tmp_path, run, **dump_kw):
    md_root = _tree(tmp_path, _manifest(runs=[run]))
    src = _sources(tmp_path, run["files"], **dump_kw)
    for rel in run["files"]:
        dest = md_root / "toy" / "results" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(src / rel)
    return manifest.check_system("toy", md_root=md_root)


def test_check_passes_on_a_dump_that_matches(tmp_path):
    assert _checked(tmp_path, _run()) == []


def test_check_reads_a_triclinic_header(tmp_path):
    assert _checked(tmp_path, _run(), triclinic=True) == []


@pytest.mark.parametrize("run_over, dump_kw, needle", [
    ({"n_atoms": 5}, {}, "atoms"),
    ({}, {"vel": False}, "velocit"),
    ({"has_velocities": False}, {}, "velocit"),
    ({}, {"types": (1, 3)}, "type"),
    ({}, {"steps": (0, 6)}, "spacing"),
])
def test_check_catches_a_mismatch(tmp_path, run_over, dump_kw, needle):
    problems = _checked(tmp_path, _run(**run_over), **dump_kw)
    assert any(needle in p for p in problems), problems


def test_check_catches_chunks_listed_out_of_order(tmp_path):
    run = _run("r", ["c1.dump", "c2.dump"])
    md_root = _tree(tmp_path, _manifest(runs=[run]))
    res = md_root / "toy" / "results"
    (res / "c1.dump").write_text(_dump_text(steps=(100, 110)))
    (res / "c2.dump").write_text(_dump_text(steps=(0, 10)))
    problems = manifest.check_system("toy", md_root=md_root)
    assert any("order" in p for p in problems), problems


def _chunks(tmp_path, step_lists, **run_over):
    files = [f"c{i + 1}.dump" for i in range(len(step_lists))]
    md_root = _tree(tmp_path, _manifest(runs=[_run("r", files, **run_over)]))
    res = md_root / "toy" / "results"
    for f, steps in zip(files, step_lists):
        (res / f).write_text(_dump_text(steps=steps))
    return manifest.check_report("toy", md_root=md_root)


def test_check_reads_the_last_timestep_from_the_tail(tmp_path):
    p = tmp_path / "t.dump"
    p.write_text(_dump_text(steps=(0, 10, 20, 30)))
    assert manifest.last_timestep(p) == 30
    assert manifest.last_timestep(p, first_read=64) == 30   # grows the tail read


def test_check_reports_clean_seams_and_counts_frames(tmp_path):
    rep = _chunks(tmp_path, [(0, 10, 20), (30, 40)], n_frames=5)
    assert rep.problems == [] and rep.warnings == []
    assert [s[2:] for s in rep.seams] == [(20, "c2.dump", 30, "consecutive")]


def test_check_fails_on_a_gap_or_an_overlap_at_a_seam(tmp_path):
    rep = _chunks(tmp_path / "gap", [(0, 10, 20), (40, 50)])
    assert any("gap at the seam" in p for p in rep.problems), rep.problems
    rep = _chunks(tmp_path / "overlap", [(0, 10, 20), (10, 30)])
    assert any("overlap at the seam" in p for p in rep.problems), rep.problems


def test_check_warns_on_a_repeated_seam_frame(tmp_path):
    rep = _chunks(tmp_path, [(0, 10, 20), (20, 30)], n_frames=4)
    assert rep.problems == []
    assert any("drop one" in w for w in rep.warnings)


def test_check_warns_that_a_one_frame_file_is_not_spacing_checked(tmp_path):
    rep = _chunks(tmp_path, [(0,)])
    assert rep.problems == []
    assert any("only one frame" in w for w in rep.warnings)


def test_check_catches_n_frames_that_the_timesteps_contradict(tmp_path):
    rep = _chunks(tmp_path, [(0, 10, 20), (30, 40)], n_frames=6)
    assert any("give 5 frames" in p for p in rep.problems), rep.problems


def test_check_reports_a_missing_file(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    problems = manifest.check_system("toy", md_root=md_root)
    assert any("link_results.py" in p for p in problems), problems


def test_the_cli_check_exits_nonzero_on_a_problem(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    assert manifest.main(["--check", "--md-root", str(md_root)]) == 1
    _sources(tmp_path, ["r1.dump"])
    (md_root / "toy" / "results" / "r1.dump").symlink_to(tmp_path / "src" / "r1.dump")
    assert manifest.main(["--check", "--md-root", str(md_root)]) == 0


# ---------------------------------------------------------------- link_results.py

def _map(tmp_path, md_root, root, system="toy", extra=None):
    doc = {system: {"root": str(root), **(extra or {})}}
    p = md_root / "results_map.yaml"
    p.write_text(yaml.safe_dump(doc))
    return p


def _snapshot(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_link_results_links_every_manifest_file_to_its_source(tmp_path):
    files = ["a/a_c1.dump", "a/a_c2.dump"]
    md_root = _tree(tmp_path, _manifest(runs=[_run("a", files)]))
    src = _sources(tmp_path, files)
    m = _map(tmp_path, md_root, src)
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 0
    for rel in files:
        dest = md_root / "toy" / "results" / rel
        assert dest.is_symlink() and Path(os.readlink(dest)) == (src / rel).resolve()
    assert manifest.check_system("toy", md_root=md_root) == []


def test_a_system_two_folders_deep_is_found_linked_and_checked(tmp_path):
    """md/es/<name>/ is the system es/<name> (the enhanced-sampling layout): the
    manifest says so, systems() lists it, the map keys it, the CLI links and checks it
    by that name, and nothing is written outside its results/. md/es/ itself, which
    holds no results/, is not a system."""
    files = ["a/a_c1.dump", "a/a_c2.dump"]
    md_root = _tree(tmp_path, _manifest(system="es/toy", runs=[_run("a", files)]),
                    system="es/toy")
    src = _sources(tmp_path, files)
    assert manifest.systems(md_root) == ["es/toy"]
    m = _map(tmp_path, md_root, src, system="es/toy")
    assert sorted(link_results.load_map(m, md_root)) == ["es/toy"]
    assert link_results.main(["es/toy", "--map", str(m), "--md-root", str(md_root)]) == 0
    for rel in files:
        dest = md_root / "es" / "toy" / "results" / rel
        assert dest.is_symlink() and Path(os.readlink(dest)) == (src / rel).resolve()
    assert manifest.check_system("es/toy", md_root=md_root) == []
    assert manifest.run_files("es/toy", "a", md_root=md_root)[0] == \
        (md_root / "es" / "toy" / "results" / files[0]).absolute()
    assert manifest.main(["--check", "es/toy", "--md-root", str(md_root)]) == 0
    # a manifest that names another system, or a path three deep, is refused
    bad = _manifest(system="es/toy/x")
    assert any("system" in p for p in manifest.validate(bad))
    doc = yaml.safe_load((md_root / "es" / "toy" / "results" / "manifest.yaml").read_text())
    doc["system"] = "toy"
    (md_root / "es" / "toy" / "results" / "manifest.yaml").write_text(yaml.safe_dump(doc))
    assert any("manifest says system 'toy'" in p
               for p in manifest.check_system("es/toy", md_root=md_root))


def test_link_results_is_idempotent(tmp_path):
    files = ["a/a_c1.dump"]
    md_root = _tree(tmp_path, _manifest(runs=[_run("a", files)]))
    src = _sources(tmp_path, files)
    m = _map(tmp_path, md_root, src)
    entries = link_results.load_map(m, md_root)
    first = link_results.link_system("toy", entries["toy"], md_root)
    before = _snapshot(tmp_path)
    second = link_results.link_system("toy", entries["toy"], md_root)
    assert len(first.created) == 1
    assert second.created == [] and second.relinked == [] and len(second.unchanged) == 1
    assert _snapshot(tmp_path) == before


def test_link_results_refuses_to_overwrite_a_regular_file(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    src = _sources(tmp_path, ["r1.dump"])
    real = md_root / "toy" / "results" / "r1.dump"
    real.write_text("a real file, not a link")
    m = _map(tmp_path, md_root, src)
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 1
    assert not real.is_symlink() and real.read_text() == "a real file, not a link"


def test_link_results_repoints_a_stale_link(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    src = _sources(tmp_path, ["r1.dump"])
    dest = md_root / "toy" / "results" / "r1.dump"
    dest.symlink_to(tmp_path / "old_place.dump")
    entries = link_results.load_map(_map(tmp_path, md_root, src), md_root)
    rep = link_results.link_system("toy", entries["toy"], md_root)
    assert rep.relinked == [dest] and Path(os.readlink(dest)) == (src / "r1.dump").resolve()


def test_link_results_creates_no_dangling_link_for_a_missing_source(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    (tmp_path / "src").mkdir()
    m = _map(tmp_path, md_root, tmp_path / "src")
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 1
    assert not os.path.lexists(md_root / "toy" / "results" / "r1.dump")


def test_link_results_writes_nothing_outside_results(tmp_path):
    files = ["deep/er/a.dump", "b.dump"]
    md_root = _tree(tmp_path, _manifest(runs=[_run("a", files)]))
    src = _sources(tmp_path, files)
    m = _map(tmp_path, md_root, src)
    outside_before = [p for p in _snapshot(tmp_path) if not p.startswith("md/toy/results/")]
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 0
    outside_after = [p for p in _snapshot(tmp_path) if not p.startswith("md/toy/results/")]
    assert outside_after == outside_before


def test_link_results_refuses_a_manifest_path_that_escapes(tmp_path):
    doc = _manifest(runs=[_run("a", ["../../evil.dump"])])
    md_root = _tree(tmp_path, doc)
    src = tmp_path / "src"
    src.mkdir()
    (tmp_path / "evil.dump").write_text("x")
    m = _map(tmp_path, md_root, src)
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 1
    assert not os.path.lexists(md_root / "evil.dump")
    assert not os.path.lexists(tmp_path / "md" / "toy" / "evil.dump")


def test_link_results_refuses_a_results_dir_that_is_itself_a_link(tmp_path):
    md_root = tmp_path / "md"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "manifest.yaml").write_text(yaml.safe_dump(_manifest()))
    (md_root / "toy").mkdir(parents=True)
    (md_root / "toy" / "results").symlink_to(elsewhere)
    src = _sources(tmp_path, ["r1.dump"])
    m = _map(tmp_path, md_root, src)
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 1
    assert sorted(p.name for p in elsewhere.iterdir()) == ["manifest.yaml"]


def test_the_map_overrides_one_file_and_rejects_a_relative_root(tmp_path):
    md_root = _tree(tmp_path, _manifest(runs=[_run("a", ["a.dump", "b.dump"])]))
    src = _sources(tmp_path, ["a.dump"])
    other = _sources(tmp_path / "o", ["moved.dump"])
    m = _map(tmp_path, md_root, src, extra={"files": {"b.dump": str(other / "moved.dump")}})
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 0
    assert Path(os.readlink(md_root / "toy" / "results" / "b.dump")) == (other / "moved.dump").resolve()
    bad = md_root / "bad_map.yaml"
    bad.write_text(yaml.safe_dump({"toy": {"root": "relative/dir"}}))
    with pytest.raises(link_results.MapError, match="absolute"):
        link_results.load_map(bad, md_root)


def test_the_map_rejects_a_system_without_a_manifest(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    m = md_root / "results_map.yaml"
    m.write_text(yaml.safe_dump({"nosuch": {"root": str(tmp_path)}}))
    with pytest.raises(link_results.MapError, match="nosuch"):
        link_results.load_map(m, md_root)


# ---------------------------------------------------------------- what git sees

def _git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                          text=True, check=True).stdout


def test_no_committed_symlink_under_md():
    # md/ alone; tests/test_package_invariants.py::test_no_tracked_symlink covers the tree
    staged = [ln for ln in _git("ls-files", "-s", "md").splitlines()
              if ln.split()[0] == "120000"]
    assert staged == []


def test_no_file_under_md_is_over_one_megabyte():
    # On disk outside md/<system>/cache/ (git-ignored: a parsed trajectory cache is a
    # real multi-GB file); in git, everywhere.
    big = []
    for dirpath, dirnames, filenames in os.walk(MD):    # os.walk does not follow links
        if Path(dirpath).parent == MD:
            dirnames[:] = [d for d in dirnames if d != "cache"]
        for f in filenames:
            p = Path(dirpath) / f
            if not p.is_symlink() and p.stat().st_size > ONE_MB:
                big.append(p)
    assert big == []
    for rel in _git("ls-files", "md").splitlines():
        p = REPO / rel
        assert not p.is_symlink() and p.stat().st_size <= ONE_MB, rel


@pytest.mark.parametrize("rel, ignored", [
    ("md/results_map.yaml", True),
    ("md/agi/results/alpha-AgI-NVT-400K.dump", True),
    ("md/li3ps4/results/alpha_300K/alpha_300K_c1_traj.dump", True),
    ("md/es/agi/results/es/gnn/es380_agi_halpha_s1/cv_agi_mh1_alpha.pt", True),
    ("md/agi/results/manifest.yaml", False),
    ("md/li3ps4/results/manifest.yaml", False),
    ("md/agi/results/.gitkeep", False),
    ("md/li3ps4/code/in.iso_exp", False),
    ("md/agi/code/alpha/NPT/SUPERCELL.lmp", False),
    ("md/agi/code/alpha/NVT/AgI-alpha.data", False),
    ("md/agi/code/.gitattributes", False),
    ("md/li3ps4/cache/alpha_300K/alpha_300K_c1_traj.npz", True),
    ("md/agi/cache", True),                   # a cache folder that is itself a symlink
    ("md/es/agi/results/es/gnn/es380_agi_halpha_s1/COLVAR", True),
    ("md/es/agi/results/manifest.yaml", False),
    ("md/es/agi/results/.gitkeep", False),
    ("md/es/agi/code/unbiased/cells/agi_st2_hcp432_built.data", False),
    ("md/es/agi/cache", True),
])
def test_gitignore_keeps_links_and_the_map_out_and_manifests_in(rel, ignored):
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "--no-index", rel])
    assert (r.returncode == 0) is ignored, rel


def test_no_cache_file_is_committed():
    assert [f for f in _git("ls-files", "md").splitlines()
            if "cache" in f.split("/")[2:4]] == []


def _cache_strays(cache: Path, doc: dict) -> list[str]:
    """What in a ``md/<system>/cache/`` folder is not ``<run>/<chunk stem>.npz`` of a
    run of the manifest ``doc``: a flat file, a folder no run is named after, or a file
    in a run's folder that is not one of its chunks' npz."""
    stems = {r["name"]: {Path(f).stem for f in r["files"]} for r in doc["runs"]}
    stray = []
    for run in sorted(cache.iterdir()):
        if run.name not in stems or not run.is_dir():
            stray.append(run.name)
            continue
        stray += [f"{run.name}/{f.name}" for f in sorted(run.iterdir())
                  if f.suffix != ".npz" or f.stem not in stems[run.name]]
    return stray


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_cache_checker_accepts_the_layout_and_names_every_stray(system, tmp_path):
    """On a synthetic cache folder for each manifest, so it checks something on every
    clone: one npz per chunk of a run passes; a flat per-phase file beside the run
    folders (what an analysis once wrote into md/agi/cache/), a folder no run is named
    after, and a file in a run's folder that is not one of its chunks are each named."""
    doc = manifest.load(MD / system / "results" / "manifest.yaml")
    run = doc["runs"][0]
    good = tmp_path / "good"
    (good / run["name"]).mkdir(parents=True)
    for f in run["files"]:
        (good / run["name"] / (Path(f).stem + ".npz")).write_bytes(b"")
    assert _cache_strays(good, doc) == []

    bad = tmp_path / "bad"
    shutil.copytree(good, bad)
    (bad / "hcp.npz").write_bytes(b"")
    (bad / "not_a_run").mkdir()
    (bad / run["name"] / "notes.txt").write_bytes(b"")
    assert sorted(_cache_strays(bad, doc)) == sorted(
        ["hcp.npz", "not_a_run", f"{run['name']}/notes.txt"])


@pytest.mark.parametrize("system", SYSTEMS)
def test_a_cache_folder_holds_one_npz_per_chunk_of_a_manifest_run(system):
    """This machine's optional md/<system>/cache/, by the checker above. Absent on a
    bare clone, where it is a registered skip (tests/conftest.py), not a silent pass;
    the checker itself is tested on every clone by the synthetic test above."""
    cache = MD / system / "cache"
    if not cache.exists():
        pytest.skip(f"no md/{system}/cache/ on this machine")
    doc = manifest.load(MD / system / "results" / "manifest.yaml")
    assert _cache_strays(cache, doc) == []


# ---------------------------------------------------------------- the real links

def _any_linked(system):
    doc = manifest.load(MD / system / "results" / "manifest.yaml")
    res = MD / system / "results"
    return any(os.path.lexists(res / f) for r in doc["runs"] for f in r["files"])


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_linked_results_pass_check(system):
    # Skip only when NOTHING is linked (a bare clone); a partly linked folder runs
    # and fails on the missing files.
    if not _any_linked(system):
        pytest.skip(f"md/{system}/results/ is not linked on this machine "
                    "(python md/link_results.py)")
    assert manifest.check_system(system, md_root=MD) == []


def test_the_modules_load_by_path_as_the_readme_shows():
    """docs/md.md loads manifest.py with spec_from_file_location and no
    sys.modules entry; a dataclass with string annotations breaks exactly that."""
    for name in ("manifest", "link_results"):
        spec = importlib.util.spec_from_file_location(f"unregistered_{name}",
                                                      MD / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert f"unregistered_{name}" not in sys.modules


# ---------------------------------------------------------------- contract 2: companion files
#
# A biased run carries companion files beside its trajectory: the CV series (colvar),
# the hills, the PLUMED deck, the CV model files, the engine log, and the start
# configuration (start_data). They are listed per run under `companions:` (contract 2
# only), linked like the files, and read by --check. The results map may root a
# manifest path prefix elsewhere (`prefixes:`).

COMPANIONS = {
    "colvar": "r1/COLVAR",
    "hills": "r1/HILLS",
    "deck": "r1/plumed.dat",
    "cv_models": ["r1/cv_a.pt", "r1/cv_b.pt"],
    "log": "r1/lmp.log",
    "start_data": "r1/start.data",
}
COLVAR_OK = ("#! FIELDS time s_alpha metad.bias\n"
             " 0.000000     0.1318478756506316     0.0000000000000000\n"
             " 0.100000     0.1335412273315826     0.0959201007857644\n"
             " 0.200000     0.1342427987022324     0.2194825314991682\n")
HILLS_OK = ("#! FIELDS time s_alpha sigma_s_alpha height biasf\n"
            "#! SET multivariate false\n"
            "   0.025     0.1320482756356836     0.0079591    0.0330303030303030    100\n")
START_DATA_OK = ("LAMMPS data file via write_data, units = metal\n\n4 atoms\n2 atom types\n\n"
                 "0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\nMasses\n\n"
                 "1 107.8682\n2 126.90447\n\nAtoms # atomic\n\n1 1 1.0 2.0 3.0\n"
                 "2 1 1.5 2.0 3.0\n3 2 2.0 2.0 3.0\n4 2 2.5 2.0 3.0\n")


def _companion_run(name="r1", files=("r1.dump",), companions=None, **over):
    return _run(name, files, companions=dict(COMPANIONS if companions is None
                                             else companions), **over)


def _manifest2(runs):
    return {"contract": 2, "system": "toy", "runs": runs}


def _companion_tree(tmp_path, run=None, texts=None):
    """A contract-2 md/ root whose one run has its dump and every companion as real
    files in results/; `texts` replaces the content of a companion by key."""
    run = run if run is not None else _companion_run()
    md_root = _tree(tmp_path, _manifest2([run]))
    res = md_root / "toy" / "results"
    for rel in run["files"]:
        (res / rel).write_text(_dump_text())
    content = {"colvar": COLVAR_OK, "hills": HILLS_OK, "deck": "METAD ARG=s_alpha\n",
               "cv_models": "model bytes", "log": "LAMMPS (10 Dec 2025)\n",
               "start_data": START_DATA_OK}
    content.update(texts or {})
    for key, rels in run["companions"].items():
        for rel in (rels if isinstance(rels, list) else [rels]):
            (res / rel).parent.mkdir(parents=True, exist_ok=True)
            (res / rel).write_text(content[key])
    return md_root


def test_a_contract_2_manifest_with_companions_is_valid(tmp_path):
    assert manifest.CONTRACTS == (1, 2)
    assert manifest.COMPANION_KEYS == ("colvar", "hills", "deck", "cv_models", "log",
                                       "start_data")
    doc = _manifest2([_companion_run(), _run("plain", ["plain.dump"])])
    assert manifest.validate(doc) == []
    # a run of a contract-2 manifest needs no companions; one with a subset is fine
    assert manifest.validate(_manifest2([_companion_run(
        companions={"start_data": "s.data"})])) == []
    # and the whole thing passes --check on files that match
    md_root = _companion_tree(tmp_path)
    rep = manifest.check_report("toy", md_root=md_root)
    assert rep.problems == [] and rep.warnings == []
    assert manifest.companions_of(doc["runs"][0]) == {
        k: tuple(v) if isinstance(v, list) else (v,) for k, v in COMPANIONS.items()}
    assert manifest.companions_of(doc["runs"][1]) == {}
    assert manifest.companion_files("toy", "r1", "cv_models", md_root=md_root) == [
        md_root / "toy" / "results" / "r1" / f for f in ("cv_a.pt", "cv_b.pt")]
    assert manifest.main(["--check", "--md-root", str(md_root)]) == 0


def test_companions_need_contract_2():
    doc = _manifest(runs=[_companion_run()])          # contract: 1
    assert any("companions" in p and "contract 2" in p for p in manifest.validate(doc))
    assert any("contract" in p for p in manifest.validate({**doc, "contract": 3}))


@pytest.mark.parametrize("companions, needle", [
    ({"colvars": "COLVAR"}, "colvars"),
    ({"traj": "x.dump"}, "traj"),
    ({}, "companions"),
    ({"cv_models": "cv.pt"}, "cv_models"),               # a list, even of one
    ({"cv_models": []}, "cv_models"),
    ({"colvar": ["a", "b"]}, "colvar"),
    ({"hills": "/abs/HILLS"}, "hills"),
    ({"deck": "../plumed.dat"}, "deck"),
    ({"log": "manifest.yaml"}, "log"),
    ({"start_data": ""}, "start_data"),
])
def test_an_unknown_companion_key_is_refused(companions, needle):
    problems = manifest.validate(_manifest2([_companion_run(companions=companions)]))
    assert problems and any(needle in p for p in problems), problems
    run = _companion_run()
    run["companions"] = ["COLVAR"]                       # not a mapping at all
    assert any("companions" in p for p in manifest.validate(_manifest2([run])))


def test_a_missing_companion_fails_check(tmp_path):
    md_root = _companion_tree(tmp_path / "missing")
    (md_root / "toy" / "results" / "r1" / "HILLS").unlink()
    problems = manifest.check_system("toy", md_root=md_root)
    assert any("r1/HILLS" in p and "hills" in p and "link_results.py" in p
               for p in problems), problems
    with pytest.raises(manifest.MissingLinkError, match="link_results.py"):
        manifest.companion_files("toy", "r1", "hills", md_root=md_root)
    # a dangling link names its target
    md_root = _companion_tree(tmp_path / "dangling")
    cv = md_root / "toy" / "results" / "r1" / "cv_b.pt"
    cv.unlink()
    cv.symlink_to(tmp_path / "gone.pt")
    problems = manifest.check_system("toy", md_root=md_root)
    assert any("cv_b.pt" in p and "gone.pt" in p for p in problems), problems
    assert manifest.main(["--check", "--md-root", str(md_root)]) == 1


def test_a_colvar_without_fields_header_fails_check(tmp_path):
    md_root = _companion_tree(tmp_path, texts={"colvar": COLVAR_OK.split("\n", 1)[1]})
    problems = manifest.check_system("toy", md_root=md_root)
    assert any("r1/COLVAR" in p and "#! FIELDS time" in p for p in problems), problems


@pytest.mark.parametrize("key, text, needle", [
    # 0.0005 ps is half a 1 fs integration step: not a whole number of steps
    ("colvar", "#! FIELDS time s\n 0.000000 1.0\n 0.000500 1.0\n", "multiple"),
    ("colvar", "#! FIELDS time s\n 0.100000 1.0\n 0.100000 1.0\n", "multiple"),
    ("colvar", "#! FIELDS time s\n 0.200000 1.0\n 0.100000 1.0\n", "multiple"),
    ("colvar", "#! FIELDS s time\n 0.0 1.0\n 0.1 1.0\n", "#! FIELDS time"),
    ("colvar", "#! FIELDS time s\n zero 1.0\n 0.1 1.0\n", "time"),
    ("hills", "#! SET multivariate false\n 0.025 0.1 0.01 0.03 100\n", "#! FIELDS time"),
    ("hills", "", "#! FIELDS time"),
    ("start_data", "LAMMPS data file\n\n2 atom types\n\nAtoms # atomic\n\n", "atoms"),
])
def test_check_reads_each_companion_kind(tmp_path, key, text, needle):
    md_root = _companion_tree(tmp_path, texts={key: text})
    problems = manifest.check_system("toy", md_root=md_root)
    assert any(COMPANIONS[key] in p and needle in p for p in problems), problems


def test_a_colvar_on_a_whole_number_of_steps_passes_and_one_row_is_a_warning(tmp_path):
    # 2 fs integration step, PRINT STRIDE 50: rows 0.1 ps apart = 50 steps
    run = _companion_run(integration_timestep_fs=2, timestep_fs=20)
    md_root = _companion_tree(tmp_path / "two_fs", run=run)
    assert manifest.check_system("toy", md_root=md_root) == []
    md_root = _companion_tree(tmp_path / "one_row",
                              texts={"colvar": "#! FIELDS time s\n 0.000000 1.0\n"})
    rep = manifest.check_report("toy", md_root=md_root)
    assert rep.problems == []
    assert any("r1/COLVAR" in w and "spacing" in w for w in rep.warnings), rep.warnings
    # without integration_timestep_fs the spacing cannot be checked: a warning
    run = _companion_run()
    del run["integration_timestep_fs"]
    md_root = _companion_tree(tmp_path / "no_dt", run=run)
    rep = manifest.check_report("toy", md_root=md_root)
    assert rep.problems == []
    assert any("r1/COLVAR" in w and "integration_timestep_fs" in w
               for w in rep.warnings), rep.warnings


def test_a_start_data_with_another_atom_count_is_a_warning(tmp_path):
    md_root = _companion_tree(tmp_path, texts={
        "start_data": START_DATA_OK.replace("4 atoms", "8 atoms")})
    rep = manifest.check_report("toy", md_root=md_root)
    assert rep.problems == []
    assert any("r1/start.data" in w and "8" in w for w in rep.warnings), rep.warnings


@pytest.mark.parametrize("runs, needle", [
    ([_companion_run(companions={"colvar": "r1.dump"})], "r1.dump"),        # its own file
    ([_companion_run(), _run("b", ["r1/COLVAR"])], "r1/COLVAR"),            # another run's
    ([_companion_run(), _companion_run("b", ["b.dump"], {"hills": "r1/HILLS"})],
     "r1/HILLS"),                                                           # another's companion
    ([_companion_run(companions={"colvar": "x", "hills": "x"})], "'x'"),    # two keys, one path
    ([_companion_run(companions={"cv_models": ["a.pt", "a.pt"]})], "a.pt"),
])
def test_a_companion_path_may_not_repeat_a_file(runs, needle):
    problems = manifest.validate(_manifest2(runs))
    assert problems and any(needle in p for p in problems), problems


@pytest.mark.parametrize("system", SYSTEMS)
def test_contract_1_manifests_stay_valid(system):
    """The committed manifests validate as they are, and each one read as contract 1
    (companions stripped) still validates: contract 2 only adds."""
    doc = manifest.load(MD / system / "results" / "manifest.yaml")
    assert doc["contract"] in manifest.CONTRACTS
    as_1 = {**doc, "contract": 1,
            "runs": [{k: v for k, v in r.items() if k != "companions"} for r in doc["runs"]]}
    assert manifest.validate(as_1) == []
    if system == "li3ps4":     # written in contract 1
        assert doc["contract"] == 1


def _prefix_case(tmp_path):
    """Source trees for root, two nested prefixes and a file override, and a map that
    uses all four; two companions of the run sit under a prefix too."""
    files = ["plain.dump", "es/gnn/run1/traj.dump", "es/other/run2/traj.dump",
             "es/gnn/run3/traj.dump"]
    run = _run("a", files, companions={"colvar": "es/gnn/run1/COLVAR",
                                       "cv_models": ["es/gnn/run1/cv.pt"]})
    md_root = _tree(tmp_path, _manifest2([run]))
    trees = {k: tmp_path / k for k in ("root", "es", "gnn", "override")}
    want = {
        "plain.dump": trees["root"] / "plain.dump",
        "es/gnn/run1/traj.dump": trees["gnn"] / "run1/traj.dump",    # longest prefix
        "es/gnn/run1/COLVAR": trees["gnn"] / "run1/COLVAR",
        "es/gnn/run1/cv.pt": trees["gnn"] / "run1/cv.pt",
        "es/other/run2/traj.dump": trees["es"] / "other/run2/traj.dump",
        "es/gnn/run3/traj.dump": trees["override"] / "moved.dump",   # files: wins
    }
    for src in want.values():
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("x")
    # decoys: where the losing rules would have linked
    for decoy in (trees["root"] / "es/gnn/run1/traj.dump",
                  trees["es"] / "gnn/run1/traj.dump", trees["gnn"] / "run3/traj.dump"):
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_text("decoy")
    extra = {"prefixes": {"es/": str(trees["es"]), "es/gnn": str(trees["gnn"])},
             "files": {"es/gnn/run3/traj.dump": str(trees["override"] / "moved.dump")}}
    return md_root, _map(tmp_path, md_root, trees["root"], extra=extra), want


def test_prefix_roots_win_over_root_and_lose_to_files(tmp_path):
    md_root, m, want = _prefix_case(tmp_path)
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 0
    res = md_root / "toy" / "results"
    for rel, src in want.items():
        assert (res / rel).is_symlink(), rel
        assert Path(os.readlink(res / rel)) == src.resolve(), rel
    entry = link_results.load_map(m, md_root)["toy"]
    # a prefix matches whole path components: es/gnn does not reach es/gnnx/
    assert entry.source("es/gnnx/y.dump") == entry.prefixes["es"] / "gnnx/y.dump"
    assert entry.source("esx.dump") == entry.root / "esx.dump"


@pytest.mark.parametrize("prefixes, needle", [
    ({"es/": "relative/dir"}, "absolute"),
    ({"/es/": "/abs"}, "/es/"),
    ({"es/../x/": "/abs"}, "es/../x/"),
    ({"": "/abs"}, "prefix"),
    ({"es/": "/a", "es": "/b"}, "twice"),
])
def test_the_map_rejects_a_bad_prefix(tmp_path, prefixes, needle):
    md_root = _tree(tmp_path, _manifest())
    m = md_root / "results_map.yaml"
    m.write_text(yaml.safe_dump({"toy": {"root": "/r", "prefixes": prefixes}}))
    with pytest.raises(link_results.MapError) as e:
        link_results.load_map(m, md_root)
    assert needle in str(e.value)


def test_a_prefix_that_matches_no_manifest_path_is_refused(tmp_path):
    md_root = _tree(tmp_path, _manifest())
    src = _sources(tmp_path, ["r1.dump"])
    m = _map(tmp_path, md_root, src, extra={"prefixes": {"es/typo/": str(tmp_path)}})
    rep = link_results.link_system("toy", link_results.load_map(m, md_root)["toy"], md_root)
    assert any("es/typo" in r for r in rep.refused), rep.refused
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 1


def test_a_map_of_prefixes_alone_needs_no_root(tmp_path):
    md_root = _tree(tmp_path, _manifest2([_run("a", ["es/a.dump"])]))
    src = _sources(tmp_path, ["a.dump"])
    m = md_root / "results_map.yaml"
    m.write_text(yaml.safe_dump({"toy": {"prefixes": {"es/": str(src)}}}))
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 0
    m.write_text(yaml.safe_dump({"toy": {"files": {}}}))
    with pytest.raises(link_results.MapError, match="root"):
        link_results.load_map(m, md_root)
    # a path that neither a prefix nor a root reaches is a missing source, not a crash
    md_root2 = _tree(tmp_path / "two", _manifest2([_run("a", ["es/a.dump", "b.dump"])]))
    m2 = md_root2 / "results_map.yaml"
    m2.write_text(yaml.safe_dump({"toy": {"prefixes": {"es/": str(src)}}}))
    rep = link_results.link_system("toy", link_results.load_map(m2, md_root2)["toy"],
                                   md_root2)
    assert any("b.dump" in s for s in rep.missing_source), rep.missing_source


def test_link_results_links_the_companions_and_check_passes(tmp_path):
    src = _companion_tree(tmp_path / "src") / "toy" / "results"   # laid out as results/
    md_root = _tree(tmp_path / "repo", _manifest2([_companion_run()]))
    m = _map(tmp_path, md_root, src)
    assert link_results.main(["--map", str(m), "--md-root", str(md_root)]) == 0
    res = md_root / "toy" / "results"
    for rels in COMPANIONS.values():
        for rel in (rels if isinstance(rels, list) else [rels]):
            assert (res / rel).is_symlink(), rel
            assert Path(os.readlink(res / rel)) == (src / rel).resolve(), rel
    assert manifest.check_system("toy", md_root=md_root) == []
    # the map may name a companion under files:, but not a path the manifest lacks
    m = _map(tmp_path, md_root, src, extra={"files": {"r1/HILLS": str(src / "r1/HILLS"),
                                                      "r1/nope": str(src / "r1/HILLS")}})
    rep = link_results.link_system("toy", link_results.load_map(m, md_root)["toy"], md_root)
    assert rep.refused == ["map names 'r1/nope', which md/toy's manifest does not list"]


def test_an_old_system_or_label_is_answered_with_the_new_one(tmp_path, capsys):
    """manifest.py names the system that has a run (get_run) and the es/ system a
    missing short name stands for (--check), instead of a bare KeyError or Errno 2."""
    md_root = _tree(tmp_path, _manifest(system="es/toy", runs=[_run("a", ["a.dump"])]),
                    system="es/toy")
    (md_root / "toy" / "results").mkdir(parents=True)
    (md_root / "toy" / "results" / "manifest.yaml").write_text(
        yaml.safe_dump(_manifest(system="toy", runs=[_run("b", ["b.dump"])])))
    with pytest.raises(KeyError, match="a run of that name is es/toy/a"):
        manifest.get_run("toy", "a", md_root=md_root)
    md2 = _tree(tmp_path / "two", _manifest(system="es/demo", runs=[_run()]),
                system="es/demo")
    assert manifest.main(["--check", "demo", "--md-root", str(md2)]) == 1
    out = capsys.readouterr().out
    assert ("FAIL demo: no md/demo/results/manifest.yaml" in out
            and "did you mean es/demo?" in out)
