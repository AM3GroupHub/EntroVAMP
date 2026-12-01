"""Session hooks. The important one: an unregistered skip fails the suite.

A skipped test occupies a passing slot while checking nothing, the same failure mode as
an assertion that is true by construction. So skips are allowed only where they are
declared here, with a reason, and anything else is an error.

No skip count is kept here: it depends on which optional inputs a machine has (the data
root, md/ links, linked run folders, a GPU). What holds everywhere: every skip is an
entry below, so a bare clone goes green with registered skips only, and `pytest -rs`
lists each with its reason. Any NEW skip, anywhere, turns the suite red.
"""
import pytest

#: The enhanced-sampling rule: every data-backed test is NAMED test_archive_<...> and has
#: a bare-clone counterpart, test_committed_<...>, in the same file. One prefix per file
#: is registered below, each with what that file's data-backed tests need.
_ES_ARCHIVE = ("data-backed test of this file (named test_archive_*); its "
               "bare-clone counterpart is the test_committed_* of the same file. Needs: ")

# nodeid prefix -> why a skip there is legitimate. Keep this list short, and
# prefer installing the dependency over adding an entry.
ALLOWED_SKIPS = {
    # ---- the enhanced-sampling stage (one entry per file, prefix test_archive_)
    "tests/unit/test_cv_metad_vs_plumed.py::test_archive_":
        _ES_ARCHIVE + "opt-in (ENTROVAMP_DATA or ENTROVAMP_PLUMED set): a plumed "
        "binary, not the archive (the decks and walks are the test's own).",
    # ---- earlier entries
    "tests/experiments/test_experiment_entropy_lps.py::test_the_nine_svib_configs_reproduce_the_reference_values_from_the_dumps":
        "recomputes the nine Li3PS4 S_vib (alpha, beta, gamma at 300, 600, 1000 K) from "
        "each chain's four dump chunks (~23 GB) linked under md/li3ps4/results/ "
        "(python md/link_results.py; md/README.md), which a bare clone does not have; "
        "marked slow. On a bare clone the recipe and md/ run of each config, the "
        "manifest cut against the reference frame counts, and expected/lps_svib.json are checked "
        "by test_each_svib_config_states_the_reference_recipe_and_names_its_md_run, "
        "test_the_manifest_cut_gives_the_frames_the_reference_used and "
        "test_lps_svib_json_is_internally_consistent.",
    "tests/experiments/test_experiment_entropy_agi.py::test_every_config_run_dir_exists":
        "resolves the three AgI encode caches; needs the checkpoint tree on scratch. "
        "The shape of each path IS checked on a bare clone, by "
        "test_the_config_run_dir_is_shaped_like_a_real_encode_cache.",
    "tests/experiments/test_experiment_entropy_agi.py::test_the_train_configs_are_the_archived_runs_own":
        "compares each AgI train config with the training_config.yaml its manifest run "
        "wrote, which lives in the checkpoint tree under $ENTROVAMP_DATA. On a bare clone "
        "test_each_phase_has_a_train_config_that_names_its_manifest_run checks what does "
        "not need the archive: the run name (task, K, lag, seed), the dump and type map "
        "of system.yaml, and the train + val window.",
    "tests/experiments/test_experiment_entropy_agi.py::test_the_svib_configs_reproduce_the_pinned_values_from_the_dumps":
        "recomputes the three AgI S_vib from the ~5 GB dumps linked under "
        "md/agi/results/ (python md/link_results.py; md/README.md), which a bare clone "
        "does not have. The recipe in each config, the md/ run it names and the "
        "committed reports are checked on a bare clone, by "
        "test_the_svib_config_carries_the_papers_recipe, "
        "test_the_named_md_run_is_the_phases_400K_dump_at_10_fs and "
        "test_the_committed_svib_report_matches_the_pinned_value.",
    "tests/es/test_experiment_es_agi.py::test_the_driver_reproduces_the_committed_frame0_for_all_three_cvs":
        "exports the three CVs from the archived joint checkpoint and drives them "
        "through the plumed binary on the fixed frame of the md/ run es/agi/alpha_380K_npt "
        "(linked under md/es/agi); needs that link, and the checkpoint, the npz and the "
        "campaign's CV files under $ENTROVAMP_DATA.",
    "tests/es/test_experiment_es_agi.py::test_the_cpu_export_measurement_regenerates_cv_export":
        "re-measures q_ref and the basin anchors through the archived checkpoint on the "
        "joint npz (1.3 GB on disk) under $ENTROVAMP_DATA. The committed values are checked "
        "against the campaign's record on a bare clone.",
    "tests/es/test_experiment_es_agi.py::test_the_export_refuses_a_label_swapped_system_yaml":
        "exports against the archived joint checkpoint under $ENTROVAMP_DATA. The same "
        "refusal is checked on a bare clone against a tiny checkpoint that records its "
        "partition, by test_floored_kl.py::test_export_refuses_a_label_swapped_partition.",
    "tests/unit/test_entropy_sloc_policy.py::test_gpu":
        "the GPU m-scan is optional; torch reports no CUDA "
        "device on a CPU-only clone. Every test whose name starts test_gpu asserts "
        "GPU/CPU equivalence and has nothing to check without one.",
    "tests/experiments/test_run_scripts.py::test_every_run_script_parses":
        "shells out to `bash -n`; there is nothing to parse the run/ scripts with if "
        "bash is absent. The scripts are #!/usr/bin/env bash, so this cannot skip on "
        "any machine that could run them, and the -c/--config gate beside it is pure "
        "text and never skips.",
    # the repository-wide guards of test_package_invariants.py
    "tests/test_package_invariants.py::test_no_private_name_in_a_tracked_file":
        "the names it forbids are read from the git-ignored tests/private_names.txt (one "
        "token per line), so that no name is written into the repository to forbid it; "
        "without that file there is nothing to check against. The path and account-id "
        "half of the rule is checked everywhere, by "
        "test_no_machine_path_in_a_tracked_file.",
    **{f"tests/test_package_invariants.py::{_name}":
       "lists the tracked files with `git ls-files`; a copy of the tree that is not a "
       "git checkout (an unpacked archive) has no list of what is tracked. The src/ "
       "checks of the same file read the package directly and never skip."
       for _name in ("test_no_machine_path_in_a_tracked_file",
                     "test_the_exemptions_are_live", "test_the_scan_covers_the_whole_tree",
                     "test_no_tracked_symlink",
                     "test_no_tracked_npz_needs_pickle_or_names_a_machine_or_a_person")},
    # `test_cv_metatomic.py`'s round trip is NOT registered: the repository's own
    # environment carries PLUMED with the metatomic module (env/setup_env.sh), so a skip there means metatomic is not importable -- the
    # suite is running under an interpreter that recipe did not build -- and the test
    # must say so by failing the session. (The test needs only metatomic-torch, which
    # setup_env.sh installs even with ENTROVAMP_SKIP_PLUMED=1.)
    "tests/md/test_md_folder.py::test_the_linked_results_pass_check":
        "reads the first two frames and the tail of every trajectory linked under "
        "md/<system>/results/; the links are machine-local (python md/link_results.py "
        "with a md/results_map.yaml), so a bare clone has none. It skips only when "
        "NOTHING is linked; partly linked fails. The same checker is run on a bare clone against synthetic "
        "dumps, by test_check_passes_on_a_dump_that_matches, "
        "test_check_catches_a_mismatch and the seam tests, and every committed "
        "manifest is validated by test_every_committed_manifest_satisfies_the_contract.",
    "tests/md/test_md_folder.py::test_a_cache_folder_holds_one_npz_per_chunk_of_a_manifest_run":
        "checks a machine's optional, git-ignored md/<system>/cache/ (trajectory "
        "caches linked or parsed for the analysis); a bare clone has none, and a "
        "machine may have one for li3ps4 only. The checker itself runs on every clone "
        "against a synthetic cache folder, one good and one with strays, by "
        "test_the_cache_checker_accepts_the_layout_and_names_every_stray.",
}

@pytest.fixture
def es_archived_run(tmp_path, monkeypatch):
    """Factory: make an enhanced-sampling export config's ``run:`` resolvable from the
    data root alone.

    ``es_archived_run("agi_es/agi_joint_kag14_mh1_380")`` links the archived training
    folder ``$ENTROVAMP_DATA/checkpoints/enhanced_sampling/training/<run>`` into
    ``tmp_path/runs/<system>/`` (``entrovamp.runs.link_run``: per-file links, nothing
    written into the archive) and points ``ENTROVAMP_RUNS`` there, so the export still
    goes through ``run:`` but needs neither ``run/01_fetch.sh`` nor the repository's
    ``checkpoints/``. Returns the run folder.
    """
    from pathlib import Path

    from entrovamp.paths import data_root
    from entrovamp.runs import link_run
    root = tmp_path / "runs"
    monkeypatch.setenv("ENTROVAMP_RUNS", str(root))

    def link(run: str) -> Path:
        system, name = str(run).split("/")
        src = data_root() / "checkpoints" / "enhanced_sampling" / "training" / name
        return Path(link_run(src, root / system)["run_folder"])
    return link


_skipped: list[tuple[str, str]] = []


def _skip_reason(report) -> str:
    if hasattr(report, "wasxfail"):          # an xfail is reported as a skip: say so
        return f"xfail: {report.wasxfail}"
    if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
        return str(report.longrepr[2])
    return ""


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped:
        _skipped.append((item.nodeid, _skip_reason(report)))


def pytest_collectreport(report):
    """A skip at collection (a module-level ``pytest.skip(..., allow_module_level=True)``
    or ``pytest.importorskip``) skips a whole file before any test item exists, so the
    hook above never sees it: it is held to the registry here, by the file's node id,
    which only a whole-file key matches."""
    if report.skipped:
        _skipped.append((report.nodeid, _skip_reason(report)))


def pytest_sessionfinish(session, exitstatus):
    unregistered = [(nid, why) for nid, why in _skipped
                    if not any(nid.startswith(p) for p in ALLOWED_SKIPS)]
    if not unregistered:
        return
    lines = "\n".join(f"  {nid}\n      {why}" for nid, why in unregistered)
    print(
        "\nERROR: test(s) skipped without being registered in "
        "tests/conftest.py::ALLOWED_SKIPS.\n"
        "A skip is not a pass -- it occupies a passing slot and checks nothing.\n"
        "Either make the test run, or register it with a reason.\n"
        f"{lines}")
    session.exitstatus = 1
