"""The system spec: experiment data the package reads but never contains."""
import pytest
import yaml

from entrovamp.spec import SystemSpec

SPEC = {
    "name": "ExampleBinary",
    "data_root": "example",
    "timestep_fs": 10,
    "type_map": {1: 47, 2: 53},
    "phases": {
        "alpha": {"files": ["alpha.dump"], "temperature_K": 400},
        "beta": {"files": ["beta-a.dump", "beta-b.dump"]},
    },
}


def _write(tmp_path, data=None):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(data if data is not None else SPEC))
    return p


def test_loads_from_yaml(tmp_path):
    spec = SystemSpec.from_yaml(_write(tmp_path))
    assert spec.name == "ExampleBinary"
    assert spec.type_map == {1: 47, 2: 53}
    assert spec.phase("alpha").files == ("alpha.dump",)
    assert spec.phase("alpha").temperature_K == 400
    assert spec.phase("beta").files == ("beta-a.dump", "beta-b.dump")


def test_the_removed_cell_mult_key_is_refused_with_a_reason(tmp_path):
    """cell_mult only fed the cell-entropy estimator S_cell, which is gone; a spec
    still carrying it is refused rather than loaded with the key as an extra."""
    with pytest.raises(ValueError, match="cell_mult: removed with the cell-entropy"):
        SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, cell_mult=[4, 4, 4])))
    assert not hasattr(SystemSpec.from_yaml(_write(tmp_path)), "cell_mult")


def test_yaml_string_keys_in_type_map_become_ints(tmp_path):
    """YAML round-trips map keys as strings; ASE needs ints."""
    data = dict(SPEC, type_map={"1": "47", "2": "53"})
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.type_map == {1: 47, 2: 53}


def test_a_bare_file_list_is_accepted_as_a_phase(tmp_path):
    data = dict(SPEC, phases={"alpha": "alpha.dump", "beta": ["b1.dump", "b2.dump"]})
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.phase("alpha").files == ("alpha.dump",)
    assert spec.phase("beta").files == ("b1.dump", "b2.dump")


def test_unknown_phase_error_lists_what_is_available(tmp_path):
    spec = SystemSpec.from_yaml(_write(tmp_path))
    with pytest.raises(KeyError, match="alpha"):
        spec.phase("gamma")


def test_missing_required_keys_are_named(tmp_path):
    with pytest.raises(ValueError, match="data_root"):
        SystemSpec.from_dict({"name": "X", "phases": {}})


def test_a_phase_without_files_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="lists no files"):
        SystemSpec.from_dict({"name": "X", "data_root": "x",
                              "phases": {"alpha": {"temperature_K": 300}}})


def test_missing_spec_file_is_reported_by_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="system spec not found"):
        SystemSpec.from_yaml(tmp_path / "nope.yaml")


def test_dt_is_derived_not_stored(tmp_path):
    spec = SystemSpec.from_yaml(_write(tmp_path))
    assert spec.dt_ns() == pytest.approx(1e-5)
    assert spec.dt_ns(stride=100) == pytest.approx(1e-3)


def test_dt_without_a_timestep_raises(tmp_path):
    data = {k: v for k, v in SPEC.items() if k != "timestep_fs"}
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    with pytest.raises(ValueError, match="timestep_fs"):
        spec.dt_ns()


def test_unknown_keys_are_kept_in_extras(tmp_path):
    data = dict(SPEC, rdf_pairs=[["Ag-I", 47, 53]])
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.extras["rdf_pairs"] == [["Ag-I", 47, 53]]


def test_the_first_shell_cn_is_per_phase_and_per_element(tmp_path):
    """The m at which S_loc is quoted is crystallography, so it lives here.

    It used to be copied into every analysis config -- 118 entries, 114 of them
    generated lines in one grid -- which is 118 chances for one of six numbers to be
    wrong and one more convention a reader had to know existed.
    """
    data = dict(SPEC, type_map={1: 3, 2: 15, 3: 16}, phases={
        "alpha": {"files": ["alpha.dump"], "first_shell_cn": {"Li": 6, "S": 4}},
        "gamma": {"files": ["gamma.dump"], "first_shell_cn": {"Li": 8, "S": 4}},
    })
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.phase("alpha").first_shell_cn == {"Li": 6, "S": 4}
    assert spec.first_shell_cn_for("alpha", "Li") == 6
    assert spec.first_shell_cn_for("gamma", "Li") == 8
    assert spec.first_shell_cn_for("gamma", "S") == 4


def test_an_element_with_no_first_shell_gets_None_not_zero(tmp_path):
    """None means "the spec states no first shell"; 0 would mean something else.

    `m = 0` is the pipeline's UNCONDITIONED sentinel -- run the scan, report the
    unconditioned value -- and conflating it with "this phase has no first shell"
    is the confusion this field was moved here to end. A liquid, or a superionic
    sublattice, simply has no entry, and the sieve decides the branch from the data.
    """
    data = dict(SPEC, phases={"liquid": {"files": ["l.dump"]}})
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.phase("liquid").first_shell_cn == {}
    assert spec.first_shell_cn_for("liquid", "Al") is None


@pytest.mark.parametrize("cn", [0, -3, 2.5, "six", None])
def test_a_first_shell_cn_that_is_not_a_coordination_number_is_rejected(tmp_path, cn):
    """Zero is rejected deliberately: it is not a coordination number, and the one
    way it could be read -- as the unconditioned sentinel -- belongs to a config's
    `m`, not to a field of crystallographic facts."""
    data = dict(SPEC, phases={"alpha": {"files": ["a.dump"],
                                        "first_shell_cn": {"Ag": cn}}})
    with pytest.raises(ValueError, match="first_shell_cn"):
        SystemSpec.from_yaml(_write(tmp_path, data))


def test_a_first_shell_cn_that_is_not_a_mapping_is_rejected(tmp_path):
    data = dict(SPEC, phases={"alpha": {"files": ["a.dump"], "first_shell_cn": 12}})
    with pytest.raises(ValueError, match="map an element symbol"):
        SystemSpec.from_yaml(_write(tmp_path, data))


def test_a_first_shell_cn_for_an_element_the_type_map_does_not_hold_is_refused(tmp_path):
    """``{ag: 12}`` would never match the cache's "Ag": the spec would state a first
    shell that ``first_shell_cn_for`` then never returns."""
    data = dict(SPEC, phases={"alpha": {"files": ["a.dump"],
                                        "first_shell_cn": {"ag": 12}}})
    with pytest.raises(ValueError, match=r"'ag'.*\['Ag', 'I'\]"):
        SystemSpec.from_yaml(_write(tmp_path, data))


def test_without_a_type_map_element_symbols_are_not_checked(tmp_path):
    """No type_map, no element list to check a symbol against: accepted as before."""
    data = {"name": "X", "data_root": ".",
            "phases": {"hcp": {"files": ["h.dump"], "first_shell_cn": {"Ag": 12},
                               "sieve_thresh": {"Ag": 0.0}}}}
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.first_shell_cn_for("hcp", "Ag") == 12
    assert spec.sieve_thresholds_for("hcp", "Ag") == {"sieve_thresh": 0.0}


def test_the_decision_window_is_system_wide_and_a_phase_may_override_it(tmp_path):
    """Every phase of a campaign shares its training split, so it is stated once.

    A phase override exists because nothing guarantees it for a campaign whose
    phases were trained differently; normally no phase sets it.
    """
    data = dict(SPEC, sieve_frames=140000, phases={
        "alpha": {"files": ["a.dump"]},
        "beta": {"files": ["b.dump"], "sieve_frames": 233333},
    })
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.sieve_frames == 140000
    assert spec.decision_frames("alpha") == 140000
    assert spec.decision_frames("beta") == 233333
    assert spec.decision_frames() == 140000


def test_a_system_with_no_decision_window_reports_None(tmp_path):
    """There is no method default: one campaign's split applied to another can flip
    a phase's estimator, so "unset" must stay distinguishable from any number."""
    spec = SystemSpec.from_yaml(_write(tmp_path))
    assert spec.sieve_frames is None
    assert spec.decision_frames("alpha") is None


@pytest.mark.parametrize("frames", [0, -1, 1.5, "many"])
def test_a_decision_window_that_is_not_a_frame_count_is_rejected(tmp_path, frames):
    with pytest.raises(ValueError, match="sieve_frames"):
        SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, sieve_frames=frames)))


def test_the_new_keys_do_not_land_in_extras(tmp_path):
    """`extras` is the escape hatch for keys the schema does not know. A field that
    the schema DOES know must be parsed, or `spec.sieve_frames` stays None while
    system.yaml plainly states it."""
    spec = SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, sieve_frames=10)))
    assert "sieve_frames" not in spec.extras
    assert spec.sieve_frames == 10


# --- the REPORT window, which followed the decision window into system.yaml ---------


def test_the_report_window_is_system_wide_and_a_phase_may_override_it(tmp_path):
    """The other half of the protocol, in the same place and with the same shape.

    The decision window moved here first and the report window was deliberately left
    in the configs, which meant a reader had to look in two places to know which
    frames a published number came from. A phase override exists for the same reason
    it does for the decision window, and is normally unset.
    """
    data = dict(SPEC, start_frac=0.3, phases={
        "alpha": {"files": ["a.dump"]},
        "beta": {"files": ["b.dump"], "skip_frames": 100000},
    })
    spec = SystemSpec.from_yaml(_write(tmp_path, data))
    assert spec.start_frac == 0.3 and spec.skip_frames is None
    assert spec.report_window() == {"start_frac": 0.3}
    assert spec.report_window("alpha") == {"start_frac": 0.3}
    # a phase's absolute cut replaces the system's fraction OUTRIGHT -- the two
    # parameterisations are never merged, because an absolute cut wins in run_entropy
    # and a fraction left beside it would be dead text
    assert spec.report_window("beta") == {"skip_frames": 100000}


def test_a_system_with_no_report_window_reports_an_empty_mapping(tmp_path):
    """Distinguishable from any window, so `run_entropy` can tell "not stated" from
    "stated as 0.3". Unlike the decision window this is not fatal: select_window has
    its own default."""
    spec = SystemSpec.from_yaml(_write(tmp_path))
    assert spec.report_window() == {} and spec.report_window("alpha") == {}
    assert spec.skip_frames is None and spec.start_frac is None


@pytest.mark.parametrize("frac", [-0.1, 1.0, 1.5, "half"])
def test_a_report_window_fraction_outside_zero_to_one_is_rejected(tmp_path, frac):
    """1.0 is excluded on purpose: it drops the whole trajectory, and the estimators
    would then report on an empty slice as if it were data."""
    with pytest.raises(ValueError, match="start_frac"):
        SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, start_frac=frac)))


@pytest.mark.parametrize("frames", [0, -5, 2.5, "lots"])
def test_a_report_window_cut_that_is_not_a_frame_count_is_rejected(tmp_path, frames):
    with pytest.raises(ValueError, match="skip_frames"):
        SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, skip_frames=frames)))


def test_stating_both_halves_of_the_report_window_is_refused(tmp_path):
    """Not ranked, refused: run_entropy lets the absolute cut win, so a spec naming
    both would make one of its own two lines dead text -- in the file a reader goes to
    in order to find out which frames were analysed."""
    with pytest.raises(ValueError, match="skip_frames"):
        SystemSpec.from_yaml(
            _write(tmp_path, dict(SPEC, skip_frames=1000, start_frac=0.3)))
    with pytest.raises(ValueError, match="skip_frames"):
        SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, phases={
            "alpha": {"files": ["a.dump"], "skip_frames": 10, "start_frac": 0.3}})))


def test_the_report_window_keys_do_not_land_in_extras(tmp_path):
    spec = SystemSpec.from_yaml(_write(tmp_path, dict(SPEC, skip_frames=10)))
    assert "skip_frames" not in spec.extras and "start_frac" not in spec.extras
    assert spec.skip_frames == 10


def test_blocks_and_partition_parse_in_block_order(tmp_path):
    y = tmp_path / "system.yaml"
    y.write_text("""
name: T
data_root: Data/T
type_map: {1: 13}
phases:
  liquid: {files: [l.dump], temperature_K: 750}
  solid:  {files: [s.dump], temperature_K: 750}
blocks:
  - {phase: liquid, npz_block: 0}
  - {phase: solid,  npz_block: 1}
phase_partition:
  liquid: [0, 1, 2]
  solid: [3]
""")
    spec = SystemSpec.from_yaml(y)
    assert [b.phase for b in spec.blocks] == ["liquid", "solid"]
    assert spec.partition_list() == [[0, 1, 2], [3]]
    assert spec.phase_by_block() == [0, 1]


def test_a_block_naming_an_unknown_phase_is_refused(tmp_path):
    y = tmp_path / "system.yaml"
    y.write_text("""
name: T
data_root: Data/T
phases:
  liquid: {files: [l.dump]}
blocks:
  - {phase: liquid, npz_block: 0}
  - {phase: gas, npz_block: 1}
""")
    # no phase_partition: a partition naming `gas` would be refused by ITS check,
    # whose message also names `gas`, and the block check would go untested
    with pytest.raises(ValueError, match="blocks names phase 'gas'"):
        SystemSpec.from_yaml(y)


def test_a_partition_without_blocks_is_refused(tmp_path):
    y = tmp_path / "system.yaml"
    y.write_text("""
name: T
data_root: Data/T
phases:
  liquid: {files: [l.dump]}
phase_partition: {liquid: [0, 1]}
""")
    with pytest.raises(ValueError, match="blocks"):
        SystemSpec.from_yaml(y)


def test_blocks_must_be_the_npz_blocks_in_order(tmp_path):
    """Class c is block c is npz block c: a permuted or gapped npz_block list would
    silently hand one phase another phase's class, so it is refused at parse time."""
    y = tmp_path / "system.yaml"
    y.write_text("""
name: T
data_root: Data/T
phases:
  liquid: {files: [l.dump]}
  solid: {files: [s.dump]}
blocks:
  - {phase: liquid, npz_block: 1}
  - {phase: solid, npz_block: 0}
phase_partition: {liquid: [0, 1, 2], solid: [3]}
""")
    with pytest.raises(ValueError, match="npz_block"):
        SystemSpec.from_yaml(y)


def test_a_spec_without_blocks_has_no_partition():
    spec = SystemSpec.from_dict({"name": "T", "data_root": "d",
                                 "phases": {"liquid": {"files": ["l.dump"]}}})
    assert spec.blocks == () and spec.phase_partition == {}
    assert spec.partition_list() == [] and spec.phase_by_block() == []
    assert "blocks" not in spec.extras and "phase_partition" not in spec.extras
