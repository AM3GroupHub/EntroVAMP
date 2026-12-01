"""experiments/entropy_lps: the S_vib of the iso exp-cell chains.

The nine svib configs and expected/lps_svib.json are checked on a bare clone; the nine
trajectory-backed cases (marked `slow`, about ten minutes each) need the chunks linked
under md/li3ps4/results/ and are registered skips without them. The saved reference
spectra are read in place where the reference tree is reachable (a registered skip elsewhere).
"""
import json
import math
from pathlib import Path

import pytest
import yaml

from entrovamp.spec import SystemSpec

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "entropy_lps"
#: the experiment's reference page, where the README's detailed sections are
DOC_PAGE = REPO / "docs" / "experiments" / "entropy_lps.md"
SPEC = SystemSpec.from_yaml(EXP / "system.yaml")


# --- S_vib of the iso exp-cell chains (2026-11-14) -------------------------------------
# The reference S_vib analysis of the iso exp-cell run set (MACE-MH-1, 5 ns) stores,
# per chain, the quantum S_vib and the spectrum it was integrated from (`<tag>_vdos.dat`:
# E in meV, g area-normalised to 1 per eV). The INTEGRAL half of
# configs/svib_gamma_300K.yaml (the reference floor, a 1e-12 eV cut; the trapezoid; 3 modes per
# atom) is checked twice:
#   * on a bare clone, on a synthetic spectrum built here on the reference energy grid,
#     against an independent transcription of the reference formula (no reference
#     number enters);
#   * where the read-only reference tree is reachable, on the saved reference spectra
#     read in place, against the values stored beside them.
# Nothing of the reference tree is distributed with this repository. The SPECTRUM half (the four dump
# chunks of each chain -> vacf_vdos -> s_vib, through the svib driver and md/) is the
# nine-chain section at the end of this file.

#: The reference values, J/(K mol of atoms): `Svib_J_per_molK_per_atom` of
#: data/{gamma,beta}_300K.json and alpha300K_window1500ps/alpha_300K.json, in full. The
#: alpha row is the 1500-5000 ps one that replaces iso_summary.csv's (the reference README).
LPS_SVIB_QUANTUM_300K = {"gamma": 23.755603913992314, "beta": 25.128985757745752,
                         "alpha": 25.535266154613034}
#: The classical S_vib of the same three spectra, same cut, same trapezoid -- what
#: s_vib(kind="classical") gives on them (the reference stores only the quantum value; the
#: classical one is derived from the same spectrum: 21.413 / 22.895 / 23.322). alpha's
#: 23.322 is the 1500-5000 ps spectrum's; the superseded 500-5000 ps one,
#: data/alpha_300K_vdos.dat, gives 23.323 / quantum 25.537.
LPS_SVIB_CLASSICAL_300K = {"gamma": 21.413062599101725, "beta": 22.89454724349228,
                           "alpha": 23.32183115319846}
#: Measured: ours sits 4.4e-10 to 4.7e-10 below the reference quantum values (constants.R_GAS
#: is the exact SI value truncated to ten digits, 1.8e-11 relative); asserted with margin.
LPS_SVIB_TOL = 1e-8
#: The reference energy grid: the rFFT axis of one 2048-frame segment at 6 fs, 1025 points
#: 0.3366 meV apart (0 to 344.6 meV). The Planck constant is the one the reference script uses.
LPS_SEGMENT_FRAMES, LPS_DT_FS, H_EV_S = 2048, 6.0, 4.135667696e-15


def _lps_spectrum(path):
    """A reference file -> (E in eV, g per atom): E is in meV and g is normalised to 1 per eV."""
    import numpy as np

    a = np.loadtxt(path, skiprows=1)
    return a[:, 0] / 1000.0, 3.0 * a[:, 1]


def _lps_svib(E, g, kind):
    """entrovamp.thermo.s_vib with the Li3PS4 config's cut, quadrature and policy, at
    the temperature of the md/ run it names."""
    from entrovamp.data import read_md_run
    from entrovamp.thermo import s_vib

    cfg = yaml.safe_load((EXP / "configs" / "svib_gamma_300K.yaml").read_text())
    T = read_md_run(cfg["md_run"], md_root=MD_ROOT).temperature_K
    return s_vib(E, g, T=float(T), low_e_cut=float(cfg["low_e_cut_eV"]),
                 kind=kind, quadrature=cfg["quadrature"], on_negative=cfg["on_negative"])


def _synthetic_lps_spectrum(diffusive):
    """A smooth solid-like DOS on the reference grid: (E in eV, g per atom, area 3).

    A Debye-like E^2 part, three Gaussian bands (22, 38, 55 meV) switched on like E^2,
    and, when `diffusive` > 0, a Lorentzian of half-width 3 meV that gives g(0) > 0.
    Deterministic; the area is normalised by the trapezoid on the whole grid, as the reference one is.
    """
    import numpy as np

    n = LPS_SEGMENT_FRAMES // 2 + 1
    E = np.arange(n) * H_EV_S / (LPS_SEGMENT_FRAMES * LPS_DT_FS * 1e-15)
    meV = 1e3 * E
    debye = (meV / 10.0) ** 2 * np.exp(-(meV / 10.0) ** 2)
    bands = sum(w * np.exp(-0.5 * ((meV - c) / s) ** 2)
                for w, c, s in ((0.8, 22.0, 4.0), (0.5, 38.0, 5.0), (0.3, 55.0, 3.0)))
    shape = debye + (1.0 - np.exp(-(meV / 8.0) ** 2)) * bands
    shape = shape + diffusive / (1.0 + (meV / 3.0) ** 2)
    return E, 3.0 * shape / np.trapezoid(shape, E)


def _reference_formula_s_vib(E, g, T, kind):
    """S_vib in J/(K mol of atoms), from the reference formula, without entrovamp.

    The reference `harmonic`: g normalised to area 1 (per mode); the integrand evaluated at E
    clipped to 1e-12 eV, x = E/kT; quantum x/(e^x - 1) - ln(1 - e^-x), classical
    1 - ln x; the trapezoid over the grid as it is; times 3 modes per atom and R
    (here k_B N_A, exact SI).
    """
    import numpy as np

    kb_ev, r_gas = 8.617333262145e-5, 1.380649e-23 * 6.02214076e23
    per_mode = g / np.trapezoid(g, E)
    x = np.clip(E, 1e-12, None) / (kb_ev * T)
    if kind == "quantum":
        f = x / np.expm1(x) - np.log(-np.expm1(-x))
    else:
        f = 1.0 - np.log(x)
    return 3.0 * r_gas * float(np.trapezoid(f * per_mode, E))


@pytest.mark.parametrize("diffusive", (0.0, 0.05), ids=("g0_zero", "g0_finite"))
def test_the_lps_svib_recipe_integrates_a_synthetic_spectrum_as_the_reference_formula_does(
        diffusive):
    """Bare clone: the integral side of the Li3PS4 recipe, on a spectrum built here.

    The svib driver has no entry point that takes a spectrum (it starts from a dump),
    so this checks the library call the driver makes for each of its two report
    blocks, with the config's keys, and not the report itself.
    """
    import numpy as np

    E, g = _synthetic_lps_spectrum(diffusive)
    assert E.size == 1025 and 1e3 * (E[1] - E[0]) == pytest.approx(0.33656, abs=1e-5)
    assert (g[0] == 0.0) if diffusive == 0.0 else (g[0] > 0.0)
    assert np.all(g >= 0.0)
    from entrovamp.data import read_md_run

    T = float(read_md_run(yaml.safe_load(
        (EXP / "configs" / "svib_gamma_300K.yaml").read_text())["md_run"],
        md_root=MD_ROOT).temperature_K)
    got = {}
    for kind in ("quantum", "classical"):
        out = _lps_svib(E, g, kind)
        assert out["dos_modes"] == pytest.approx(3.0, rel=1e-12)
        got[kind] = out["S_J_per_mol_K_of_dos"]
        assert got[kind] == pytest.approx(_reference_formula_s_vib(E, g, T, kind), rel=1e-10)
    assert got["quantum"] > got["classical"]


def test_no_reference_file_is_distributed_and_the_docs_say_where_s_vib_is_checked():
    """The reference spectra are not distributed. The README section and the config
    header say what is checked where, and name no copy of them in the repository."""
    assert not (REPO / "tests" / "fixtures" / "lps_svib_5ns").exists()
    # the section moved whole to the experiment's reference page
    readme = DOC_PAGE.read_text().split("## S_vib of the iso exp-cell chains", 1)[1]
    header = "\n".join(line for line in (EXP / "configs" / "svib_gamma_300K.yaml")
                       .read_text().splitlines() if line.startswith("#"))
    for name, text in (("docs/experiments/entropy_lps.md", readme),
                       ("svib_gamma_300K.yaml", header)):
        assert "synthetic" in text and "not distributed" in text, name
        assert "fixtures" not in text and "committed cop" not in text, name
        assert "byte for byte" not in text, name


#: Spectral keys the AgI and Li3PS4 recipes share on purpose, and the ones that differ
#: on purpose (each config's header says why). The AgI recipe is the one the paper's SI
#: states; the Li3PS4 one is the reference analysis recipe, which the paper does not
#: state but its Li3PS4 free energies were made with.
SVIB_SHARED = ("route", "window", "remove_com", "kind", "on_negative")
SVIB_DELIBERATELY_DIFFERENT = ("segment_frames", "quadrature", "low_e_cut_eV",
                               "skip_frames")


@pytest.mark.parametrize("agi_phase", ("alpha", "hcp", "cubic"))
def test_the_agi_and_lps_svib_recipes_agree_where_they_are_meant_to(agi_phase):
    agi_path = REPO / "experiments" / "entropy_agi" / "configs" / f"svib_{agi_phase}.yaml"
    lps_path = EXP / "configs" / "svib_gamma_300K.yaml"
    agi, lps = (yaml.safe_load(p.read_text()) for p in (agi_path, lps_path))
    for key in SVIB_SHARED:
        assert agi[key] == lps[key], (key, agi[key], lps[key])
    assert agi["kind"] == "classical"
    # mass weighting: both weight every species by its own mass, named by element
    assert isinstance(agi["mass_amu"], dict) and isinstance(lps["mass_amu"], dict)
    for key in SVIB_DELIBERATELY_DIFFERENT:
        assert agi.get(key) != lps.get(key), key
    # and each config's comments name the keys that differ
    for path in (agi_path, lps_path):
        comments = "\n".join(line for line in path.read_text().splitlines()
                             if line.lstrip().startswith("#"))
        for key in ("segment_frames", "quadrature"):
            assert key in comments, (path.name, key)
        assert "Li3PS4" in comments or "AgI" in comments


def test_the_readme_says_what_is_verified_and_what_is_not():
    # the section moved whole to the experiment's reference page
    text = DOC_PAGE.read_text()
    section = text.split("## S_vib of the iso exp-cell chains", 1)[1]
    assert "svib_gamma_300K.yaml" in section
    assert "verified" in section and "not verified" in section
    assert "23.755603913992" in section and "21.413062599079" in section


# --- S_vib of nine chains from the dumps, through md/ (2026-11-14) ----------------------
# configs/svib_<phase>_<T>K.yaml name their
# md/ run and state the reference recipe; the manifest supplies the files, 6 fs, T, the type map
# and the cut (t_eq_ps). expected/lps_svib.json holds the reference QUANTUM S_vib and frame
# counts, and the CLASSICAL value this package computes from the same spectrum.

MD_ROOT = REPO / "md"
SVIB_EXPECTED = json.loads((EXP / "expected" / "lps_svib.json").read_text())
SVIB_RUNS = tuple(f"{phase}_{T}K" for phase in ("alpha", "beta", "gamma")
                  for T in (300, 600, 1000))
#: The reference recipe, every key of every one of the nine configs besides `md_run`.
REFERENCE_SVIB_RECIPE = {
    "route": "vacf",
    "mass_amu": {"Li": 6.941, "P": 30.974, "S": 32.065},
    "window": "hann",
    "remove_com": True,
    "segment_frames": 2048,
    "kind": "classical",
    "quadrature": "trapezoid",
    "low_e_cut_eV": 1e-12,
    "on_negative": "drop",
    "report_weight_below_cut": True,
}
#: The reference equilibration starts (iso_summary.csv's t_eq_ps); 0 for the other six chains.
REFERENCE_T_EQ_PS = {"alpha_300K": 1500.0, "beta_1000K": 500.0, "gamma_1000K": 350.0}


def _svib_cfg(run):
    return yaml.safe_load((EXP / "configs" / f"svib_{run}.yaml").read_text())


def test_the_nine_svib_configs_are_there():
    on_disk = {p.name for p in (EXP / "configs").glob("svib_*.yaml")}
    assert on_disk == {f"svib_{run}.yaml" for run in SVIB_RUNS}


@pytest.mark.parametrize("run", SVIB_RUNS)
def test_each_svib_config_states_the_reference_recipe_and_names_its_md_run(run):
    """Bare clone. No MD fact and no window in the config: the files, 6 fs, T, the type
    map and the cut all come from the manifest run it names."""
    cfg = _svib_cfg(run)
    assert set(cfg) == set(REFERENCE_SVIB_RECIPE) | {"md_run"}, sorted(cfg)
    for key, want in REFERENCE_SVIB_RECIPE.items():
        assert cfg[key] == want, (run, key, cfg[key])
    assert cfg["md_run"] == f"li3ps4/{run}"


@pytest.mark.parametrize("run", SVIB_RUNS)
def test_the_manifest_cut_gives_the_frames_the_reference_used(run):
    """Bare clone: the run's t_eq_ps maps to the reference n_frames_used through the
    identity skip_frames = floor(1000 t_eq_ps / dt_fs) + 1, and to its segment count."""
    from entrovamp.data import read_md_run

    want = SVIB_EXPECTED["runs"][run]
    md = read_md_run(f"li3ps4/{run}", md_root=MD_ROOT)
    assert md.timestep_fs == 6 == SPEC.timestep_fs
    assert md.temperature_K == want["T_K"] and md.has_velocities and len(md.files) == 4
    assert md.type_map == {1: "Li", 2: "P", 3: "S"}
    assert md.t_eq_ps == want["t_eq_ps"] == REFERENCE_T_EQ_PS.get(run, 0.0)
    skip = md.skip_frames()
    assert skip == math.floor(1000 * md.t_eq_ps / md.timestep_fs) + 1
    assert want["n_frames"] - skip == want["n_frames_used"] == md.n_frames_used
    assert want["n_segments"] == want["n_frames_used"] // SVIB_EXPECTED["segment_frames"]


def test_lps_svib_json_is_internally_consistent():
    exp = SVIB_EXPECTED
    assert set(exp["runs"]) == set(SVIB_RUNS)
    assert exp["unit"] == "J/(K mol of atoms)"
    assert exp["segment_frames"] == REFERENCE_SVIB_RECIPE["segment_frames"]
    assert exp["tolerance"]["quantum_vs_reference"] == 1e-6
    assert {"quantum", "n_frames_used", "n_segments", "check"} <= set(exp["_source"])
    for run, row in exp["runs"].items():
        phase, T = run.split("_")
        assert row["phase"] == phase and f"{row['T_K']}K" == T
        assert row["n_segments"] == row["n_frames_used"] // exp["segment_frames"]
        assert 0 < row["n_frames_used"] < row["n_frames"]
        assert 20.0 < row["S_vib_quantum_reference"] < 60.0
    for phase in ("alpha", "beta", "gamma"):
        q = [exp["runs"][f"{phase}_{T}K"]["S_vib_quantum_reference"] for T in (300, 600, 1000)]
        assert q == sorted(q), phase           # S_vib rises with T in every phase
    # the three 300 K values are the ones the reference per-chain JSON files store (above)
    for phase, value in LPS_SVIB_QUANTUM_300K.items():
        assert exp["runs"][f"{phase}_300K"]["S_vib_quantum_reference"] == value
    # the pinned classical values: below the quantum ones of the same spectrum, and at
    # 300 K equal to the classical integral of the saved reference spectrum (above), so the
    # spectrum this package builds from the dumps is the reference one where both exist
    assert exp["tolerance"]["classical_vs_pinned"] == 1e-6 and "classical" in exp["_source"]
    for run, row in exp["runs"].items():
        assert row["S_vib_classical_ours"] < row["S_vib_quantum_reference"], run
    for phase, value in LPS_SVIB_CLASSICAL_300K.items():
        assert exp["runs"][f"{phase}_300K"]["S_vib_classical_ours"] == pytest.approx(
            value, abs=1e-9), phase


def _linked_or_skip(md_run, config_path):
    """Skip unless the run's files are linked, looked for in the md/ tree run_svib
    reads for that config: md/ resolved the same way ($ENTROVAMP_MD first, else the
    nearest md/ above the config), so the check and the run cannot disagree."""
    from entrovamp.data import read_md_run
    from entrovamp.data.md_runs import MdRunMissingLink

    try:
        return read_md_run(md_run, start=config_path).paths()
    except MdRunMissingLink as exc:
        pytest.skip(f"{md_run}: the run's files are not linked (python "
                    f"md/link_results.py): {exc}")


def test_the_link_check_looks_where_run_svib_looks(tmp_path, monkeypatch):
    """Bare clone: with $ENTROVAMP_MD naming an md/ tree whose files are not linked,
    the slow tests' check skips on THAT tree (run_svib would read it), not on the
    repository's own md/."""
    res = tmp_path / "md" / "li3ps4" / "results"
    res.mkdir(parents=True)
    run = yaml.safe_load((MD_ROOT / "li3ps4" / "results" / "manifest.yaml").read_text())
    run["runs"] = [r for r in run["runs"] if r["name"] == "gamma_300K"]
    (res / "manifest.yaml").write_text(yaml.safe_dump(run))
    monkeypatch.setenv("ENTROVAMP_MD", str(tmp_path / "md"))
    with pytest.raises(pytest.skip.Exception, match=str(res)):
        _linked_or_skip("li3ps4/gamma_300K", EXP / "configs" / "svib_gamma_300K.yaml")


@pytest.mark.slow
@pytest.mark.parametrize("run", SVIB_RUNS)
def test_the_nine_svib_configs_reproduce_the_reference_values_from_the_dumps(run):
    """Needs the chain's four chunks (~23 GB) linked under md/li3ps4/results/ (python
    md/link_results.py); marked slow: about ten minutes and under 1 GB per chain,
    streamed. Runs the config exactly as `entrovamp svib -c` does (the sibling
    system.yaml as spec, md/ found above the config). The bare-clone counterparts are
    test_each_svib_config_states_the_reference_recipe_and_names_its_md_run,
    test_the_manifest_cut_gives_the_frames_the_reference_used and
    test_lps_svib_json_is_internally_consistent."""
    from entrovamp.svib import run_svib

    path = EXP / "configs" / f"svib_{run}.yaml"
    _linked_or_skip(f"li3ps4/{run}", path)
    report = run_svib(_svib_cfg(run), spec=SPEC, config_path=path)
    want = SVIB_EXPECTED["runs"][run]
    assert report["md_run"] == f"li3ps4/{run}" and report["n_chunks"] == 4
    assert report["n_frames"] == want["n_frames"]
    assert report["n_frames_used"] == want["n_frames_used"]
    assert report["frame_window"] == [want["n_frames"] - want["n_frames_used"],
                                      want["n_frames"]]
    assert report["n_segments"] == want["n_segments"]
    assert report["kind"] == "classical" and report["dos_modes"] == pytest.approx(3.0)
    q = report["quantum"]["S_J_per_mol_K_of_dos"]
    assert abs(q - want["S_vib_quantum_reference"]) <= SVIB_EXPECTED["tolerance"][
        "quantum_vs_reference"], (run, q, want["S_vib_quantum_reference"])
    c = report["classical"]["S_J_per_mol_K_of_dos"]
    assert report["S_J_per_mol_K_of_dos"] == c
    assert abs(c - want["S_vib_classical_ours"]) <= SVIB_EXPECTED["tolerance"][
        "classical_vs_pinned"], (run, c, want["S_vib_classical_ours"])


def _page_section(page: Path, heading: str) -> str:
    """One ``## `` section of a reference page, up to the next one."""
    return page.read_text().split(heading + "\n", 1)[1].split("\n## ", 1)[0]


def test_both_readmes_state_both_recipes_and_that_they_differ_on_purpose():
    """The two systems' S_vib recipes differ by decision (2026-11-14); each experiment's
    reference page says so in its recipe section, names the other's recipe and points at
    the other page; each README points at its page's section."""
    lps = _page_section(DOC_PAGE, "## The S_vib recipes of Li₃PS₄ and AgI")
    agi = _page_section(REPO / "docs" / "experiments" / "entropy_agi.md",
                        "## The S_vib recipes of AgI and Li₃PS₄")
    assert "AgI uses a different $S_{\\rm vib}$ recipe, on purpose" in lps
    assert "docs/experiments/entropy_agi.md" in lps
    assert "Li₃PS₄ uses a different $S_{\\rm vib}$ recipe, on purpose" in agi
    assert "docs/experiments/entropy_lps.md" in agi
    assert '"The S_vib recipes of Li₃PS₄ and AgI"' in " ".join(
        (EXP / "README.md").read_text().split())
    assert '"The S_vib recipes of AgI and Li₃PS₄"' in " ".join(
        (REPO / "experiments" / "entropy_agi" / "README.md").read_text().split())
    for text in (lps.lower(), agi.lower()):
        for token in ("2048-frame", "1e-12 ev", "exact", "one hann window", "trapezoid"):
            assert token in text, token
    # the reproduction each README quotes is the slow test's own tolerance
    import re

    tol = SVIB_EXPECTED["tolerance"]["quantum_vs_reference"]
    for name, text in (("entropy_lps page", lps), ("entropy_agi page", agi)):
        quoted = re.findall(r"better than\s+([0-9.]+e-?[0-9]+)\s+J/\(K mol\)", text)
        assert quoted and all(float(q) == tol for q in quoted), (name, quoted, tol)


def _strings(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, str):
        yield x


@pytest.mark.parametrize("path", sorted((EXP / "expected").glob("*.json")),
                         ids=lambda p: p.name)
def test_no_expected_file_holds_a_machine_path(path):
    """Paths into the reference trees are stored relative to the roots of the
    machine-local sources.yaml; no string is absolute or names a home or scratch tree."""
    bad = [s for s in _strings(json.loads(path.read_text()))
           if s.startswith("/") or "/home/" in s or "/scratch/" in s]
    assert not bad, bad[:3]
