# SPDX-License-Identifier: GPL-3.0-or-later
"""The numbers of the top README's Highlights and Reproduce sections, held to the records.

Each phrase is built from the committed record that holds its number and looked up in the
README (whitespace collapsed), so a record or a README that moves alone fails on a bare
clone:

* AgI: the transition entropies to alpha and the measured value,
  ``experiments/entropy_agi/expected/agi_entropy.json`` ``transitions``;
* Li3PS4: the paper's 29 temperatures and their range (printed by md/li3ps4/README.md), of
  ``figures/fig3_lps/figdata/fig3_lps.npz``; the crossing "595 ± 13 K", ``fig3_lps.npz``
  as ``tests/figures/test_figure_fig3_lps.py`` reads it; the measured "523–573 K", the
  band ``figures/common/lps_fig3.py`` draws;
* AgI enhanced sampling: the 20 GNN and 32 latent runs biasing h_alpha and their
  stacking-disordered first conversions, 18 of 20 and 27 of 32,
  ``experiments/es_agi/expected/agi_es380.json`` and ``agi_es380_latent.json``
  (``runs_by_cv.h_alpha``, ``products_by_cv.h_alpha``); the hours of one run, the header
  of the launch step ``experiments/es_agi/run/07_md.sh``;
* the figures: "25 of 32" (also "all 25 are drawn"), and every figure and table number
  the two sections print, by label, ``figures/common/paper.py``.

The top README no longer prints the zero of F_alpha - F_beta (875 K) and its lower
2-sigma edge (680 K), which ``tests/figures/`` holds to Fig. 3's figdata, nor the Li3PS4
experiment's grid (63 runs, 300 to 800 K, 126 points).

And the halving sentence of ``docs/experiments/entropy_agi.md``, "Per-atom versus per-AgI",
to which ``experiments/entropy_agi/README.md`` points: the per-AgI and per-atom alpha
values, ``agi_entropy.json`` ``phases.alpha``, and the 7 % band for a user's own retraining.

Bare mode: it reads the checkout only.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]


def _json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _paper():
    spec = importlib.util.spec_from_file_location(
        "figures_common_paper_readme", REPO / "figures" / "common" / "paper.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # a dataclass looks its module up while it is built
    spec.loader.exec_module(mod)
    return mod


def _fig3() -> dict:
    """Fig. 3's figdata, read as tests/figures/test_figure_fig3_lps.py reads it."""
    with np.load(REPO / "figures" / "fig3_lps" / "figdata" / "fig3_lps.npz") as z:
        return {k: z[k] for k in z.files}


def _measured_band() -> tuple[int, int]:
    """The measured gamma -> beta range that Fig. 3e draws as a pale band (lps_fig3.py)."""
    src = (REPO / "figures" / "common" / "lps_fig3.py").read_text()
    m = re.search(r'\(\((\d+), (\d+)\), "beta"', src)
    assert m, 'lps_fig3.py no longer draws the gamma -> beta band as ((lo, hi), "beta", ...)'
    return int(m.group(1)), int(m.group(2))


def _fig3_temperatures(f3: dict) -> list[float]:
    """Every temperature of Fig. 3's free energies: panel e and its inset."""
    return sorted({float(t) for k in ("e_T_gamma", "e_T_beta", "e_T_alpha", "inset_T")
                   for t in f3[k]})


def records() -> dict:
    """Every number the README's Highlights and Reproduce sections print, from its record."""
    agi = _json("experiments/entropy_agi/expected/agi_entropy.json")["transitions"]
    gnn = _json("experiments/es_agi/expected/agi_es380.json")
    latent = _json("experiments/es_agi/expected/agi_es380_latent.json")
    md_step = (REPO / "experiments" / "es_agi" / "run" / "07_md.sh").read_text()
    hours = float(re.search(r"1000000 biased steps ([0-9.]+) h", md_step).group(1))
    paper = _paper()
    f3 = _fig3()
    band = _measured_band()
    f3_temps = _fig3_temperatures(f3)
    names = {a.label: a.name for a in paper.ARTIFACTS}
    return {
        "beta": agi["hcp_to_alpha"]["delta_total"],
        "gamma": agi["cubic_to_alpha"]["delta_total"],
        "exp": agi["hcp_to_alpha"]["experiment"],
        "exp_unc": agi["hcp_to_alpha"]["experiment_uncertainty"],
        "hours": round(hours),
        "f3_n": len(f3_temps), "f3_tmin": int(f3_temps[0]), "f3_tmax": int(f3_temps[-1]),
        "cross": int(round(float(f3["cross_gamma_beta_K"]))),
        "cross_2s": float(f3["cross_gamma_beta_2sigma_K"]),
        "exp_lo": band[0], "exp_hi": band[1],
        "halpha": gnn["runs_by_cv"]["h_alpha"], "halpha_sd": gnn["products_by_cv"]["h_alpha"]["sd"],
        "latent": latent["runs_by_cv"]["h_alpha"],
        "latent_sd": latent["products_by_cv"]["h_alpha"]["sd"],
        "drawn": len(paper.drawn()), "artifacts": len(paper.ARTIFACTS),
        "names": names,
    }


def phrases(r: dict) -> list[str]:
    """The phrases the README must contain, built from the records."""
    n = r["names"]
    return [
        f"{r['beta']:.2f} J/(K mol atoms) from $\\beta$",
        f"{r['gamma']:.2f} from $\\gamma$",
        f"; {r['exp']:g} ± {r['exp_unc']:g} measured",
        f"at {r['cross']} ± {r['cross_2s']:.0f} K; {r['exp_lo']}–{r['exp_hi']} K measured "
        f"(Fig. 3, {n['tab:si_lps_ref']})",
        "stacking-disordered AgI, absent from training but seen in experiment, is the first "
        f"product in {r['halpha_sd']} of {r['halpha']} runs ({n['fig:agi_es']})",
        f"as encoder:** {r['latent_sd']} of {r['latent']} runs ({n['edfig:agi_es_latent']}, "
        f"Tables {n['tab:es'].split()[1]} and {n['tab:es_products'].split()[1]})",
        f"(Fig. 2, {n['tab:agi_entropy']})",
        f"| {n['tab:agi_entropy']}, AgI values of Fig. 2 |",
        f"| {n['fig:agi_es']}, {n['edfig:agi_sd_gallery_gnn']}, "
        f"Tables {n['tab:es'].split()[1]}–{n['tab:es_products'].split()[1]} |",
        f"| MD engine, GPU, {r['hours']} h per run |",
        f"no experiment regenerates Fig. 3's free energies, {n['tab:si_lps_ref']} or Figs. "
        f"{n['fig:si_lps_t0scan'].split()[1]}–{n['fig:si_lps_directsum'].split()[1]}",
        f"| {r['drawn']} of {r['artifacts']} figures and tables |",
        f"all {r['drawn']} are drawn from committed data",
    ]


def missing(text: str, wanted: list[str]) -> list[str]:
    flat = _flat(text)
    return [p for p in wanted if p not in flat]


def _readme() -> str:
    return (REPO / "README.md").read_text()


def test_committed_the_readme_prints_the_records_numbers():
    gone = missing(_readme(), phrases(records()))
    assert not gone, "a README number no longer matches its record:\n  " + "\n  ".join(gone)


def test_committed_a_moved_record_is_caught():
    """MUTATION: each record number moved by one, alone; every move must fail."""
    base = records()
    text = _readme()
    assert not missing(text, phrases(base))
    for key in ("latent", "latent_sd", "halpha", "halpha_sd", "hours",
                "drawn", "artifacts", "cross", "exp_lo", "exp_hi"):
        assert missing(text, phrases(dict(base, **{key: base[key] + 1}))), key
    for label in ("tab:agi_entropy", "tab:si_lps_ref", "tab:es", "tab:es_products",
                  "fig:si_lps_directsum", "fig:si_lps_t0scan", "fig:agi_es",
                  "edfig:agi_sd_gallery_gnn", "edfig:agi_es_latent"):
        renamed = dict(base, names=dict(base["names"], **{label: "Table S99"}))
        assert missing(text, phrases(renamed)), label
    assert missing(text, phrases(dict(base, cross_2s=base["cross_2s"] + 1.0))), "cross_2s"
    for key in ("beta", "gamma"):
        assert missing(text, phrases(dict(base, **{key: base[key] + 0.01}))), key


def test_committed_a_moved_readme_number_is_caught():
    """MUTATION: the README side; a changed number in the text fails."""
    text = _flat(_readme())
    want = phrases(records())
    for old, new in (("7.04 J/(K mol atoms)", "7.05 J/(K mol atoms)"),
                     ("7.40 from", "7.41 from"),
                     ("595 ± 13 K", "595 ± 14 K"),
                     ("; 523–573 K measured", "; 523–583 K measured"),
                     ("18 of 20 runs (Fig. 4)", "18 of 21 runs (Fig. 4)"),
                     ("18 of 20 runs (Fig. 4)", "18 of 20 runs (Fig. 5)"),
                     ("27 of 32 runs (", "26 of 32 runs ("),
                     ("(Extended Data Fig. 2,", "(Extended Data Fig. 3,"),
                     ("| 25 of 32 figures", "| 25 of 31 figures"),
                     ("all 25 are drawn", "all 24 are drawn"),
                     ("or Figs. S15–S16", "or Figs. S14–S16"),
                     ("(Fig. 2, Table S8)", "(Fig. 2, Table S9)"),
                     ("(Fig. 3, Table S9)", "(Fig. 3, Table S10)"),
                     ("Tables S6 and S7)", "Tables S6 and S8)"),
                     ("Extended Data Fig. 1, Tables", "Extended Data Fig. 2, Tables"),
                     ("GPU, 15 h per run", "GPU, 16 h per run")):
        assert old in text, old
        assert missing(text.replace(old, new), want), old


def agi_halving_phrases() -> list[str]:
    """What the entropy_agi page says of halving and of the band, from the records."""
    alpha = _json("experiments/entropy_agi/expected/agi_entropy.json")["phases"]["alpha"]
    per_agi, per_atom = alpha["S_config_per_AgI"], alpha["S_config_per_atom"]
    assert round(per_agi / 2, 3) == per_atom, (per_agi, per_atom)
    rel = 0.07              # a user's own retraining: within 7 % of the published S_config
    return [
        "Your $S_{\\rm config}$ is per mole of Ag (per AgI); the AgI entropy table "
        "(`tab:agi_entropy`) "
        "is per mole of atoms: halve it",
        f"(α: ${per_agi:.3f} \\to {per_atom:.3f}$)",
        f"within {100 * rel:g} % of the published value",
    ]


def _agi_readme() -> str:
    """The section of the entropy_agi page that holds the halving sentence."""
    page = (REPO / "docs" / "experiments" / "entropy_agi.md").read_text()
    return page.split("\n## Per-atom versus per-AgI\n", 1)[1].split("\n## ", 1)[0]


def test_committed_the_entropy_agi_readme_says_to_halve_with_the_records_numbers():
    readme = _flat((REPO / "experiments" / "entropy_agi" / "README.md").read_text())
    assert "halve it (`docs/experiments/entropy_agi.md`, \"Per-atom versus per-AgI\")" in readme
    gone = missing(_agi_readme(), agi_halving_phrases())
    assert not gone, "the halving sentence no longer matches its records:\n  " + "\n  ".join(gone)


def test_committed_a_moved_halving_number_is_caught():
    """MUTATION: each number of the halving sentence, moved alone on the page, fails."""
    text = _flat(_agi_readme())
    want = agi_halving_phrases()
    assert not missing(text, want)
    for old, new in (("9.916 \\to 4.958", "9.916 \\to 4.959"), ("(α: $9.916", "(α: $9.917"),
                     ("within 7 % of", "within 8 % of"), ("halve it", "double it")):
        assert old in text, old
        assert missing(text.replace(old, new), want), old


# The paper's Li3PS4 temperatures: md/li3ps4/README.md prints them (the top README no
# longer does), held to Fig. 3's figdata.

def lps_md_phrases(r: dict) -> list[str]:
    """What md/li3ps4/README.md says of the paper's temperatures, from the records."""
    return [f"Li3PS4, three polymorphs, {r['f3_tmin']}-{r['f3_tmax']} K",
            f"at {r['f3_n']} temperatures"]


def _lps_md() -> str:
    return (REPO / "md" / "li3ps4" / "README.md").read_text()


def test_committed_the_li3ps4_md_readme_prints_the_papers_temperatures():
    gone = missing(_lps_md(), lps_md_phrases(records()))
    assert not gone, gone


def test_committed_a_moved_li3ps4_temperature_is_caught():
    """MUTATION: the record side (the count and the range's ends) and the text side."""
    base = records()
    text = _flat(_lps_md())
    for key in ("f3_n", "f3_tmin", "f3_tmax"):
        assert missing(text, lps_md_phrases(dict(base, **{key: base[key] + 1}))), key
    want = lps_md_phrases(base)
    for old, new in (("29 temperatures", "28 temperatures"), ("300-1000 K", "300-1100 K")):
        assert old in text, old
        assert missing(text.replace(old, new), want), old


# md/README.md's Systems table: the runs of each manifest, the Li3PS4 campaign's runs.csv,
# and the Li3PS4 temperature range (Fig. 3's figdata).

MD_SYSTEMS = ("agi", "li3ps4", "es/agi")


def md_counts() -> dict:
    runs = {s: len(yaml.safe_load((REPO / "md" / s / "results" / "manifest.yaml")
                                  .read_text())["runs"]) for s in MD_SYSTEMS}
    lines = (REPO / "md" / "li3ps4" / "code" / "runs.csv").read_text().splitlines()
    runs["li3ps4_csv"] = sum(1 for ln in lines[1:] if ln.strip())
    return runs


def md_readme_phrases(c: dict, r: dict) -> list[str]:
    """The Systems table's run cells and the Li3PS4 range, from the records."""
    out = [f"| {c[s]} | [{s}/README.md]({s}/README.md) |" for s in MD_SYSTEMS if s != "li3ps4"]
    out.append(f"| {c['li3ps4']} ({c['li3ps4_csv']} in `code/runs.csv`) | "
               "[li3ps4/README.md](li3ps4/README.md) |")
    out.append(f"| Li3PS4, three polymorphs, {r['f3_tmin']}-{r['f3_tmax']} K, NPT")
    return out


def _md_readme() -> str:
    return _flat((REPO / "md" / "README.md").read_text())


def test_committed_the_md_readme_prints_the_run_counts():
    gone = missing(_md_readme(), md_readme_phrases(md_counts(), records()))
    assert not gone, gone


def test_committed_a_moved_md_run_count_is_caught():
    """MUTATION: each count moved by one in its record, and in the text."""
    base, r = md_counts(), records()
    text = _md_readme()
    for key in base:
        assert missing(text, md_readme_phrases(dict(base, **{key: base[key] + 1}), r)), key
    for key in ("f3_tmin", "f3_tmax"):
        assert missing(text, md_readme_phrases(base, dict(r, **{key: r[key] + 1}))), key
    want = md_readme_phrases(base, r)
    for old, new in (("| 95 |", "| 96 |"), ("| 75 (123", "| 74 (123"), ("(123 in", "(122 in"),
                     ("| 3 |", "| 4 |"), ("300-1000 K", "300-900 K")):
        assert old in text, old
        assert missing(text.replace(old, new), want), old
