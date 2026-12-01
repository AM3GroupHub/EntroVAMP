"""figures/si/tab_es*: the paper's two SI tables on enhanced sampling.

The settings table (``tab:es``: the runs of AgI biasing $h_\\alpha$, with the GNN encoder
and with the frozen MACE-MH-1 encoder) and the products table (``tab:es_products``: the
products of those runs, a row per encoder) are each a directory of ``figures/``:
``figdata/<dir>.json`` holds every cell of the table as ``{"value": ..., "source": ...}``,
and ``draw.py`` writes the LaTeX body ``out/<dir>/<dir>.tex``.

A cell's ``source`` reads ``transcribed: Supplemental_Material.tex <label>`` or, where a
test proves the cell from this repository's own computation,
``recomputed: experiments/es_agi/expected/<file> <key>``
(test_committed_recomputed_cells_equal_expected resolves each such key). The numbers are typed
below a second time, from the manuscript, on purpose -- a test that read them back from the
record would pass on any record -- and they do not change when a cell's source does.

``test_committed_each_table_writes_its_latex_body`` holds the generated body to the
manuscript's tabular, line for line (the float, caption and label are the manuscript's
and are not generated). The manuscript is not in this repository, so its lines are typed
here as well, from manuscript commit 2233421 (2026-11-29).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"

#: The only two forms a cell's source may take. The key is the record's dotted path.
SOURCE = re.compile(r"^(transcribed: Supplemental_Material\.tex (?P<label>tab:[a-z_]+)"
                    r"|recomputed: experiments/es_agi/expected/\S+\.json \S.*)$")

ENCODERS = ("gnn", "latent")
PRODUCTS = ("stacking_disordered", "beta", "gamma", "none")   # the manuscript's column order


def _paper():
    spec = importlib.util.spec_from_file_location("figures_common_paper_tab_es",
                                                  FIGURES / "common" / "paper.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # a dataclass looks its module up while it is built
    spec.loader.exec_module(mod)
    return mod


PAPER = _paper()


def _load(directory: str):
    """``figures/si/<directory>/draw.py`` as a module, without drawing anything."""
    spec = importlib.util.spec_from_file_location(f"figure_si_{directory}_test",
                                                  FIGURES / "si" / directory / "draw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(directory: str) -> dict:
    return json.loads((FIGURES / "si" / directory / "figdata" / f"{directory}.json").read_text())


def _cells(node, path=()):
    """Every cell of a record, as (path, cell): a cell is a dict carrying ``value``."""
    if isinstance(node, dict) and "value" in node:
        yield path, node
    elif isinstance(node, dict):
        for key, child in node.items():
            yield from _cells(child, path + (key,))


def _values(record: dict, label: str) -> dict[tuple, object]:
    """{path: value} over every cell, after checking each cell's shape and source."""
    out = {}
    for path, cell in _cells(record):
        assert set(cell) == {"value", "source"}, (path, cell)
        hit = SOURCE.match(cell["source"])
        assert hit, (path, cell["source"])
        assert hit.group("label") in (None, label), (path, cell["source"])
        out[path] = cell["value"]
    return out


# ---------------------------------------------------------------------------
# the settings table, tab:es
# ---------------------------------------------------------------------------

#: Every cell of tab:es, as the manuscript prints it.
TAB_ES = {
    ("all_runs", "potential"): "MACE-MH-1, MatPES r$^2$SCAN head",
    ("all_runs", "atoms"): 512,
    ("all_runs", "ensemble"): "NPT",
    ("all_runs", "pressure_bar"): 1,
    ("all_runs", "cell"): "flexible",
    ("all_runs", "temperature_K"): 380,
    ("all_runs", "timestep_fs"): 1,
    ("all_runs", "biased_cv"): "$h_\\alpha$",
    ("all_runs", "gaussian_height_eV"): 0.0327,
    ("all_runs", "deposition_interval_fs"): 25,
    ("all_runs", "bias_factor"): 100,
    ("all_runs", "floors", "alpha"): 1e-2,
    ("all_runs", "floors", "gamma"): 3e-3,
    ("all_runs", "floors", "beta"): 1e-4,
    ("gnn", "gaussian_width"): 0.0080,
    ("gnn", "runs"): 20,
    ("latent", "gaussian_width"): 0.0067,
    ("latent", "runs"): 32,
}


def test_committed_tab_es_cells():
    """Every cell of the settings table, and no other: the common settings (h_alpha
    biased, height 0.0327 eV, pace 25 fs, bias factor 100, floors 1e-2 / 3e-3 / 1e-4 for
    alpha / gamma / beta), and per encoder the Gaussian width (0.0080 / 0.0067 nats) and
    the number of 1 ns runs (20 / 32)."""
    record = _record("tab_es")
    assert record["label"] == "tab:es"
    assert record["encoders"] == list(ENCODERS)
    got = _values(record, "tab:es")
    assert got.keys() == TAB_ES.keys()
    for path, want in TAB_ES.items():
        assert got[path] == want and type(got[path]) is type(want), (path, got[path], want)
    # the floors in the order the manuscript lists them: alpha, gamma, beta
    assert list(record["all_runs"]["floors"]) == ["alpha", "gamma", "beta"]
    # the run counts are the censuses', not typed
    for encoder in ENCODERS:
        assert record[encoder]["runs"]["source"].startswith("recomputed: "), encoder


# ---------------------------------------------------------------------------
# the products table, tab:es_products
# ---------------------------------------------------------------------------

#: {encoder: counts in PRODUCTS order}
PRODUCTS_TABLE = {"gnn": (18, 1, 1, 0), "latent": (27, 3, 2, 0)}


#: The SI tables' encoder and product names -> the census records'.
TABLE_RECORD = {"gnn": "agi_es380.json", "latent": "agi_es380_latent.json"}
TABLE_CLASS = {"stacking_disordered": "sd", "beta": "beta", "gamma": "gamma", "none": "none"}
RECOMPUTED = re.compile(r"^recomputed: (?P<file>experiments/es_agi/\S+\.json) (?P<key>\S.*)$")


def _resolve(source: str):
    """The value a ``recomputed: <file> <dotted key>`` source names."""
    m = RECOMPUTED.match(source)
    assert m, source
    node = json.loads((REPO / m["file"]).read_text())
    for part in m["key"].split("."):
        node = node[part]
    return node


def test_committed_recomputed_cells_equal_expected():
    """The products table: EVERY cell is recomputed, its source names the census record of its
    encoder at products_by_cv.h_alpha.<class>, and the cell is that value exactly. The settings
    table: its recomputed cells are exactly the two run counts, each its record's
    runs_by_cv.h_alpha (20 and 32)."""
    cells = list(_cells(_record("tab_es_products")))
    assert len(cells) == 8
    for (_counts, encoder, cls), cell in cells:
        assert cell["source"] == (f"recomputed: experiments/es_agi/expected/"
                                  f"{TABLE_RECORD[encoder]} products_by_cv.h_alpha."
                                  f"{TABLE_CLASS[cls]}")
        got = _resolve(cell["source"])
        assert type(got) is int and got == cell["value"], (encoder, cls, got)
    recomputed = {path: (cell, _resolve(cell["source"]))
                  for path, cell in _cells(_record("tab_es"))
                  if cell["source"].startswith("recomputed: ")}
    assert sorted(recomputed) == [("gnn", "runs"), ("latent", "runs")]
    for (encoder, _runs), (cell, got) in recomputed.items():
        assert cell["source"] == (f"recomputed: experiments/es_agi/expected/"
                                  f"{TABLE_RECORD[encoder]} runs_by_cv.h_alpha")
        assert type(got) is int and got == cell["value"], (encoder, got)
    assert [cell["value"] for _p, (cell, _g) in sorted(recomputed.items())] == [20, 32]


def test_committed_products_cells():
    """Every count of the products table, in the manuscript's columns: stacking-disordered,
    beta, gamma, no conversion. GNN 18 / 1 / 1 / 0; frozen MACE-MH-1 27 / 3 / 2 / 0; every
    cell recomputed by its campaign's census."""
    record = _record("tab_es_products")
    assert record["label"] == "tab:es_products"
    assert record["rows"] == list(ENCODERS) and record["columns"] == list(PRODUCTS)
    got = _values(record, "tab:es_products")
    want = {("counts", row, col): n for row, ns in PRODUCTS_TABLE.items()
            for col, n in zip(PRODUCTS, ns)}
    assert got.keys() == want.keys()
    for path, n in want.items():
        assert got[path] == n and type(got[path]) is int, (path, got[path])
    files = {"gnn": "agi_es380.json", "latent": "agi_es380_latent.json"}
    for (_c, row, col), cell in _cells(record):
        assert cell["source"].startswith(
            f"recomputed: experiments/es_agi/expected/{files[row]} products_by_cv.h_alpha."), \
            (row, col)
    # the record's own key order is the manuscript's, so the body cannot reorder it
    assert list(record["counts"]) == list(ENCODERS)
    assert all(list(record["counts"][r]) == list(PRODUCTS) for r in ENCODERS)


def test_committed_row_sums_are_the_run_counts():
    """Each products row sums to its encoder's number of runs in the settings table: 20
    with the GNN encoder, 32 with the frozen MACE-MH-1 encoder. The two records are
    separate, so this ties them to each other."""
    es, counts = _record("tab_es"), _record("tab_es_products")["counts"]
    sums = tuple(sum(counts[row][c]["value"] for c in PRODUCTS) for row in ENCODERS)
    runs = tuple(es[row]["runs"]["value"] for row in ENCODERS)
    assert sums == runs == (20, 32)


def test_committed_the_latent_products_table_is_gone():
    """The paper has no separate products table for the frozen MACE-MH-1 encoder: its
    h_alpha row is the products table's second row, and the path-CV runs are in no table."""
    assert not (FIGURES / "si" / "tab_es_products_latent").exists()


# ---------------------------------------------------------------------------
# the LaTeX bodies
# ---------------------------------------------------------------------------

#: The manuscript's tabulars, line for line (the closing brace after \end{tabular} closes
#: the manuscript's \footnotesize group, which belongs to the float and is not generated).
BODY = {
    "tab_es": r"""
\begin{tabular}{@{}lcc@{}}
\toprule
\multicolumn{3}{@{}l}{\emph{All runs}} \\
Potential & \multicolumn{2}{l}{MACE-MH-1, MatPES r$^2$SCAN head} \\
Atoms & \multicolumn{2}{l}{512} \\
Ensemble & \multicolumn{2}{l}{$NPT$, 1~bar, flexible cell} \\
$T$, $\Delta t$ & \multicolumn{2}{l}{380~K, 1~fs} \\
Biased CV & \multicolumn{2}{l}{$h_\alpha$} \\
Gaussian height & \multicolumn{2}{l}{0.0327~eV $=k_BT$} \\
Deposition interval & \multicolumn{2}{l}{25~fs} \\
Bias factor & \multicolumn{2}{l}{100} \\
Floors $\epsilon_\phi$ & \multicolumn{2}{l}{$10^{-2}$ for $\alpha$, $3\times10^{-3}$ for $\gamma$, $10^{-4}$ for $\beta$} \\
\midrule
Encoder & \makebox[2.6cm]{GNN} & \makebox[2.6cm]{Frozen MACE-MH-1} \\
\midrule
Gaussian width (nats) & 0.0080 & 0.0067 \\
Runs of 1~ns & 20 & 32 \\
\bottomrule
\end{tabular}
""",
    "tab_es_products": r"""
\begin{tabular}{@{}lcccc@{}}
\toprule
Encoder & Stacking-disordered & $\beta$ & $\gamma$ & No conversion \\
\midrule
GNN & 18 & 1 & 1 & 0 \\
Frozen MACE-MH-1 & 27 & 3 & 2 & 0 \\
\bottomrule
\end{tabular}
""",
}


def test_committed_each_table_writes_its_latex_body(tmp_path):
    """draw(out) writes ``<dir>.tex``: comment lines naming the generator, then the
    manuscript's tabular line for line, with REFERENCE naming the label in
    Supplemental_Material.tex."""
    by_label = {a.label: a for a in PAPER.ARTIFACTS}
    for directory, body in BODY.items():
        mod = _load(directory)
        label = _record(directory)["label"]
        assert by_label[label].directory == f"si/{directory}"
        assert mod.REFERENCE == {f"{directory}.tex": f"Supplemental_Material.tex, {label}"}
        written = mod.draw(tmp_path / directory)
        assert [p.name for p in written] == [f"{directory}.tex"]
        lines = written[0].read_text().splitlines()
        head = [ln for ln in lines if ln.startswith("%")]
        assert head and lines[:len(head)] == head, "the comments come first"
        assert f"figures/si/{directory}/draw.py" in head[0] and label in head[0]
        assert lines[len(head):] == body.strip("\n").splitlines(), directory


def test_committed_a_cell_change_reaches_the_body(tmp_path, monkeypatch):
    """The body is drawn from the record, not typed in draw.py: a changed cell in a copy of
    each record moves the matching cell of its body, and only that one."""
    cases = (("tab_es", ("latent", "gaussian_width"), 0.0066,
              r"Gaussian width (nats) & 0.0080 & 0.0066 \\"),
             ("tab_es", ("latent", "runs"), 31, r"Runs of 1~ns & 20 & 31 \\"),
             ("tab_es_products", ("counts", "latent", "gamma"), 3,
              r"Frozen MACE-MH-1 & 27 & 3 & 3 & 0 \\"))
    for directory, path, value, line in cases:
        mod = _load(directory)
        record = _record(directory)
        node = record
        for key in path:
            node = node[key]
        node["value"] = value
        copy = tmp_path / f"{directory}.json"
        copy.write_text(json.dumps(record))
        monkeypatch.setattr(mod, "RECORD", copy)
        out = mod.draw(tmp_path / "out" / directory)[0].read_text().splitlines()
        want = BODY[directory].strip("\n").splitlines()
        head = [ln for ln in out if ln.startswith("%")]
        body = out[len(head):]
        assert len(body) == len(want), directory
        changed = [i for i, (a, b) in enumerate(zip(body, want)) if a != b]
        assert len(changed) == 1 and body[changed[0]] == line, (directory, changed)


def test_committed_a_count_must_be_a_non_negative_integer():
    """The run counts and product counts: a bool is an int in Python, and a negative count
    is no count."""
    mod = _load("tab_es")
    assert mod._count({"value": 20}) == "20"
    for bad in (True, False, -1, 2.0, "20"):
        with pytest.raises(TypeError):
            mod._count({"value": bad})
    products = _load("tab_es_products")
    record = _record("tab_es_products")
    record["counts"]["gnn"]["none"]["value"] = -1
    with pytest.raises(TypeError):
        products.counts(record)


def test_committed_a_table_refuses_a_record_of_another_layout():
    """A record of the earlier layouts (rows by biased CV; columns by CV) would print a
    well-formed table with the wrong numbers, so each draw.py checks the record's order."""
    products = _load("tab_es_products")
    record = _record("tab_es_products")
    record["rows"] = ["halpha", "path_beta", "path_gamma"]
    with pytest.raises(ValueError, match="not the table's"):
        products.counts(record)
    es = _load("tab_es")
    record = _record("tab_es")
    record["encoders"] = ["latent", "gnn"]
    with pytest.raises(ValueError, match="not the table's"):
        es.blocks(record)
