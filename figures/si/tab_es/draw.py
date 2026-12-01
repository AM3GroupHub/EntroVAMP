"""The enhanced-sampling settings table (tab:es): the runs of AgI biasing h_alpha, with both encoders."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]          # this directory is figures/<group>/<name>/
FIGDATA = HERE / "figdata"
OUT = FIGURES / "out" / HERE.relative_to(FIGURES)
sys.path.insert(0, str(FIGURES / "common"))

import markdown_table  # noqa: E402  (figures/common/, put on the path above)

#: The table's file -> the manuscript's.
REFERENCE = {"tab_es.tex": "Supplemental_Material.tex, tab:es"}

#: The record: every cell as {"value": ..., "source": ...}.
RECORD = FIGDATA / "tab_es.json"

#: The two encoders, in the manuscript's column order, with their column heads.
ENCODER_HEADS = {
    "gnn": r"\makebox[2.6cm]{GNN}",
    "latent": r"\makebox[2.6cm]{Frozen MACE-MH-1}",
}

#: The head of the block of settings common to all runs.
ALL_RUNS = "All runs"
#: The first cell of the encoder header row.
ENCODER = "Encoder"
#: The phases of the floors, in the order the manuscript lists them.
FLOOR_PHASES = (("alpha", r"\alpha"), ("gamma", r"\gamma"), ("beta", r"\beta"))

#: The decimals the manuscript prints for each rounded quantity; a computed cell is compared rounded to these.
DECIMALS = {
    "gaussian_height_eV": 4,
    "gaussian_width": 4,
}


def load(path: Path | None = None) -> dict:
    """The committed record (``RECORD`` unless another path is given)."""
    return json.loads(Path(path if path is not None else RECORD).read_text())


def _fixed(cell: dict, decimals: int) -> str:
    """A rounded cell as the manuscript prints it."""
    return f"{cell['value']:.{decimals}f}"


def _count(cell: dict) -> str:
    value = cell["value"]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise TypeError(f"a count must be a non-negative integer, got {value!r}")
    return str(value)


def _power_of_ten(value: float) -> str:
    """A floor as the manuscript writes it (10^{-2}, 3\\times10^{-3}); refuses any other value."""
    mantissa, exponent = (int(x) for x in f"{value:.0e}".split("e"))
    if float(f"{mantissa}e{exponent}") != value:
        raise ValueError(f"floor {value!r} is not one digit times a power of ten")
    power = f"10^{{{exponent}}}"
    return power if mantissa == 1 else rf"{mantissa}\times{power}"


def blocks(record: dict) -> dict:
    """Every cell of tab:es from ``record``, as the tabular prints it: ``all_runs``, the
    settings common to all runs as (name, text spanning the two encoder columns);
    ``encoders``, the encoder column heads; ``rows``, (name, a cell per encoder)."""
    encoders = record["encoders"]
    if list(encoders) != list(ENCODER_HEADS):
        raise ValueError(f"the record's encoders {encoders} are not the table's "
                         f"{list(ENCODER_HEADS)}")
    common = record["all_runs"]

    def per_encoder(key: str, fmt) -> list[str]:
        return [fmt(record[encoder][key]) for encoder in encoders]

    floors = ", ".join(
        f"${_power_of_ten(common['floors'][phase]['value'])}$ for ${tex}$"
        for phase, tex in FLOOR_PHASES)
    return {
        "all_runs": [
            ("Potential", common["potential"]["value"]),
            ("Atoms", _count(common["atoms"])),
            ("Ensemble", f"${common['ensemble']['value']}$, "
                         f"{common['pressure_bar']['value']:g}~bar, "
                         f"{common['cell']['value']} cell"),
            (r"$T$, $\Delta t$", f"{common['temperature_K']['value']:g}~K, "
                                 f"{common['timestep_fs']['value']:g}~fs"),
            ("Biased CV", common["biased_cv"]["value"]),
            ("Gaussian height",
             _fixed(common["gaussian_height_eV"], DECIMALS["gaussian_height_eV"])
             + "~eV $=k_BT$"),
            ("Deposition interval", f"{common['deposition_interval_fs']['value']:g}~fs"),
            ("Bias factor", _count(common["bias_factor"])),
            (r"Floors $\epsilon_\phi$", floors),
        ],
        "encoders": [ENCODER_HEADS[e] for e in encoders],
        "rows": [
            ("Gaussian width (nats)",
             per_encoder("gaussian_width", lambda c: _fixed(c, DECIMALS["gaussian_width"]))),
            (r"Runs of 1~ns", per_encoder("runs", _count)),
        ],
    }


def latex_body(record: dict) -> list[str]:
    """The tabular of tab:es, line by line, with every cell from ``record``."""
    b = blocks(record)

    def across(text: str) -> str:
        return rf"\multicolumn{{2}}{{l}}{{{text}}}"

    def row(name: str, cells: list[str]) -> str:
        return " & ".join([name, *cells]) + r" \\"

    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{ALL_RUNS}}}}} \\"]
    lines += [row(name, [across(text)]) for name, text in b["all_runs"]]
    lines += [r"\midrule", row(ENCODER, b["encoders"]), r"\midrule"]
    lines += [row(name, cells) for name, cells in b["rows"]]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines


def markdown(record: dict | None = None) -> str:
    """tab:es as GitHub-flavoured Markdown, with the heads and cells ``latex_body`` prints: the
    settings common to all runs, then the per-encoder rows; units are in the row names, as
    the tabular has them (``record``: the committed one unless given).

    Markdown only: the first table's second header cell ("Setting")."""
    b = blocks(load() if record is None else record)
    return "\n\n".join([
        markdown_table.table([rf"\emph{{{ALL_RUNS}}}", "Setting"], b["all_runs"]),
        markdown_table.table([ENCODER, *b["encoders"]],
                             [(name, *cells) for name, cells in b["rows"]]),
    ])


def write_tex(path: Path | None = None) -> Path:
    """tab:es as a LaTeX body -> ``path``: the tabular only; the manuscript owns float, caption and label."""
    lines = [
        "% tab:es -- generated by figures/si/tab_es/draw.py from figdata/tab_es.json, "
        "do not edit by hand.",
        "% Each cell's source is in that record; figdata/provenance.md says what they are.",
        *latex_body(load()),
    ]
    target = Path(path) if path is not None else OUT / "tab_es.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")
    return target


def draw(out: Path | None = None) -> list[Path]:
    """Write the table body into ``out`` (default ``figures/out/si/tab_es/``)."""
    return [write_tex((Path(out) if out is not None else OUT) / "tab_es.tex")]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
