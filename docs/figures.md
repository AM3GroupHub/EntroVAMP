# Figures

This page holds the detail behind `figures/README.md`, which lists every figure and table
drawn here and its folder.

## Layout

Each figure or table of the paper drawn here is one folder:

```
figures/fig4_agi_es/
  draw.py              draw(out): reads figdata/, draws, saves
  figdata/
    fig4_agi_es.npz    the arrays the page shows
    schematic.pdf      panel a, the manuscript's own file
    provenance.md      what the arrays are, which figure they draw, where they come from
```

`draw.py` has a one-line docstring naming the figure, `REFERENCE` naming the paper's file
it maps onto, and `draw(out)`. Main-text and Extended Data figures sit at the top, named by
the paper's numbering (`fig<N>_...`, `ed<N>_...`); Supplementary figures and tables sit
under `figures/si/`, named by their content and never by their S number. A folder
`figures/earlier/` would hold the earlier version of a current figure; there is none.

The arrays are committed: most are reduced from the authors' MD runs and models and are
not recomputed in this repository; the two enhanced-sampling tables are transcribed from
the manuscript, with their counts held by tests to `experiments/es_agi/expected/`. Each
`figdata/provenance.md` says which applies.

No `draw.py` reads a trajectory, a trained model, a data root or a config: a bare clone
redraws every figure. A `draw.py` may read a value that an experiment pins in its
`expected/*.json` instead of a copy of it, so that the number has one home (Fig. 2 and
Fig. S10 read `experiments/entropy_agi/expected/agi_entropy.json`);
`tests/experiments/test_experiment_contract.py` checks that figure code reads nothing else.
What a `draw.py` computes as it draws is cheap and deterministic: axis limits, the place of
letters and labels, and sums of the printed values.

`figures/common/paper.py` lists every figure and table of the manuscript in the paper's
order, with its number, its label, and the folder that draws it or the reason none does;
`figures/common/paperstyle.py` is the shared style. Fig. 1 is a schematic drawn by hand in
Figma, with no script, and Fig. 5 a schematic. The diagnostic figures of a trained model
are another thing, which `entrovamp diagnose` writes into its run folder.

`figures/reference/` holds the paper's own file of every figure, at the path its
`paper_file` names, so that a reader sees what each drawing should look like.
`figures/readme/framework.png` is the image of the top `README.md`: Fig. 1
(`figures/reference/Fig1.pdf`) rasterised 1800 px wide by poppler's `pdftoppm`.

## Drawing

```bash
python figures/fig4_agi_es/draw.py     # one figure, into figures/out/fig4_agi_es/
jupyter nbconvert --to notebook --execute --inplace figures/paper_figures.ipynb
```

`figures/out/` is git-ignored. The notebook `figures/paper_figures.ipynb` draws every folder
in the paper's order and shows each file it writes (PDF pages rasterised by pypdfium2; a
table's LaTeX body, then the table rendered as Markdown), with one markdown cell for each
artifact not drawn here. It is committed executed, one run of every cell in order, on a
clone with no data root and with Arial available; `git checkout --
figures/paper_figures.ipynb` restores it after a rerun.

Rasterised beside the paper's file under matplotlib 3.11.2, each drawn page differs in at
most 1.7 % of its pixels by more than 64 of 255, mostly where glyphs move by a pixel or two.

## Fonts and build

Every `draw.py` runs with the package's environment and matplotlib. Fig. 4 and Extended
Data Fig. 2 also need pypdf, from the `figures` extra (`pip install -e ".[figures]"`), to
place the manuscript's schematic under their page; without it they stop with one line
naming the extra. The extra also installs pypdfium2, which the notebook needs to show the
pages.

| type | figures |
| --- | --- |
| Arial | Figs. 2 and 4, Extended Data Figs. 1 and 2, Figs. S1 and S4 to S10 |
| Nimbus Sans | Fig. 3, Figs. S2, S3 and S11 to S16 |

Arial is not redistributable and is not shipped: set `ENTROVAMP_FIGURE_FONTS` to a folder
holding `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf`. Without it those
figures are drawn in DejaVu Sans, with the same numbers, and the first such figure of a run
prints one line on stderr. Nimbus Sans is used when installed (most Linux systems carry it
with Ghostscript's fonts), else Arial, else DejaVu Sans. Mathtext digits are set upright
(`\mathrm{...}`), as matplotlib 3.10 drew the published files; every `draw()` renders
inside `paperstyle.figure_style()`, which puts the rcParams back afterwards. A run that
prints `findfont: Font family ['cmex10'] not found` has a stale font cache: delete that
installation's `fontlist-*.json`.

## Tests

`pytest tests/test_figures.py` checks that every `draw.py` keeps the layout above, that
`common/paper.py` and the folders on disk name the same artifacts, that
`figures/README.md` has the row of each drawn one, that every figure has its file in
`reference/`, and that the notebook is committed as one clean run and runs top to bottom.
Each file of `tests/figures/` holds one figure or table to its numbers: the marks drawn,
the values the paper prints, and the sha256 of its committed arrays.

## Adding a figure

1. Make `figures/<dir>/` (main text, Extended Data: `fig<N>_<content>`, `ed<N>_<content>`)
   or `figures/si/<content>/` (Supplementary, no S number) with `draw.py` (one-line
   docstring, `REFERENCE` = {file it writes: its `paper_file`}, `draw(out)`) and
   `figdata/` (the arrays and a `provenance.md` of at most six lines). Each `figdata/`
   file stays under 5 MB (`MAX_FIGDATA_FILE`; a larger one needs its own entry, with its
   reason, in `FIGDATA_SIZE_EXCEPTIONS`).
2. In `common/paper.py`, set the artifact's `directory` and clear `why_not`; put the
   paper's file at `reference/<paper_file>`.
3. Add each `figdata/` file to `FIGDATA_ARTIFACTS` in
   `tests/experiments/test_experiment_contract.py`, and a
   `tests/figures/test_figure_<content>.py` for its numbers.
4. In the notebook, a heading ``### <name> (`<label>`)`` with the name and label exactly
   as `paper.py` has them, and a code cell calling `draw("<dir>")` and `show(files)`;
   rerun the notebook top to bottom and commit it executed.
5. Give it a `title` in `common/paper.py` (at most 45 characters, the caption's first
   words); its row in `figures/README.md` is the one `readme_rows` in
   `tests/test_figures.py` builds.
