# md/ -- the molecular dynamics behind the paper

EntroVAMP loads MD trajectories but does not run MD. Per system, this folder holds the
inputs that made the paper's trajectories (`code/`) and a manifest of the runs the
analysis reads (`results/`). The trajectories are not released; the inputs regenerate
equivalent runs.

## Systems

| system | item | runs | README |
| --- | --- | --- | --- |
| `agi` | AgI, three phases, 400 K, NVT, 2 ns (the AgI entropies) | 3 | [agi/README.md](agi/README.md) |
| `li3ps4` | Li3PS4, three polymorphs, 300-1000 K, NPT, 5 ns (the Li3PS4 entropies) | 75 (123 in `code/runs.csv`) | [li3ps4/README.md](li3ps4/README.md) |
| `es/agi` | AgI, 380 K: unbiased training runs and metadynamics | 95 | [es/agi/README.md](es/agi/README.md) |

Each system folder holds a `README.md` (runs, files, usage, protocol), `code/` (decks,
starting structures, launch scripts) and `results/manifest.yaml`.

## Files

| file | contents |
| --- | --- |
| `manifest.py` | loads and validates a manifest; `--check` reads the linked files |
| `link_results.py` | makes the links under `<system>/results/` from the map |
| `results_map.example.yaml` | an example of the machine-local map |
| `results_map.yaml` | the map for this machine (git-ignored; you write it) |

## Usage

On a machine that holds the runs (the trajectories are not released), link them; the
map and the links are machine-local and git-ignored, only the manifest is committed:

```sh
cp md/results_map.example.yaml md/results_map.yaml   # then edit each root
python md/link_results.py agi li3ps4 es/agi           # makes md/<system>/results/<file>
python md/manifest.py --check                        # reads every linked file's header
```

A system with no data on your machine is left out of the map. Rerunning is safe.

## Data

The manifest fields, `--check`, how the analysis reads a run, the map of links, the
analysis caches, adding a run or a system, and the long records of each system:
[docs/md.md](../docs/md.md). Never commit a trajectory, a model file, a restart file, a
symlink, or any file over 1 MB under `md/`: `tests/md/test_md_folder.py` fails if one
appears. The rules for adding MD inputs: [.github/CONTRIBUTING.md](../.github/CONTRIBUTING.md).
