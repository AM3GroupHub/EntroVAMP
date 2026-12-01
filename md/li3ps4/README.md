# li3ps4: Li3PS4, three polymorphs, 300-1000 K

NPT runs of 5 ns of the $\gamma$, $\beta$ and $\alpha$ polymorphs (512 atoms) at 29 temperatures,
behind the Li3PS4 entropies: Fig. 3, the MD runs of Fig. S3 and the MD settings of Table S2.

Analysis: `experiments/entropy_lps/`. Records: `docs/md.md`, "Li3PS4".

## Runs

| run set | runs | velocity seed | in `results/manifest.yaml` |
| --- | --- | --- | --- |
| main grid: 300-800 K every 25 K, 850-1000 K every 50 K | 75 | 42 | yes, as `<phase>_<T>K` |
| dense grid: 312.5, 337.5, 362.5, 387.5 K | 12 | 42 | no |
| alpha repeats: 300-400 K every 12.5 K | 36 | 43-46 | no |

`code/runs.csv` lists all 123. A main-grid run is four chunks of 1, 1.5, 1.5 and 1 ns.

## Files

| file | contents |
| --- | --- |
| `code/in.iso_exp`, `code/in.iso_extra` | the first piece of a run (main grid; dense grid and repeats) |
| `code/in.ext` | every later piece, from the previous end restart |
| `code/cells/<phase>_exp.data` | the starting cells, 192 Li + 64 P + 256 S |
| `code/runs.csv` | name, polymorph, temperature, seed and run set of the 123 runs |
| `results/manifest.yaml` | the 75 main-grid runs |

## Usage

```sh
C=<repository>/md/li3ps4/code                  # run from a run folder of your own
LMP="lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"
POT=R2_S10_150.model-mliap_lammps.pt          # not distributed (docs/md.md)
$LMP -in $C/in.iso_exp -var datafile $C/cells/alpha_exp.data -var mliapmodel $POT \
     -var temp 350.0 -var tag alpha_350K -var nprod 1000000
$LMP -in $C/in.ext -var restartfile alpha_350K_c1_end.restart -var mliapmodel $POT \
     -var temp 350.0 -var tag alpha_350K -var chunkid c2 -var endstep 2500000
python md/link_results.py li3ps4                                # the links
```

A piece writes `<tag>_<chunk>_traj.dump`, its end restart and rolling restarts every 50000 steps.

## Protocol

Sources: [M] software record, [R] run README, [L] chunk logs, [H] dump headers (`docs/md.md`).

- Engine: LAMMPS `a77385e`, KOKKOS CUDA, ML-IAP; torch 2.13.0, mace 0.3.16. [M; L]
- Potential: `R2_S10_150`, MACE-MH-1 fine-tuned; sha256 `90fccd69…4a09322`. [M; SI; the file]
- Cells: gamma Pmn2_1, beta Pnma, alpha Cmcm, from measured structures. [SI; R]
- Minimisation at 1 bar, then 200 ps NPT and 5 ns production at $T$, 1 fs. [decks; SI]
- NPT `temp T T 0.1 iso 1.0 1.0 1.0`; chain 3 and MTK, LAMMPS defaults. [decks]
- Dump every 6 steps: `id type xu yu zu vx vy vz`. [decks; H]
- Not recorded: the c2/c2b overlap rule at 350 K; the beta Li ordering; the driver and job
  scripts are not committed (the rest: `docs/md.md`, "Li3PS4").
