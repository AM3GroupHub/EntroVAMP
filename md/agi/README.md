# agi: AgI at 400 K, three phases

Three runs of 2 ns NVT at 400 K, one per phase, each from a frame of 200 ps NPT. They underlie
the AgI values of Fig. 2 and Table S8 and the mean squared displacement of Fig. S1; Table S2
lists their settings.

Analysis: `experiments/entropy_agi/`. Records: `docs/md.md`, "AgI 400 K".

## Runs

| run | phase | file (under `results/`) | atoms | NVT start: NPT step | volume (Å$^3$) |
| --- | --- | --- | --- | --- | --- |
| `alpha_400K` | alpha, superionic | `alpha-AgI-NVT-400K.dump` | 512 | 72930 | 17946.367 |
| `hcp_400K` | beta, hexagonal | `hcp-AgI-NVT-400K.dump` | 432 | 147290 | 15533.547 |
| `cubic_400K` | gamma, cubic | `cubic-AgI-NVT-400K.dump` | 512 | 195750 | 18347.677 |

## Files

| file | contents |
| --- | --- |
| `code/<phase>/NPT/`, `code/<phase>/NVT/` | each stage's LAMMPS deck and its start structure |
| `code/run_stage.sh`, `code/run_stage.pbs` | run one stage of one phase; its PBS wrapper |
| `code/select_equilibrium_frame.py` | picks the NVT start frame from an NPT run |
| `code/SHA256SUMS`, `code/.gitattributes` | checksums of the six structure files; keep their bytes |
| `results/manifest.yaml` | the three runs, 200001 frames each (hand-written) |

## Usage

From `md/agi/code`, with `LAMMPS_BIN` a LAMMPS with `pair_style mace`, `MODEL` the MACE-MH-1
export (`docs/md.md`, "The engine and the potential") and `RUNS` a new folder:

```sh
bash run_stage.sh alpha NPT $RUNS/alpha/NPT $MODEL
python select_equilibrium_frame.py $RUNS/alpha/NPT/SUPERCELL.dump \
    $RUNS/alpha/NPT/log.lammps --skip-frames 5000 --out $RUNS/alpha/selected.data
bash run_stage.sh alpha NVT $RUNS/alpha/NVT $MODEL $RUNS/alpha/selected.data
qsub -v PHASE,STAGE,RUNS,MODEL,LAMMPS_BIN[,SELECTED_DATA] run_stage.pbs   # the same, by PBS
```

## Protocol

Sources: [R] the paper's run record, [H] the dump headers, [SI] the paper (`docs/md.md`).

- Engine: LAMMPS 10 Sep 2025, ACEsuit fork `4d222cb`, Kokkos, one GPU, double precision. [R]
- Potential: MACE-MH-1 `matpes_r2scan`, float64 TorchScript, sha256 `0b4b235f…10774d9`. [SI; R]
- Time step 1 fs; type 1 = Ag, 2 = I; metal units. [decks; SI]
- NPT: 200 ps at 400 K and 1 bar, `npt temp 400 400 0.1 iso 1 1 1.0`. [decks; SI]
- NVT: 2 ns at 400 K, `nvt temp 400 400 0.1`, from the selected NPT frame. [decks; SI]
- Velocities: alpha Gaussian at 400 K, seed 8257; beta, gamma from their start files. [decks]
- Dump every 10 fs: `id type xu yu zu vx vy vz`. [decks; H]
- Not recorded: how the beta and gamma starts were made; whether the decks ran unedited; the
  model's mace-torch version (the rest: `docs/md.md`, "AgI 400 K").
