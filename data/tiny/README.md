# data/tiny/

Toy data: it lets `pytest` and the quick start run on a bare clone, with no GPU, no pretrained
model and no download. **These are not scientific inputs**: for real use, analyse a trajectory of
1 ns or more, starting from `experiments/quickstart/README.md`.

## Files

| File | Contents |
| --- | --- |
| `hcp-AgI-400K-slice.dump` | 182 frames × 432 atoms, triclinic box, with velocities |
| `agi_hcp_400K/traj.npz` | positions, cells, atomic numbers, velocities, timesteps |
| `agi_hcp_400K/probs.npz` | `probs__Ag` (182, 216, 4), `probs__I` (182, 216, 1) |
| `es_agi_demo_run/` | 145 ps of one archived AgI metadynamics run, for the demo (its README) |

6.8 MB for the slice and its cache, 3.1 MB for the enhanced-sampling demo. The LAMMPS type map is
`{1: 47, 2: 53}`: type 1 is Ag.

## Usage

Paths in a config are relative to the data root, not the repository: `$ENTROVAMP_DATA`, then the
nearest `data_roots.yaml`, then this directory. So with no data root configured:

```yaml
run_dir: agi_hcp_400K              # correct
run_dir: data/tiny/agi_hcp_400K    # wrong: resolves to data/tiny/data/tiny/...
```

**Do not quote a number from it.** 182 frames is about 1.8 ps: a run at `m = 12` reports
`mm = 0.298` against a gate of `0.01` (`gated_out: true`). What the slice gives, for reference only:

```
S_pool 9.280   S_atom 2.862   S_loc 1.182   S_config 1.182 J/(K mol Ag)
```

The full trajectory gives 0.712 J/(K mol AgI) (`experiments/entropy_agi/expected/agi_entropy.json`).

## Provenance

The first 182 frames of `hcp-AgI-NVT-400K.dump` (a 4.9 GB MACE-MH-1 LAMMPS NVT run) and the
matching frames of its encode cache; `scripts/make_tiny_data.py` rebuilds them. The cache's
`traj_lengths` and the type map: `docs/data.md`, "In the repository and outside it".
