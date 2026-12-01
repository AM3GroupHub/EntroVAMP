# checkpoints/

The run folders of this machine: one folder per model, trained here or linked from a run folder that exists elsewhere, per system. Everything here but this README is git-ignored: a run folder holds symlinks valid on one machine only, or multi-GB checkpoints.

## Layout

```
checkpoints/
  README.md                        this file (committed)
  <system>/                        agi, li3ps4, agi_es, ... (git-ignored)
    <run>/                         one run folder per model (entrovamp.runs)
      models/*.ckpt                the checkpoints
      training_config.yaml         the config the run was trained with
      train.log                    the training's log
      encode_cache/encode_*.npz    per-atom state probabilities
      diagnose/diagnosis.json      `entrovamp diagnose`: are the states usable?
      diagnose/diagnosis.log       the same report, for a person to read
      entropy/entropy_<El>.json    `entrovamp entropy`: the estimator ladder
```

A linked folder and a trained one have the same layout; the reports default into its `diagnose/` and `entropy/`.

## Usage

**Linked**, from a run folder that exists elsewhere (an `entrovamp train` checkpoint folder):

```sh
python scripts/link_run.py /path/to/<run> --root checkpoints/agi --encode-cache
```

**Trained**, by an experiment's `run/02_train.sh`, run from the repository root: `checkpoint_dir` is relative to the working directory, so the run lands in `checkpoints/<system>/<task_name>_K..._lag<lag>_seed<seed>_<timestamp>/`. The enhanced-sampling models, `agi_es/`, are linked by the experiment's own `run/01_fetch.sh`, and each export config names its model (`run:` and `checkpoint:`).

**From a retrained model to an entropy.** On the default route of `run/reproduce.sh` (`OWN_DATA=1`), `run/02_train.sh` records the checkpoint in `_reproduce/runs/` and `run/02_encode.sh` encodes it into the run folder's `encode_cache/`. `run/03_analyze.sh` and `run/04_diagnose.sh` then write `_reproduce/entropy_<name>.json` and `_reproduce/diagnose/` in the experiment folder. By hand, with an encode config that leaves `out_dir` out, `entropy/` and `diagnose/` appear in the run folder:

```sh
RUN=$PWD/checkpoints/agi/<run>
entrovamp encode -c my_encode.yaml --set checkpoint=$RUN/models/<best>.ckpt
entrovamp entropy -c experiments/entropy_agi/configs/entropy_hcp.yaml \
    --set run_dir=$RUN/encode_cache --set traj_file=<positions npz> --set out=null
```

`out=null` keeps the report in the run folder's `entropy/`, not over the table's committed one. The positions npz, as an absolute path, is the one `run/02_encode.sh` writes to `_reproduce/traj/` (or `run/03_analyze.sh` to `_traj/`). `experiments/quickstart/run/` runs the same steps.

## Documentation

Folder names, the enhanced-sampling models one by one, the train configs' `checkpoint_dir` and how a config names a run folder: [docs/data.md](../docs/data.md), "Run folders".
