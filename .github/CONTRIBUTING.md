# Contributing

Work on a branch of your own and open a pull request.

- Never commit MD trajectories, model weights or checkpoints. The one exception is the released
  set under `data/released/`, each file listed with its SHA-256 in its `manifest.json`.
- No absolute path of a machine, user name or person's name in a committed file.
- No file over 1 MB under `md/`.
- Do not change a number the paper reports without saying so in the pull request.
- Run the tests of the part you touched.

MD inputs (decks, starting structures, job scripts) go in `md/<system>/code/`; read `md/README.md`
and `docs/md.md` first. A system README keeps the headings Runs, Files, Usage, Protocol, in at
most 60 lines; in a manifest, `produced_by` is a role, never a person. Before you commit:

```sh
python md/manifest.py --check <system>
pytest tests/md tests/test_package_invariants.py
```
