# Tests

This page holds how the test suite runs: what a bare clone runs, how skips are
registered, and which optional inputs turn more tests on.

```bash
pytest -m "not slow"          # a bare clone: no data, no download
pytest -rs                    # every skip, with its reason
pytest tests/test_figures.py  # the figures' contracts and numbers
```

Three tests of `tests/unit/test_data_loader.py` start worker processes whose socket
lives under `TMPDIR`; a `TMPDIR` path of 76 characters or more makes them fail with
`OSError: AF_UNIX path too long` (75 passes), so use a shorter `TMPDIR`.

## The layout

The top of `tests/` holds the eight test files a user runs first, to know that a clone
works and that the paper's records hold:

| file | checks |
| --- | --- |
| `tests/test_smoke.py` | the package imports |
| `tests/test_experiment_quickstart.py` | the quickstart, run on the bundled slice |
| `tests/test_tiny_data.py` | the bundled data of `data/tiny/` |
| `tests/test_reproduce.py` | every experiment's `run/reproduce.sh` |
| `tests/test_figures.py` | the figures' contract, the notebook and each figure's numbers |
| `tests/test_released_set.py` | the released enhanced-sampling files at their SHA-256 |
| `tests/test_licence.py` | the licences |
| `tests/test_package_invariants.py` | the repository's invariants: no machine path, no person's name |

Beside them are the helpers every test finds (`tests/conftest.py`, `tests/_es.py`,
`tests/_training_probe.py`) and the test data (`tests/fixtures/`, `tests/golden/`). Every other test
file is in the folder named for what it tests:

| folder | holds the tests of |
| --- | --- |
| `tests/unit/` | the package's modules, `src/entrovamp/` |
| `tests/experiments/` | the entropy experiments of `experiments/`, their `run/` steps, the scripts those steps call, the data fetch and link |
| `tests/es/` | the enhanced-sampling chain: `experiments/es_agi/`, its analysis, launch, models and release, and the environment recipe that builds its engine (`env/`) |
| `tests/figures/` | one figure or table of `figures/` |
| `tests/md/` | the MD folders of `md/` |
| `tests/repo/` | the documents held to the tree and the records, the skip registry, this layout |

```bash
pytest tests/test_*.py         # the top: a user's first check
pytest tests/unit              # one folder
pytest tests/es -m "not slow"  # one folder, without the long checks
```

`pytest.ini` puts `tests/` and each folder on the import path, so the helpers and the
test modules another test imports from are found by name from any folder; no two test
files share a basename, and a folder holds only `test_*.py` files (helpers live at the
top). `tests/repo/test_tests_layout.py` fails on a test file at the top that is not one
of the eight, or outside the folders, with where it belongs, and on a folder outside the
table or a file other than a test in a folder, with what to do. A basename used twice
fails at collection, with pytest's own "import file mismatch" message.

## Skips

No skip is silent: `tests/conftest.py` fails the run on any skip not registered in its
`ALLOWED_SKIPS` list, because a skipped test occupies a passing slot while checking
nothing.

No pass or skip count is given here: both depend on the commit, on which optional
inputs the machine has, and on nothing else worth pinning. What holds on every
machine:

* the suite FAILS on any skip not registered, with its reason, in
  `tests/conftest.py::ALLOWED_SKIPS`;
* so a bare clone (no data root, no links) goes
  green with registered skips only;
* `pytest -rs` lists every skip with that reason.

## More tests

* the data root (`ENTROVAMP_DATA`, `docs/data.md`): the tests that read trajectories,
  checkpoints or datasets under it;
* `md/<system>/results/` links and `md/<system>/cache/` (`md/README.md`): the checks of
  the linked trajectories and their caches, and the recomputations from the dumps;
* run folders linked under `checkpoints/<system>/` (`checkpoints/README.md`): the
  recomputations from those runs;
* a GPU: the `test_gpu*` equivalence checks.

Each reason in `tests/conftest.py` names what the test needs and the bare-clone test that
checks the same thing. `tests/repo/test_skip_registry.py` fails when an entry matches no test.

No absolute path appears in the package, or in any script, config, system definition or
run script under `experiments/`, or in `figures/*/draw.py`, `figures/common/*.py` and
`figures/paper_figures.ipynb`: `tests/test_package_invariants.py` walks all of them. It
reads the names no committed file may carry from the git-ignored `tests/private_names.txt`
(one per line); without that file the name check is a registered skip.

**No skip needs PLUMED.** The environment carries it, and nothing is registered for it.
With the data root or `ENTROVAMP_PLUMED` set, the `plumed driver` tests need a `plumed`
binary (`$ENTROVAMP_PLUMED`, else the one on `PATH` or beside the interpreter), and FAIL
rather than skip without one.
