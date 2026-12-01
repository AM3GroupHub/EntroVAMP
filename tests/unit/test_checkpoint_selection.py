"""The checkpoint loss-sign convention, encoded once.

Ground truth: the released joint checkpoint
data/released/checkpoints/enhanced_sampling/training/agi_joint_kag14_mh1_380/
best-epoch007-loss-6.8509.ckpt stores best_model_score = tensor(-6.8509), monitoring
val/loss. The callback template is 'best-epoch{epoch:03d}-loss{val/loss:.4f}', so
the characters after "loss" are the value WITH its sign. VAMP-2 losses are
negative, so the most negative one wins.
"""
import pytest

from entrovamp.train.checkpoints import parse_loss, pick_best


def test_filename_loss_is_negative():
    assert parse_loss("best-epoch045-loss-1.3602.ckpt") == pytest.approx(-1.3602)


def test_best_is_the_largest_magnitude(tmp_path):
    for name in ("best-epoch001-loss-1.2000.ckpt",
                 "best-epoch045-loss-1.3602.ckpt",
                 "best-epoch003-loss-0.9000.ckpt"):
        (tmp_path / name).touch()
    assert pick_best(tmp_path).name == "best-epoch045-loss-1.3602.ckpt"


def test_untagged_checkpoints_are_never_candidates(tmp_path):
    """last.ckpt and latest-epochNNN.ckpt carry no loss field."""
    (tmp_path / "last.ckpt").touch()
    (tmp_path / "latest-epoch049.ckpt").touch()
    (tmp_path / "best-epoch049-loss-1.0000.ckpt").touch()
    assert pick_best(tmp_path).name == "best-epoch049-loss-1.0000.ckpt"


def test_pick_best_errors_on_a_directory_with_no_tagged_checkpoint(tmp_path):
    (tmp_path / "last.ckpt").touch()
    with pytest.raises(FileNotFoundError, match="no loss-tagged"):
        pick_best(tmp_path)


def test_parse_loss_rejects_an_untagged_name():
    with pytest.raises(ValueError, match="no loss field"):
        parse_loss("last.ckpt")


def test_sorting_ascending_by_parsed_loss_would_pick_the_worst(tmp_path):
    """Guard against the classic inversion: 'smallest number in the name' is worst."""
    names = ["best-e1-loss-0.5000.ckpt", "best-e2-loss-1.9000.ckpt"]
    for n in names:
        (tmp_path / n).touch()
    best = pick_best(tmp_path)
    assert best.name == "best-e2-loss-1.9000.ckpt"
    naive = sorted(tmp_path.glob("*.ckpt"))[0]       # lexicographic = 0.5000
    assert naive.name != best.name


def test_a_positive_loss_parses_as_positive(tmp_path):
    """The sign belongs to the value, so an unsigned field is not negated.

    No production run has a positive VAMP-2 loss, but reading "loss-" as a
    separator would turn +0.5 into -0.5 and make the worst model look best.
    """
    assert parse_loss("best-epoch002-loss0.5000.ckpt") == pytest.approx(0.5)
    for name in ("best-epoch002-loss0.5000.ckpt", "best-epoch003-loss-0.2000.ckpt"):
        (tmp_path / name).touch()
    assert pick_best(tmp_path).name == "best-epoch003-loss-0.2000.ckpt"


@pytest.mark.parametrize("order", [("047", "048", "049"), ("049", "047", "048"),
                                   ("048", "049", "047")])
def test_a_tie_on_loss_goes_to_the_earliest_epoch_whatever_the_file_order(tmp_path,
                                                                           order):
    """The file name holds the loss to 4 decimals, so epochs can tie, and `min` over
    an unsorted glob chose between them by the filesystem's order. The rule is the
    research code's re-encode selector (max over sorted(glob), first maximum wins): the first tied name in
    sorted order, which for zero-padded epochs is the EARLIEST epoch among the lowest
    loss. It does NOT recover which
    tied file an old cache was encoded with: a gamma-Li3PS4 600 K campaign run was
    encoded with 049 of 048/049."""
    for ep in order:
        (tmp_path / f"best-epoch{ep}-loss-1.5961.ckpt").touch()
    (tmp_path / "best-epoch046-loss-1.5960.ckpt").touch()
    assert pick_best(tmp_path).name == "best-epoch047-loss-1.5961.ckpt"


def test_a_tie_without_epochs_goes_to_the_first_name(tmp_path):
    for name in ("b-loss-1.5000.ckpt", "a-loss-1.5000.ckpt", "c-loss-1.4000.ckpt"):
        (tmp_path / name).touch()
    assert pick_best(tmp_path).name == "a-loss-1.5000.ckpt"


@pytest.mark.parametrize("names,first", [
    # a name without an epoch used to win as epoch -1; sorted order puts it after
    (("best-epoch048-loss-1.5000.ckpt", "best-loss-1.5000.ckpt"),
     "best-epoch048-loss-1.5000.ckpt"),
    (("best-epoch048-loss-1.5000.ckpt", "renamed-loss-1.5000.ckpt"),
     "best-epoch048-loss-1.5000.ckpt"),
    (("best-epoch048-loss-1.5000.ckpt", "a-loss-1.5000.ckpt"), "a-loss-1.5000.ckpt"),
    # unpadded epochs: sorted name order, as the research selector, not the number
    (("best-epoch9-loss-1.5000.ckpt", "best-epoch10-loss-1.5000.ckpt"),
     "best-epoch10-loss-1.5000.ckpt"),
])
def test_a_tie_among_mixed_names_goes_to_the_first_in_sorted_name_order(tmp_path,
                                                                          names, first):
    """The research selector takes the first maximum over sorted(glob): the first tied file in sorted name order. For
    the training template's zero-padded epochs that IS the earliest epoch; for other
    names the rule is the name order, whatever epoch a name carries or lacks."""
    for name in names:
        (tmp_path / name).touch()
    assert pick_best(tmp_path).name == first


def test_the_training_runner_still_prefers_lightnings_best_model_path():
    """pick_best is the fallback only: the runner returns the callback's
    best_model_path when it has one, so no trained run's reported checkpoint moves."""
    import inspect

    from entrovamp.train import runner
    src = inspect.getsource(runner.run_training)
    assert "best_model_path" in src
    # the fallback reads the callback's folder (rank 0's, broadcast), else ckpt_dir
    assert "Path(best) if best else pick_best(trainer.checkpoint_callback.dirpath" in src
    assert "or ckpt_dir)" in src


def test_encode_still_requires_an_explicit_checkpoint():
    from entrovamp.encode import run_encode
    with pytest.raises(KeyError, match="checkpoint"):
        run_encode({"data": {"traj_npz": ["x.npz"]}})


def test_the_tied_candidates_are_named(tmp_path):
    from entrovamp.train.checkpoints import tied_best
    for name in ("best-epoch048-loss-1.9868.ckpt", "best-epoch049-loss-1.9868.ckpt",
                 "best-epoch046-loss-1.9867.ckpt"):
        (tmp_path / name).touch()
    assert [p.name for p in tied_best(tmp_path)] == [
        "best-epoch048-loss-1.9868.ckpt", "best-epoch049-loss-1.9868.ckpt"]
