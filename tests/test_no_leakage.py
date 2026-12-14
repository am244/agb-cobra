"""Nothing about the test trees reaches fitting or tuning.

Each test changes something that the pipeline must not look at and checks that everything
produced before the final scoring step is unchanged.
"""
import numpy as np
import pandas as pd
import pytest

from agb_cobra.checkpoint import Checkpoint
from agb_cobra.data.splits import make_outer_splits
from agb_cobra.experiment import Variant, run_fold
from test_data_preprocessing_and_experiment import synthetic_trees

MACHINES = ["decision_tree", "random_forest", "power_law_DBH", "power_law_log_DBH", "multiple_3"]


@pytest.fixture(scope="module")
def setup():
    X, y = synthetic_trees()
    split = make_outer_splits(y, n_bins=5)[0]
    variants = [Variant.from_config({"name": "delta", "machines": MACHINES, "alpha": ["2/M", 1], "dynamic": True,
                                    "epsilon": {"quantiles": [0.01, 0.1], "refine": 2}, "machine_fractions": [0.2, 0.5]})]
    reference = run_fold(0, split, X, y, variants, verbose=False)[0]
    return X, y, split, variants, reference


def test_test_labels_are_never_used(setup):
    """Replacing the AGB of every test tree changes no prediction and no chosen hyperparameter."""
    X, y, split, variants, ref = setup
    y2 = y.copy()
    y2.iloc[split[2]] = y2.iloc[split[2]] * 1000 + 7
    out = run_fold(0, split, X, y2, variants, verbose=False)[0]
    assert out.best == ref.best
    pd.testing.assert_frame_equal(out.tuning, ref.tuning)
    for name, pred in ref.predictions.items():
        assert np.array_equal(out.predictions[name], pred), name


def test_test_features_are_never_used_for_fitting_or_tuning(setup):
    """Scrambling the features of the test trees changes nothing learned or tuned."""
    X, y, split, variants, ref = setup
    X2 = X.copy()
    rows = X2.index[split[2]]
    X2.loc[rows, ["species", "genus", "family", "taxon_class", "growing_condition"]] = np.nan
    X2.loc[rows, "DBH_cm"] = X2.loc[rows, "DBH_cm"].to_numpy()[::-1]
    out = run_fold(0, split, X2, y, variants, verbose=False)[0]
    assert out.best == ref.best
    pd.testing.assert_frame_equal(out.tuning, ref.tuning)
    assert np.array_equal(out.dl_index, ref.dl_index)


def test_validation_labels_do_not_reach_the_tuning_machines(setup, tmp_path):
    """During tuning the machines never see validation AGB: their predictions are unchanged, only the scores change."""
    X, y, split, variants, ref = setup
    y2 = y.copy()
    y2.iloc[split[1]] = y2.iloc[split[1]] * 3
    run_fold(0, split, X, y, variants, verbose=False, checkpoint=Checkpoint(tmp_path / "a"))
    out = run_fold(0, split, X, y2, variants, verbose=False, checkpoint=Checkpoint(tmp_path / "b"))[0]
    saved = sorted(p.name for p in (tmp_path / "a").glob("machines_tune_*.npz"))
    assert saved                                              # the tuning-stage machines of every D_k share
    for name in saved:
        with np.load(tmp_path / "a" / name) as a, np.load(tmp_path / "b" / name) as b:
            assert np.array_equal(a["dl_pred"], b["dl_pred"]) and np.array_equal(a["eval_pred"], b["eval_pred"]), name
            assert np.array_equal(a["y_l"], b["y_l"])
    first = lambda t: t[(t["stage"] == "coarse") & (t["candidate"] == 0)]["MAE"].to_numpy()
    assert not np.allclose(first(out.tuning), first(ref.tuning))        # the same candidate scores differently


def test_a_prediction_does_not_depend_on_the_other_test_trees(setup):
    """Predicting half of the test set gives the same values as predicting all of it."""
    X, y, split, variants, ref = setup
    half = split[2][: len(split[2]) // 2]
    out = run_fold(0, (split[0], split[1], half), X, y, variants, verbose=False)[0]
    for name, pred in out.predictions.items():
        assert np.array_equal(pred, ref.predictions[name][: len(half)]), name


def test_partitions_are_disjoint(setup):
    _, _, split, _, ref = setup
    train, val, test = (set(a) for a in split)
    assert not (train & val or train & test or val & test)
    assert not set(ref.dl_index) & set(ref.y_test.index)
