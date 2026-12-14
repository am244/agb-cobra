"""The two speed-ups must not change a single number."""
import numpy as np
import pandas as pd
import pytest

from agb_cobra.cobra import aggregate, aggregate_alphas
from agb_cobra.data.splits import make_outer_splits
from agb_cobra.experiment import Variant, results_table, run_experiment
from test_data_preprocessing_and_experiment import synthetic_trees


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("epsilon", [1e-9, 0.05, 2.0, 40.0, 1e6])
def test_all_alphas_in_one_pass_equals_one_alpha_at_a_time(dynamic, epsilon):
    rng = np.random.default_rng(3)
    n_machines, n_l, n_test = 6, 400, 150
    y_l = np.exp(rng.normal(4, 1.5, n_l))
    dl_pred = y_l * np.exp(rng.normal(0, 0.4, (n_machines, n_l)))
    test_pred = np.exp(rng.normal(4, 1.5, n_test)) * np.exp(rng.normal(0, 0.4, (n_machines, n_test)))
    test_pred[:, 0] = 1e12                                    # a tree no D_l point is close to
    alphas = [1, 2, 3, 5, 6, 6]
    together = aggregate_alphas(test_pred, dl_pred, y_l, epsilon, alphas, dynamic=dynamic)
    assert list(together) == [1, 2, 3, 5, 6]
    for alpha in together:
        one = aggregate(test_pred, dl_pred, y_l, epsilon, alpha, dynamic=dynamic)
        assert np.array_equal(together[alpha], one)           # bit for bit, not "close"


def test_alpha_out_of_range_is_refused():
    with pytest.raises(ValueError):
        aggregate_alphas(np.ones((3, 2)), np.ones((3, 5)), np.ones(5), 1.0, [1, 4])


def test_repeats_in_parallel_equal_repeats_one_after_another():
    X, y = synthetic_trees()
    splits = make_outer_splits(y, n_bins=5)
    variants = [Variant.from_config({"name": "delta_cobra", "dynamic": True, "epsilon": {"quantiles": [0.01, 0.1], "refine": 2},
                                     "machines": ["decision_tree", "random_forest", "bagging_regressor", "lightgbm", "power_law_DBH", "multiple_3"]})]
    serial = run_experiment(X, y, splits, variants, verbose=False)
    parallel = run_experiment(X, y, splits, variants, verbose=False, parallel_folds=3)
    pd.testing.assert_frame_equal(results_table(parallel), results_table(serial), check_exact=True)
    for a, b in zip(parallel, serial):
        assert a.best == b.best and a.fold == b.fold
        for name in b.predictions:
            assert np.array_equal(a.predictions[name], b.predictions[name]), name
