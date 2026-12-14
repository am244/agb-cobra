"""The common epsilon search: quantile grid from D_l, finer pass, config parsing."""
import numpy as np
import pytest

from agb_cobra.config import EPSILON_QUANTILES
from agb_cobra.epsilon_search import EpsilonGrid, prediction_differences, quantile_grid, quantile_level, refine_grid
from agb_cobra.experiment import Variant, alpha_counts


@pytest.fixture
def dl_pred():
    rng = np.random.default_rng(0)
    y = rng.lognormal(3, 1.5, 500)
    return np.stack([y * rng.normal(1, s, 500) for s in (0.05, 0.1, 0.3)])


def test_quantile_grid_is_increasing_positive_and_reproducible(dl_pred):
    g = quantile_grid(dl_pred)
    assert len(g) == len(EPSILON_QUANTILES) and np.all(g > 0) and np.all(np.diff(g) > 0)
    assert np.array_equal(g, quantile_grid(dl_pred))


def test_quantile_grid_follows_the_scale_of_the_predictions(dl_pred):
    """Multiplying every prediction by 1000 (kg -> g) multiplies the candidates by 1000: no unit is built in."""
    assert np.allclose(quantile_grid(dl_pred * 1000), quantile_grid(dl_pred) * 1000)


def test_quantile_level_inverts_the_grid(dl_pred):
    g = quantile_grid(dl_pred, [0.05])
    assert abs(quantile_level(dl_pred, g[0]) - 0.05) < 0.005
    assert prediction_differences(dl_pred).min() >= 0


def test_refine_grid_lies_strictly_between_the_neighbours():
    fine = refine_grid([1, 2, 4, 8], best=4, n_points=10)
    assert len(fine) >= 9 and fine.min() > 2 and fine.max() < 8
    assert refine_grid([1, 2, 4], best=1, n_points=4).max() < 2      # best at the edge: one-sided
    assert len(refine_grid([1.0], best=1.0)) == 0


def test_epsilon_grid_from_config(dl_pred):
    assert EpsilonGrid.from_config(None).kind == "quantiles"
    assert np.allclose(EpsilonGrid.from_config([1, 2.5]).resolve(dl_pred), [1, 2.5])
    assert np.allclose(EpsilonGrid.from_config({"min": 1, "max": 3, "n": 3}).resolve(dl_pred), [1, 2, 3])
    g = EpsilonGrid.from_config({"quantiles": [0.01, 0.1], "refine": 0})
    assert g.refine == 0 and len(g.resolve(dl_pred)) == 2
    with pytest.raises(ValueError):
        EpsilonGrid.from_config({"start": 1})


def test_alpha_candidates_in_the_papers_notation():
    spec = ["1/M", "2/M", "1/2", "5/6", "1"]                 # proportions of the machines, as in Biau et al. (2016)
    assert alpha_counts(spec, 12) == [1, 2, 6, 10, 12]
    assert alpha_counts(spec, 7) == [1, 2, 4, 6, 7]
    assert alpha_counts(["3/M", 1], 5) == [3, 5] and alpha_counts([0.5], 12) == [6]
    for bad in (["9/M"], [3], ["0"]):
        with pytest.raises(ValueError):
            alpha_counts(bad, 7)


def test_a_variant_needs_only_a_name_and_machines():
    v = Variant.from_config({"name": "x", "machines": "conventional"})
    assert len(v.machines) == 7 and v.alphas == [1, 2, 4, 6, 7] and v.epsilon.kind == "quantiles"
    assert list(v.machine_fractions) == [0.2] and v.dynamic is False


def test_the_grid_is_fixed_and_an_end_of_grid_selection_is_reported():
    """The candidates are exactly the configured quantiles; if the best one is at an end, the result says so."""
    from agb_cobra.data.splits import make_outer_splits
    from agb_cobra.experiment import Variant, run_fold
    from test_data_preprocessing_and_experiment import synthetic_trees

    X, y = synthetic_trees()
    split = make_outer_splits(y, n_bins=5)[0]
    machines = ["power_law_DBH", "power_law_log_DBH", "multiple_3"]
    low = Variant.from_config({"name": "c", "machines": machines, "alpha": [1], "epsilon": {"quantiles": [0.0005, 0.001], "refine": 0}})
    out = run_fold(0, split, X, y, [low], verbose=False)[0]
    assert out.tuning["candidate"].nunique() == 2 and out.best["epsilon_at_end_of_grid"]
    wide = Variant.from_config({"name": "c", "machines": machines, "alpha": [1], "epsilon": {"quantiles": [0.0005, 0.01, 0.1, 0.5, 0.999], "refine": 0}})
    out = run_fold(0, split, X, y, [wide], verbose=False)[0]
    assert out.tuning["candidate"].nunique() == 5 and not out.best["epsilon_at_end_of_grid"]
    assert set(out.test_counts) == {"test_trees_without_neighbour", "test_trees_with_widened_epsilon"}
    assert out.test_counts["test_trees_without_neighbour"] == int((out.predictions["cobra"] == 0).sum())
