"""The significance tests between methods over the folds of all seeds."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_rel

from agb_cobra.significance import corrected_resampled_ttest, significance_table, write_significance_tests


def test_without_the_correction_the_test_is_the_paired_t_test():
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 30), rng.normal(11, 2, 30)
    stat, p = corrected_resampled_ttest(a - b, 0.0)
    expected = ttest_rel(a, b)
    assert stat == pytest.approx(expected.statistic) and p == pytest.approx(expected.pvalue)


def test_the_correction_makes_the_test_more_conservative():
    d = np.random.default_rng(1).normal(0.5, 1.0, 100)
    stat, p = corrected_resampled_ttest(d, 1 / 9)
    plain_stat, plain_p = corrected_resampled_ttest(d, 0.0)
    assert stat == pytest.approx(d.mean() / np.sqrt((1 / 100 + 1 / 9) * d.var(ddof=1)))
    assert abs(stat) < abs(plain_stat) and p > plain_p


def _write_run(folder, seed, held_out=None, n_folds=4):
    """A made-up finished run: two underlying models, BMA and one COBRA variant."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in range(n_folds):
        for model, level in [("power_law_DBH", 100.0), ("random_forest", 60.0), ("bma", 55.0), ("cobra", 50.0)]:
            mae = level + rng.normal(0, 2)
            rows.append({"fold": fold, "model": model, "RMSE": 3 * mae, "MAE": mae, "MBE": -mae / 4, "variant": "delta_cobra"})
        np.savez(folder / f"predictions_delta_cobra_fold{fold}.npz", y_test=np.zeros(25))
    pd.DataFrame(rows).to_csv(folder / "fold_metrics.csv", index=False)
    (folder / "config_used.json").write_text(json.dumps({"held_out": held_out}))
    if held_out:
        pd.DataFrame({"fold": range(n_folds), "train": 70, "validation": 10, "test": 20}).to_csv(folder / "grouped_splits.csv", index=False)


def test_table_over_seeds_with_random_folds(tmp_path):
    for seed in (21, 22, 23):
        _write_run(tmp_path / f"seed_{seed}", seed)
    table = significance_table(tmp_path)
    assert len(table) == 6 * 3                                     # four methods: six pairs, three metrics
    row = table[(table.metric == "MAE") & (table.method_a == "PL-DBH") & (table.method_b == "δ-COBRA")].iloc[0]
    assert row["test_folds"] == 12 and row["J"] == 12 and row["seeds"] == 3
    assert row["test_over_train"] == pytest.approx(25 / 75)        # four folds of 25 trees
    assert row["mean_a"] > row["mean_b"] and row["significant"]
    assert write_significance_tests(tmp_path).exists()


def test_groups_held_out_in_turn_are_averaged_over_the_seeds(tmp_path):
    for seed in (21, 22, 23):
        _write_run(tmp_path / f"seed_{seed}", seed, held_out="database")
    table = significance_table(tmp_path)
    row = table[(table.metric == "MAE") & (table.method_a == "BMA") & (table.method_b == "δ-COBRA")].iloc[0]
    assert row["test_folds"] == 12 and row["J"] == 4 and row["test_over_train"] == 0.0
    metrics = pd.concat([pd.read_csv(tmp_path / f"seed_{s}" / "fold_metrics.csv") for s in (21, 22, 23)])
    mean = lambda model: metrics[metrics.model == model].groupby("fold")["MAE"].mean()
    assert row["p"] == pytest.approx(ttest_rel(mean("bma"), mean("cobra")).pvalue)


def test_a_single_run_is_tested_over_its_own_folds(tmp_path):
    _write_run(tmp_path, 21, held_out="site")
    table = significance_table(tmp_path)
    assert (table["seeds"] == 1).all() and (table["J"] == 4).all()
    assert table["test_over_train"].iloc[0] == pytest.approx(20 / 80)
