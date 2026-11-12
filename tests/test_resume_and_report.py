"""An interrupted run continues where it stopped and gives the same numbers; the report builds."""
import numpy as np
import pandas as pd
import pytest

from agb_cobra import experiment
from agb_cobra.checkpoint import Checkpoint, fingerprint
from agb_cobra.data.splits import make_outer_splits
from agb_cobra.experiment import Variant, results_table, run_fold
from test_features_and_experiment import synthetic_trees

MACHINES = ["decision_tree", "power_law_DBH", "power_law_log_DBH", "multiple_3"]


def variants():
    return [Variant.from_config({"name": "cobra_combined", "machines": MACHINES, "machine_fractions": [0.2, 0.5],
                                 "epsilon": {"quantiles": [0.01, 0.05, 0.2], "refine": 3}}),
            Variant.from_config({"name": "delta_cobra", "machines": MACHINES, "machine_fractions": [0.2, 0.5],
                                 "epsilon": {"quantiles": [0.01, 0.05, 0.2], "refine": 3}, "dynamic": True})]


@pytest.fixture(scope="module")
def setup():
    X, y = synthetic_trees()
    split = make_outer_splits(y, n_bins=5)[0]
    reference = run_fold(0, split, X, y, variants(), verbose=False)
    return X, y, split, reference


def test_checkpointed_run_equals_plain_run_and_second_call_fits_nothing(setup, tmp_path, monkeypatch):
    X, y, split, ref = setup
    ckpt = Checkpoint(tmp_path / "c")
    first = run_fold(0, split, X, y, variants(), verbose=False, checkpoint=ckpt)
    pd.testing.assert_frame_equal(results_table(first), results_table(ref))
    monkeypatch.setattr(experiment, "make_machines", lambda *a, **k: pytest.fail("a machine was refitted"))
    again = run_fold(0, split, X, y, variants(), verbose=False, checkpoint=Checkpoint(tmp_path / "c"))
    pd.testing.assert_frame_equal(results_table(again), results_table(ref))
    assert again[0].best == ref[0].best


def test_crash_in_the_middle_then_resume_gives_identical_results(setup, tmp_path, monkeypatch):
    X, y, split, ref = setup
    calls = {"n": 0}
    original = experiment.ExtendedCobra.aggregate_alphas

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 5:                                   # the "laptop closed" moment, mid-tuning
            raise KeyboardInterrupt
        return original(self, *a, **k)

    monkeypatch.setattr(experiment.ExtendedCobra, "aggregate_alphas", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_fold(0, split, X, y, variants(), verbose=False, checkpoint=Checkpoint(tmp_path / "c"))
    monkeypatch.setattr(experiment.ExtendedCobra, "aggregate_alphas", original)
    files = sorted(p.name for p in (tmp_path / "c").iterdir())
    assert any(f.endswith(".partial.csv") for f in files) and not any(f.endswith(".tmp") for f in files)
    resumed = run_fold(0, split, X, y, variants(), verbose=False, checkpoint=Checkpoint(tmp_path / "c"))
    pd.testing.assert_frame_equal(results_table(resumed), results_table(ref))
    for a, b in zip(resumed, ref):
        assert a.best == b.best
        pd.testing.assert_frame_equal(a.tuning.reset_index(drop=True), b.tuning.reset_index(drop=True), check_dtype=False)
        assert all(np.allclose(a.predictions[k], b.predictions[k]) for k in b.predictions)


def test_checkpoints_of_a_different_run_are_refused(setup, tmp_path):
    X, y, split, _ = setup
    Checkpoint(tmp_path / "c", fingerprint({"a": 1}, y, [split], "v"))
    Checkpoint(tmp_path / "c", fingerprint({"a": 1}, y, [split], "v"))           # same run: fine
    with pytest.raises(RuntimeError, match="different run"):
        Checkpoint(tmp_path / "c", fingerprint({"a": 2}, y, [split], "v"))


def test_tuning_has_a_coarse_and_a_fine_pass(setup):
    t = setup[3][0].tuning
    assert set(t["stage"]) == {"coarse", "fine"}
    one_share = t[t["machine_fraction"] == 0.2]
    base = one_share[(one_share["stage"] == "coarse") & (one_share["candidate"] < 3)]
    assert len(base) == 3 * 3     # 3 quantiles x alphas [1, 2, 4] (1/2 -> 2, 5/6 and 1 -> 4, for M = 4); further quantiles may follow


def test_report_tables_and_figures_from_a_results_folder(setup, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from agb_cobra import report
    from agb_cobra.cli import write_outputs

    X, y, split, ref = setup
    out = tmp_path / "run"; out.mkdir()
    write_outputs(ref, variants(), out, {"dataset": "harvest", "variants": [{"name": "cobra_combined"}, {"name": "delta_cobra", "dynamic": True}]}, X)
    run = report.Run(out)
    table = report.results_table(run)
    assert list(table["group"].unique()) == ["Conventional allometric models", "Tree-based machine learning models", "Bayesian model averaging (BMA)", "COBRA variants"]
    assert len(table) == len(MACHINES) + 1 + 2          # machines, one BMA row, two COBRA variants
    assert list(report.cost_table(run)["model"])[-1] == "δ-COBRA" and not report.bma_weights(run).empty
    assert "Predict" in report.cost_table_latex(report.cost_table(run), "c", "l")
    tex = report.results_table_latex(table, "c", "tab:x")
    assert tex.count("\\textbf{") >= 4 and "$\\delta$-COBRA" in tex
    assert "delta" in report.selected_hyperparameters_latex(report.selected_hyperparameters([run]), "c", "l")
    assert not report.metrics_by_agb_class(run).empty
    h = report.selected_hyperparameters([run])
    assert set(h["alpha (k/M)"]) <= {"1/M", "2/M", "1"} and (h["M"] == len(MACHINES)).all()
    data = X.assign(AGB_kg=y)
    counts = report.sample_counts(data)
    assert set(counts["Variable"]) == {"DBH (cm)", "H (m)", "AGB (kg)"}                # the paper's abbreviations, with units
    assert (counts.groupby("Variable")["Number of trees"].sum() == len(data)).all()    # every tree is in exactly one class
    summary = report.experiment_summary([run])
    assert set(summary["Row"]) == {"COBRA variant", "BMA baseline", "Best underlying model"} and len(summary) == 6
    figures = (report.fig_sample_distribution(data), report.fig_sample_map(data), report.fig_model_comparison(run),
               report.fig_error_vs_size(run), report.fig_observed_vs_predicted(run), report.fig_observed_vs_predicted(run, log_axes=True),
               report.fig_tuning_curves(run), report.fig_bma_weights(run))
    for fig in figures:
        fig.savefig(tmp_path / "f.png")
    assert report.fig_rmse_by_quartile_over_epsilon(run, "delta_cobra") is None       # no checkpoints in this folder: nothing drawn
    empty = report.Run(out); empty.tuning = empty.tuning.iloc[0:0]
    assert report.fig_tuning_curves(empty) is None                                    # no record of the search: no empty axes
