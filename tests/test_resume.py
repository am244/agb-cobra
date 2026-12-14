"""An interrupted run continues where it stopped and gives the same numbers."""
import numpy as np
import pandas as pd
import pytest

from agb_cobra import experiment
from agb_cobra.checkpoint import Checkpoint, fingerprint
from agb_cobra.data.splits import make_outer_splits
from agb_cobra.experiment import Variant, results_table, run_fold
from test_data_preprocessing_and_experiment import synthetic_trees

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
