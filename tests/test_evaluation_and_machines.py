import numpy as np
import pandas as pd
import pytest

from agb_cobra.evaluation import agb_quartiles, fold_metrics, mae, mbe, metrics_by_group, rmse, summarise, to_latex
from agb_cobra.machines import PowerLawRegressor, make_allometric_machine, make_machines


def test_metric_definitions():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([2.0, 2.0, 2.0])
    assert rmse(y, p) == pytest.approx(np.sqrt(2 / 3))
    assert mae(y, p) == pytest.approx(2 / 3)
    # predicted minus observed: over-prediction is positive
    assert mbe(y, np.array([2.0, 3.0, 4.0])) == pytest.approx(1.0)
    assert mbe(y, np.array([0.0, 1.0, 2.0])) == pytest.approx(-1.0)


def test_summary_and_latex():
    folds = pd.concat([fold_metrics([1, 2, 3], {"cobra": [1, 2, 4], "power_law_DBH": [0, 0, 0]}, k) for k in range(2)])
    s = summarise(folds)
    assert set(s["model"]) == {"COBRA", "PL-DBH"}
    tex = to_latex(s)
    assert "\\pm" in tex and "\\textbf" in tex


def test_metrics_by_group_and_quartiles():
    y = np.arange(1, 101, dtype=float)
    q = agb_quartiles(y)
    assert list(q.categories) == ["Q1", "Q2", "Q3", "Q4"]
    g = metrics_by_group(y, y + 1, q, "quartile")
    assert len(g) == 4 and np.allclose(g["MBE"], 1.0)


@pytest.fixture
def trees():
    rng = np.random.RandomState(1)
    n = 300
    dbh = rng.uniform(2, 80, n)
    h = 1.3 + 0.5 * dbh**0.8 + rng.normal(0, 1, n)
    rho = rng.uniform(0.3, 0.9, n)
    agb = 0.06 * rho * dbh**2 * h * np.exp(rng.normal(0, 0.2, n))
    X = pd.DataFrame({"DBH_cm": dbh, "height_m": h, "wood_density": rho, "other": rng.normal(size=n)})
    return X, pd.Series(agb, name="AGB_kg")


@pytest.mark.parametrize("name", ["power_law_DBH", "power_law_H", "power_law_log_DBH", "power_law_log_H", "multiple_1", "multiple_2", "multiple_3"])
def test_allometric_machines_fit_and_predict(trees, name):
    X, y = trees
    m = make_allometric_machine(name).fit(X, y)
    p = m.predict(X)
    assert p.shape == (len(y),) and np.all(np.isfinite(p))


def test_multiple_3_is_the_compound_model(trees):
    X, y = trees
    m = make_allometric_machine("multiple_3").fit(X, y)
    # log1p(AGB) ~ a + b log1p(rho DBH^2 H): with the generating law above the fit is near-perfect
    assert rmse(np.log1p(y), np.log1p(m.predict(X))) < 0.3


def test_power_law_regressor_recovers_a_and_b():
    rng = np.random.RandomState(3)
    x = rng.uniform(1, 100, 500)
    y = 0.12 * x**2.4 + rng.normal(0, 5, 500)                 # additive error on the arithmetic scale
    m = PowerLawRegressor().fit(x.reshape(-1, 1), y)
    assert m.a_ == pytest.approx(0.12, rel=0.05) and m.b_ == pytest.approx(2.4, rel=0.01)
    assert np.all(m.predict(x.reshape(-1, 1)) > 0)            # a power law never predicts negative biomass


@pytest.mark.parametrize("name,column", [("power_law_DBH", "DBH_cm"), ("power_law_H", "height_m")])
def test_arithmetic_power_laws_are_power_laws(trees, name, column):
    X, y = trees
    m = make_allometric_machine(name).fit(X, y)
    model = m.named_steps["model"]
    assert isinstance(model, PowerLawRegressor)
    assert np.allclose(m.predict(X), model.a_ * X[column].to_numpy() ** model.b_)
    # non-linear least squares on AGB itself: no worse on that scale than the back-transformed log-log fit
    log_name = name.replace("power_law_", "power_law_log_")
    assert rmse(y, m.predict(X)) <= rmse(y, make_allometric_machine(log_name).fit(X, y).predict(X))


def test_make_machines_sets():
    assert len(make_machines("conventional")) == 7
    assert len(make_machines("ml")) == 6
    assert list(make_machines("combined")) == ["decision_tree", "random_forest", "bagging_regressor", "boosting_regressor", "lightgbm", "mlp",
                                               "power_law_DBH", "power_law_H", "power_law_log_DBH", "power_law_log_H",
                                               "multiple_1", "multiple_2", "multiple_3"]
    ml = make_machines("ml", random_state=7)
    for name, pipe in ml.items():                             # every model and target encoder is seeded
        assert pipe.named_steps["model"].random_state == 7, name
        encoders = [t for _, t, _ in pipe.named_steps["preprocessor"].transformers if hasattr(t, "target_type")]
        assert len(encoders) == 2 and all(e.random_state == 7 for e in encoders)
    preprocessors = [id(p.named_steps["preprocessor"]) for p in ml.values()]
    assert len(set(preprocessors)) == len(preprocessors)     # one encoder object per machine, never shared
