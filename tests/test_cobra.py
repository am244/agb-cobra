import numpy as np
import pandas as pd
import pytest
from pycobra.cobra import Cobra
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from agb_cobra.cobra import ExtendedCobra, aggregate, expand_epsilon


def brute_force(test_pred, dl_pred, y_l, eps, alpha):
    """The published rule, literally: keep D_l points on which at least alpha machines agree."""
    out = []
    for j in range(test_pred.shape[1]):
        kept = [y_l[i] for i in range(dl_pred.shape[1])
                if sum(abs(test_pred[m, j] - dl_pred[m, i]) <= eps for m in range(dl_pred.shape[0])) >= alpha]
        out.append(np.mean(kept) if kept else 0.0)
    return np.array(out)


@pytest.fixture
def toy():
    rng = np.random.RandomState(0)
    M, l, n = 4, 50, 7
    dl_pred = rng.normal(size=(M, l)) * 10
    test_pred = rng.normal(size=(M, n)) * 10
    y_l = rng.uniform(1, 100, size=l)
    return test_pred, dl_pred, y_l


@pytest.fixture
def fitted():
    """ExtendedCobra and plain pycobra Cobra on the same two fitted machines and the same D_l."""
    rng = np.random.RandomState(1)
    X = rng.uniform(0, 10, size=(300, 2))
    y = 3 * X[:, 0] + X[:, 1] ** 2 + rng.normal(0, 1, 300)
    X_k, y_k, X_l, y_l, X_new = X[:100], y[:100], X[100:250], y[100:250], X[250:]
    machines = {"tree": DecisionTreeRegressor(max_depth=4, random_state=0), "linear": LinearRegression()}
    ours = ExtendedCobra(machines, epsilon=2.0).fit(X_k, y_k, X_l, y_l)
    theirs = Cobra(epsilon=2.0).fit(X, y, default=False, X_k=X_k, X_l=X_l, y_k=y_k, y_l=y_l)
    for name, machine in ours.estimators_.items():
        theirs.load_machine(name, machine)
    theirs.load_machine_predictions()
    return ours, theirs, X_new


def test_is_a_pycobra_cobra():
    assert issubclass(ExtendedCobra, Cobra)


def test_agrees_with_pycobra_when_all_machines_must_agree(fitted):
    """With alpha = M, '== alpha' and '>= alpha' are the same rule."""
    ours, theirs, X_new = fitted
    assert np.allclose(ours.predict(X_new, alpha=2), theirs.predict(X_new, alpha=2))
    assert ours.pred(X_new[:1], alpha=2) == pytest.approx(theirs.pred(X_new[:1], alpha=2))


def test_overrides_pycobra_rule_below_unanimity(fitted):
    """With alpha < M pycobra keeps points with exactly alpha agreeing machines; we keep at least alpha."""
    ours, theirs, X_new = fitted
    want = brute_force(ours.predict_machines(X_new), ours.dl_pred, ours.y_l_, 2.0, 1)
    assert np.allclose(ours.predict(X_new, alpha=1), want)
    assert not np.allclose(ours.predict(X_new, alpha=1), theirs.predict(X_new, alpha=1))


@pytest.mark.parametrize("alpha", [1, 2, 4])
def test_aggregate_matches_brute_force(toy, alpha):
    test_pred, dl_pred, y_l = toy
    assert np.allclose(aggregate(test_pred, dl_pred, y_l, epsilon=3.0, alpha=alpha), brute_force(test_pred, dl_pred, y_l, 3.0, alpha))


def test_zero_when_nothing_selected(toy):
    test_pred, dl_pred, y_l = toy
    assert np.all(aggregate(test_pred, dl_pred, y_l, epsilon=1e-9, alpha=4) == 0)


def test_dynamic_widens_until_selection(toy):
    test_pred, dl_pred, y_l = toy
    pred, info = aggregate(test_pred, dl_pred, y_l, epsilon=1e-3, alpha=4, dynamic=True, return_info=True)
    assert np.all(pred != 0)
    assert (info["n_widenings"] > 0).all()
    for _, r in info.iterrows():      # the epsilon actually used follows the schedule 1.1^p then 2^q
        assert np.isclose(r["epsilon_used"], expand_epsilon(1e-3, int(r["n_widenings"])))


def test_expand_epsilon_schedule():
    assert np.isclose(expand_epsilon(1.0, 0), 1.0)
    assert np.isclose(expand_epsilon(1.0, 10), 1.1**10)
    assert np.isclose(expand_epsilon(1.0, 11), 1.1**10 * 2)
    assert np.isclose(expand_epsilon(1.0, 100), 1.1**10 * 2**90)
    assert expand_epsilon(1.0, 101) is None


def test_from_predictions_and_subset(toy):
    test_pred, dl_pred, y_l = toy
    c = ExtendedCobra.from_predictions(["a", "b", "c", "d"], dl_pred, y_l)
    sub = c.subset(["b", "d"])
    assert sub.n_machines == 2
    want = aggregate(test_pred[[1, 3]], dl_pred[[1, 3]], y_l, 2.0, 1)
    assert np.allclose(sub.aggregate(test_pred[[1, 3]], alpha=1, epsilon=2.0), want)


def test_prediction_does_not_depend_on_the_batch(fitted):
    ours, _, X_new = fitted
    whole = ours.predict(X_new, alpha=1)
    one_by_one = np.array([ours.pred(X_new[i:i + 1], alpha=1) for i in range(len(X_new))])
    assert np.allclose(whole, one_by_one)


def test_machines_are_cloned_not_shared():
    rng = np.random.RandomState(2)
    X, y = rng.normal(size=(60, 2)), rng.normal(size=60)
    machines = {"tree": DecisionTreeRegressor(random_state=0)}
    a = ExtendedCobra(machines, epsilon=1.0).fit(X[:20], y[:20], X[20:40], y[20:40])
    before = a.predict_machines(X[40:]).copy()
    ExtendedCobra(machines, epsilon=1.0).fit(X[20:40], y[20:40], X[:20], y[:20])   # a second fit of the same spec
    assert a.estimators_["tree"] is not machines["tree"]
    assert np.array_equal(a.predict_machines(X[40:]), before)
