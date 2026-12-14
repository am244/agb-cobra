"""Imputation, encoders, seeding and the experiment loop on a small synthetic dataset."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from agb_cobra.config import BIOCLIM_COLS, set_global_seed
from agb_cobra.data.splits import make_outer_splits
from agb_cobra.experiment import Variant, results_table, run_experiment
from agb_cobra.data_preprocessing import FeatureImputer, normalise_taxon_names
from agb_cobra.machines import make_ml_machine


def synthetic_trees(n=600, seed=0):
    rng = np.random.RandomState(seed)
    taxa = [("pinus sylvestris", "Pinus", "Pinaceae", "pinopsida"), ("acacia mearnsii", "Acacia", "Fabaceae", "magnoliopsida"),
            ("ilex opaca", "Ilex", "Aquifoliaceae", "magnoliopsida")]
    pick = rng.choice(len(taxa), n, p=[0.5, 0.3, 0.2])
    dbh = rng.uniform(2, 80, n)
    h = 1.3 + 0.5 * dbh**0.8 + rng.uniform(0, 2, n)
    rho = rng.uniform(0.3, 0.9, n)
    X = pd.DataFrame({
        "study_reference": "s", "location": "l", "database": "d",
        "latitude": rng.uniform(-30, 60, n), "longitude": rng.uniform(-100, 140, n), "altitude_masl": rng.uniform(0, 2000, n),
        "species": [taxa[i][0] for i in pick], "genus": [taxa[i][1] for i in pick],
        "family": [taxa[i][2] for i in pick], "taxon_class": [taxa[i][3] for i in pick],
        "growing_condition": rng.choice(["Natural", "Plantation managed"], n),
        "height_m": h, "DBH_cm": dbh, "wood_density": rho,
        "ECO_NAME": rng.choice(["taiga", "savanna", "montane forest"], n), "BIOME": rng.choice([1.0, 4.0, 6.0], n),
    })
    for c in BIOCLIM_COLS:
        X[c] = rng.normal(size=n)
    missing = rng.rand(n) < 0.15                                   # trees with no taxonomy at all
    X.loc[missing, ["species", "genus", "family", "taxon_class"]] = np.nan
    X.loc[rng.rand(n) < 0.1, "growing_condition"] = np.nan
    lower = (rng.rand(n) < 0.5) & ~missing                         # the same genus in two capitalisations
    X.loc[lower, "genus"] = X.loc[lower, "genus"].str.lower()
    X["_missing_species"] = missing
    y = pd.Series(0.06 * rho * dbh**2 * h * np.exp(rng.normal(0, 0.2, n)), name="AGB_kg")
    return X, y


@pytest.fixture(scope="module")
def data():
    return synthetic_trees()


def test_capitalisation_is_removed(data):
    X, _ = data
    assert X["genus"].nunique() == 6                               # 3 genera, each in two capitalisations
    out = normalise_taxon_names(X)
    assert out["genus"].nunique() == 3 and out["family"].nunique() == 3
    assert out["genus"].isna().sum() == X["genus"].isna().sum()    # missing stays missing here


def test_imputer_is_fitted_on_training_data_only(data):
    X, _ = data
    train, test = X.iloc[:400], X.iloc[400:]
    imp = FeatureImputer().fit(train)
    assert imp.modal_species_ == "pinus sylvestris"
    out = imp.transform(test)
    assert not out[["species", "genus", "family", "taxon_class", "growing_condition"]].isna().any().any()
    was_missing = test["species"].isna()
    assert (out.loc[was_missing, "species"] == "pinus sylvestris").all()
    assert (out.loc[was_missing, "genus"] == "pinus").all()
    assert out["genus"].nunique() == 3


def test_imputer_fills_higher_taxa_from_the_training_lookup(data):
    X, _ = data
    imp = FeatureImputer().fit(X.iloc[:400])
    row = X.iloc[[401]].copy()
    row["species"], row[["genus", "family", "taxon_class"]] = "ilex opaca", np.nan
    out = imp.transform(row)
    assert out.iloc[0][["genus", "family"]].tolist() == ["ilex", "aquifoliaceae"]


def test_imputation_does_not_depend_on_the_batch(data):
    X, _ = data
    imp = FeatureImputer().fit(X.iloc[:400])
    test = X.iloc[400:]
    whole = imp.transform(test)
    one_by_one = pd.concat([imp.transform(test.iloc[[i]]) for i in range(len(test))])
    pd.testing.assert_frame_equal(whole, one_by_one)


def test_machine_predictions_do_not_depend_on_the_batch(data):
    X, y = data
    imp = FeatureImputer().fit(X.iloc[:400])
    train, test = imp.transform(X.iloc[:400]), imp.transform(X.iloc[400:450])
    m = make_ml_machine("decision_tree").fit(train, y.iloc[:400])
    one_by_one = np.array([m.predict(test.iloc[[i]])[0] for i in range(len(test))])
    assert np.allclose(m.predict(test), one_by_one)


def test_fitting_another_fold_leaves_a_fitted_encoder_untouched(data):
    """The encoder bug: a preprocessor shared between pipelines was refitted in place by later fits."""
    X, y = data
    Xi = FeatureImputer().fit(X).transform(X)
    spec = make_ml_machine("random_forest")
    fold_a = clone(spec).fit(Xi.iloc[:300], y.iloc[:300])
    before = fold_a.predict(Xi.iloc[500:]).copy()
    encoding_before = fold_a.named_steps["preprocessor"].transform(Xi.iloc[500:505])
    fold_b = clone(spec).fit(Xi.iloc[300:500], y.iloc[300:500] * 10)       # very different targets
    assert fold_a.named_steps["preprocessor"] is not fold_b.named_steps["preprocessor"]
    after = fold_a.named_steps["preprocessor"].transform(Xi.iloc[500:505])
    assert (encoding_before != after).nnz == 0 if hasattr(after, "nnz") else np.array_equal(encoding_before, after)
    assert np.array_equal(fold_a.predict(Xi.iloc[500:]), before)


def test_seeded_machines_are_reproducible_whatever_ran_before(data):
    X, y = data
    Xi = FeatureImputer().fit(X).transform(X)
    np.random.seed(1)
    a = make_ml_machine("random_forest").fit(Xi.iloc[:300], y.iloc[:300]).predict(Xi.iloc[300:])
    np.random.seed(999); np.random.rand(1000)                      # a different global state and history
    b = make_ml_machine("random_forest").fit(Xi.iloc[:300], y.iloc[:300]).predict(Xi.iloc[300:])
    assert np.array_equal(a, b)


def test_set_global_seed():
    set_global_seed(5); a = np.random.rand(3)
    set_global_seed(5); b = np.random.rand(3)
    assert np.array_equal(a, b)


def test_experiment_runs_and_is_reproducible(data):
    X, y = data
    splits = make_outer_splits(y, n_bins=5)
    variants = [
        Variant.from_config({"name": "conventional", "machines": ["power_law_DBH", "power_law_log_DBH", "multiple_3"], "epsilon": [5.0, 20.0], "alpha": ["1/M", 1]}),
        Variant.from_config({"name": "delta", "machines": ["decision_tree", "power_law_DBH", "power_law_log_DBH", "multiple_3"], "epsilon": [1.0], "alpha": ["3/M"], "dynamic": True}),
    ]
    first = results_table(run_experiment(X, y, splits, variants, folds=[0], verbose=False))
    second = results_table(run_experiment(X, y, splits, variants, folds=[0], verbose=False))
    pd.testing.assert_frame_equal(first, second)
    assert set(first["variant"]) == {"conventional", "delta"}
    # the machines are shared: a machine's test metrics are identical in both variants
    a = first[(first.variant == "conventional") & (first.model == "multiple_3")]["RMSE"].item()
    b = first[(first.variant == "delta") & (first.model == "multiple_3")]["RMSE"].item()
    assert a == b
    assert np.isfinite(first[["RMSE", "MAE", "MBE"]].to_numpy()).all()
