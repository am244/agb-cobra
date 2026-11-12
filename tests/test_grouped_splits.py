"""Grouped splits: whole groups are held out, nothing is lost, and the definition of a site."""
import numpy as np
import pandas as pd
import pytest

from agb_cobra.config import GROUPED_SPLIT_LEVELS
from agb_cobra.data.splits import describe_grouped_splits, group_labels, make_grouped_splits, site_labels


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 1200
    X = pd.DataFrame({
        "latitude": rng.integers(-30, 60, n) + rng.choice([0.0, 0.04, 0.3, 0.52], n),
        "longitude": rng.integers(-120, 140, n) + rng.choice([0.0, 0.04, 0.3], n),
        "ECO_NAME": rng.choice([f"eco{i}" for i in range(25)], n),
        "BIOME": rng.choice([1.0, 4.0, 5.0, 8.0, 12.0], n),
        "database": rng.choice(["a", "b", "c", "d"], n),
    })
    y = pd.Series(np.exp(rng.normal(4, 1.5, n)), name="AGB_kg")
    return X, y


def test_site_is_coordinates_rounded_to_one_decimal():
    X = pd.DataFrame({"latitude": [10.04, 10.01, 10.06, -0.04, 0.04], "longitude": [5.0, 5.04, 5.0, 20.0, 20.0]})
    assert site_labels(X).tolist() == ["10.0,5.0", "10.0,5.0", "10.1,5.0", "0.0,20.0", "0.0,20.0"]


def test_trees_without_coordinates_are_refused():
    with pytest.raises(ValueError):
        site_labels(pd.DataFrame({"latitude": [1.0, np.nan], "longitude": [2.0, 3.0]}))


@pytest.mark.parametrize("level", sorted(GROUPED_SPLIT_LEVELS))
def test_no_group_on_both_sides_and_every_tree_tested_once(data, level):
    X, y = data
    groups = group_labels(X, level)
    splits = make_grouped_splits(X, y, level)
    expected = 10 if GROUPED_SPLIT_LEVELS[level][1] == "kfold" else groups.nunique()
    assert len(splits) == expected
    tested = np.concatenate([s[2] for s in splits])
    assert sorted(tested) == list(range(len(y)))                      # each tree is in exactly one test set
    for train, val, test in splits:
        held_out = set(groups.iloc[test])
        assert not held_out & set(groups.iloc[train])
        assert not held_out & set(groups.iloc[val])
        assert len(train) + len(val) + len(test) == len(y)
        assert not set(train) & set(val)
        assert abs(len(val) / (len(train) + len(val)) - 0.10) < 0.01   # validation drawn as in the random splits


def test_grouped_splits_are_reproducible_and_described(data):
    X, y = data
    a, b = make_grouped_splits(X, y, "site"), make_grouped_splits(X, y, "site")
    assert all(np.array_equal(p, q) for s, t in zip(a, b) for p, q in zip(s, t))
    table = describe_grouped_splits(X, make_grouped_splits(X, y, "database"), "database")
    assert sorted(table["held_out"]) == ["a", "b", "c", "d"] and table["test"].sum() == len(y)


def test_unknown_level_is_refused(data):
    X, y = data
    with pytest.raises(KeyError):
        make_grouped_splits(X, y, "country")
