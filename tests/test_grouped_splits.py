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
        g_train, g_val, g_test = (set(groups.iloc[i]) for i in (train, val, test))
        assert not g_train & g_val and not g_train & g_test and not g_val & g_test   # no group in two parts
        assert len(train) + len(val) + len(test) == len(y)
        # the validation set is 10% of the remaining groups, rounded up (same rule as the test folds); its share of trees varies
        assert len(g_train) >= 1


def test_validation_groups_stop_once_ten_percent_is_reached():
    from agb_cobra.data.splits import grouped_validation_indices
    groups = np.repeat(np.arange(50), 20)                             # 50 groups of 20 trees
    mask = grouped_validation_indices(groups, 0.10, seed=(21, 0))
    assert mask.sum() == 100 and len(set(groups[mask])) == 5
    assert np.array_equal(mask, grouped_validation_indices(groups, 0.10, seed=(21, 0)))
    assert not np.array_equal(mask, grouped_validation_indices(groups, 0.10, seed=(21, 1)))
    two = grouped_validation_indices(np.array(["a"] * 5 + ["b"] * 5), 0.9, seed=(21, 0))
    assert 0 < two.sum() < 10                                         # one group always stays for training


def test_grouped_splits_are_reproducible_and_described(data):
    X, y = data
    a, b = make_grouped_splits(X, y, "site"), make_grouped_splits(X, y, "site")
    assert all(np.array_equal(p, q) for s, t in zip(a, b) for p, q in zip(s, t))
    other = make_grouped_splits(X, y, "site", random_state=22)        # another seed deals the sites into other folds
    assert any(not np.array_equal(s[2], t[2]) for s, t in zip(a, other))
    assert sorted(np.concatenate([s[2] for s in other])) == list(range(len(y)))
    table = describe_grouped_splits(X, make_grouped_splits(X, y, "database"), "database")
    assert sorted(table["held_out"]) == ["a", "b", "c", "d"] and table["test"].sum() == len(y)


def test_unknown_level_is_refused(data):
    X, y = data
    with pytest.raises(KeyError):
        make_grouped_splits(X, y, "country")
