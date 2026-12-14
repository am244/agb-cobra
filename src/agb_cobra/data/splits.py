"""Train / validation / test splits and the D_k / D_l split inside the training data.

Outer splits (paper, Cross-Validation and Supplementary Material S2): stratified 10-fold cross-validation. The data are divided
into ten disjoint folds; each fold is the test set once, so every tree is tested exactly once.
A stratified 10% validation set is then drawn from the remaining data (81 / 9 / 10 overall).
Strata are 30 AGB quantile bins and the seed is the project seed (``config.RANDOM_SEED``).

Grouped splits: whole groups of trees are held out as the test set.
Four levels, from the closest to the furthest from the training data:

    site       trees with the same coordinates after rounding to 0.1 degree; 10 grouped folds
    ecoregion  the ECO_NAME column; 10 grouped folds
               (for both, the groups are shuffled with the seed and dealt into the folds)
    biome      the BIOME column; each biome held out in turn
    database   the source database; each database held out in turn

In every grouped split the validation set is also made of whole groups: 10% of the remaining
groups, rounded up, drawn in a seeded random order. The
hyperparameters are therefore chosen on trees from groups that the machines have not seen, which
is the condition under which the test set is predicted.

Inner split: the training data given to COBRA is split into D_k (machines) and D_l
(aggregation) with a stratified split on 30 AGB quantile bins and the same seed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, StratifiedShuffleSplit, train_test_split

from ..config import (
    GROUPED_SPLIT_LEVELS,
    N_GROUP_FOLDS,
    N_OUTER_FOLDS,
    N_STRATA_INNER,
    N_STRATA_OUTER,
    RANDOM_SEED,
    SITE_COORD_DECIMALS,
    VALIDATION_FRACTION,
)

Split = Tuple[np.ndarray, np.ndarray, np.ndarray]  # positional indices: train, validation, test


def agb_strata(y: pd.Series, n_bins: int) -> pd.Series:
    """Quantile bin labels of y used for stratification."""
    return pd.qcut(y, q=n_bins, labels=False, duplicates="drop")


def make_outer_splits(y: pd.Series, n_folds: int = N_OUTER_FOLDS, val_size: float = VALIDATION_FRACTION,
                      n_bins: int = N_STRATA_OUTER, random_state: int = RANDOM_SEED) -> List[Split]:
    """Stratified k-fold cross-validation as (train, validation, test) positional indices.

    The test sets are the ``n_folds`` folds: they are disjoint and together hold every tree once.
    The validation set of a fold is a stratified ``val_size`` share of the other folds.
    """
    strata = agb_strata(y, n_bins)
    X_dummy = np.zeros((len(y), 1))
    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    splits: List[Split] = []
    for train_val_idx, test_idx in outer.split(X_dummy, strata):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
        tr, va = next(inner.split(X_dummy[train_val_idx], strata.iloc[train_val_idx]))
        train_idx, val_idx = train_val_idx[tr], train_val_idx[va]
        train_idx, val_idx, test_idx = (np.unique(a) for a in (train_idx, val_idx, test_idx))
        _check_split(train_idx, val_idx, test_idx)
        splits.append((train_idx, val_idx, test_idx))
    return splits


def site_labels(X: pd.DataFrame, decimals: int = SITE_COORD_DECIMALS) -> pd.Series:
    """Site of each tree: its latitude and longitude rounded to `decimals` places, as "lat,lon"."""
    lat = X["latitude"].astype(float).round(decimals) + 0.0      # + 0.0 turns -0.0 into 0.0
    lon = X["longitude"].astype(float).round(decimals) + 0.0
    if lat.isna().any() or lon.isna().any():
        raise ValueError("every tree needs coordinates to be assigned to a site")
    return lat.map(lambda v: f"{v:.{decimals}f}") + "," + lon.map(lambda v: f"{v:.{decimals}f}")


def group_labels(X: pd.DataFrame, level: str) -> pd.Series:
    """The group of each tree at one level of ``config.GROUPED_SPLIT_LEVELS``."""
    if level not in GROUPED_SPLIT_LEVELS:
        raise KeyError(f"unknown level {level!r}; choose one of {sorted(GROUPED_SPLIT_LEVELS)}")
    column, _ = GROUPED_SPLIT_LEVELS[level]
    groups = site_labels(X) if column is None else X[column]
    if groups.isna().any():
        raise ValueError(f"{int(groups.isna().sum())} trees have no {level}")
    return groups.astype(str)


def make_grouped_splits(X: pd.DataFrame, y: pd.Series, level: str, n_folds: int = N_GROUP_FOLDS,
                        val_size: float = VALIDATION_FRACTION, random_state: int = RANDOM_SEED) -> List[Split]:
    """(train, validation, test) positional indices in which each test set is made of whole groups.

    level : "site", "ecoregion" (``n_folds`` grouped folds: the groups are shuffled with the seed and
            dealt into the folds, so every group is in exactly one test set and no group is on both
            sides) or "biome", "database" (one fold per group).
    The validation set is made of whole groups as well (``grouped_validation_indices``), so that
    training, validation and test data never share a group.
    """
    groups = group_labels(X, level).to_numpy()
    _, scheme = GROUPED_SPLIT_LEVELS[level]
    held_out = shuffled_group_folds(groups, n_folds, random_state) if scheme == "kfold" else groups
    X_dummy = np.zeros((len(y), 1))
    splits: List[Split] = []
    for fold, (train_val_idx, test_idx) in enumerate(LeaveOneGroupOut().split(X_dummy, groups=held_out)):
        in_val = grouped_validation_indices(groups[train_val_idx], val_size, seed=(random_state, fold))
        train_idx, val_idx = np.sort(train_val_idx[~in_val]), np.sort(train_val_idx[in_val])
        test_idx = np.sort(test_idx)
        _check_split(train_idx, val_idx, test_idx)
        parts = [set(groups[i]) for i in (train_idx, val_idx, test_idx)]
        if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
            raise ValueError("a group appears in more than one of training, validation and test data")
        splits.append((train_idx, val_idx, test_idx))
    return splits


def shuffled_group_folds(groups: np.ndarray, n_folds: int, random_state: int = RANDOM_SEED) -> np.ndarray:
    """Fold number of each tree: the distinct groups are put in a seeded random order and dealt into ``n_folds`` folds.

    Every fold holds the same number of groups (to within one); the number of trees per fold is not balanced.
    """
    names = np.unique(groups)
    if len(names) < n_folds:
        raise ValueError(f"{len(names)} groups cannot fill {n_folds} folds")
    order = np.random.default_rng(random_state).permutation(len(names))
    fold_of = dict(zip(names[order], np.arange(len(names)) % n_folds))
    return np.array([fold_of[g] for g in groups])


def grouped_validation_indices(groups: np.ndarray, val_size: float, seed) -> np.ndarray:
    """Boolean mask of the trees whose group is held out for validation.

    The same rule as for the test folds, by number of groups: ``val_size`` of the distinct groups, rounded up,
    are drawn at random (as scikit-learn's GroupShuffleSplit does). At least one group is always left for training.
    """
    names = np.unique(groups)
    if len(names) < 2:
        raise ValueError("at least two groups are needed: one for training and one for validation")
    order = np.random.default_rng(list(seed)).permutation(len(names))
    n_val = min(int(np.ceil(val_size * len(names))), len(names) - 1)
    return np.isin(groups, names[order[:n_val]])


def describe_grouped_splits(X: pd.DataFrame, splits: List[Split], level: str) -> pd.DataFrame:
    """One row per fold: number of training, validation and test trees and the groups held out."""
    groups = group_labels(X, level)
    rows = []
    for k, (tr, va, te) in enumerate(splits):
        held = sorted(set(groups.iloc[te]))
        rows.append({"fold": k, "train": len(tr), "validation": len(va), "test": len(te),
                     "training_groups": groups.iloc[tr].nunique(), "validation_groups": groups.iloc[va].nunique(),
                     "groups_held_out": len(held), "held_out": held[0] if len(held) == 1 else ""})
    return pd.DataFrame(rows)


def _check_split(train_idx, val_idx, test_idx) -> None:
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("empty partition")
    if set(train_idx) & set(val_idx) or set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx):
        raise ValueError("partitions overlap")


def split_machines_aggregator(X: pd.DataFrame, y: pd.Series, machine_fraction: float,
                              n_bins: int = N_STRATA_INNER, random_state: int = RANDOM_SEED):
    """Split COBRA's training data into D_k (machines) and D_l (aggregation).

    Returns X_k, y_k, X_l, y_l. `machine_fraction` is the share given to the machines (the
    paper's "20-80 split" means 20% machines, 80% aggregation).
    """
    strata = agb_strata(y, n_bins)
    X_k, X_l, y_k, y_l = train_test_split(X, y, train_size=machine_fraction, stratify=strata, random_state=random_state)
    return X_k, y_k, X_l, y_l


def save_splits(splits: List[Split], path: Path) -> None:
    payload = [{"train_indices": a.tolist(), "val_indices": b.tolist(), "test_indices": c.tolist()} for a, b, c in splits]
    with open(path, "w") as f:
        json.dump(payload, f)


def load_splits(path: Path) -> List[Split]:
    with open(path) as f:
        payload = json.load(f)
    return [(np.array(s["train_indices"]), np.array(s["val_indices"]), np.array(s["test_indices"])) for s in payload]


def test_set_overlap(splits: List[Split]) -> pd.DataFrame:
    """Pairwise overlap of the test partitions (zero for k-fold cross-validation)."""
    tests = [set(s[2]) for s in splits]
    rows = []
    for i in range(len(tests)):
        for j in range(i + 1, len(tests)):
            rows.append({"a": i, "b": j, "shared_test_rows": len(tests[i] & tests[j])})
    return pd.DataFrame(rows)
