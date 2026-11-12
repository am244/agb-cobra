"""Train / validation / test splits and the D_k / D_l split inside the training data.

Outer splits (paper, Section 3.3.1): three repeats of a stratified shuffle split with a 10% test
set, then a stratified 10% validation set out of the remaining data (81 / 9 / 10 overall), with
30 AGB quantile bins as strata and the project seed (``config.RANDOM_SEED``). The three test sets are drawn independently and
overlap by about 10%, so this is repeated random subsampling rather than k-fold.

Inner split: the training data given to COBRA is split into D_k (machines) and D_l
(aggregation) with a stratified split on 30 AGB quantile bins and the same seed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

from ..config import N_OUTER_REPEATS, N_STRATA_INNER, N_STRATA_OUTER, RANDOM_SEED, TEST_FRACTION, VALIDATION_FRACTION

Split = Tuple[np.ndarray, np.ndarray, np.ndarray]  # positional indices: train, validation, test


def agb_strata(y: pd.Series, n_bins: int) -> pd.Series:
    """Quantile bin labels of y used for stratification."""
    return pd.qcut(y, q=n_bins, labels=False, duplicates="drop")


def make_outer_splits(y: pd.Series, n_repeats: int = N_OUTER_REPEATS, test_size: float = TEST_FRACTION,
                      val_size: float = VALIDATION_FRACTION, n_bins: int = N_STRATA_OUTER,
                      random_state: int = RANDOM_SEED) -> List[Split]:
    """Repeated stratified random subsampling into (train, validation, test) positional indices.

    Reproduces `nested_stratified_cv_split_indexes` of the 2024 code (same seed and parameters
    give the saved 2024 split files bit for bit).
    """
    strata = agb_strata(y, n_bins)
    X_dummy = np.zeros((len(y), 1))
    outer = StratifiedShuffleSplit(n_splits=n_repeats, test_size=test_size, random_state=random_state)
    splits: List[Split] = []
    for train_val_idx, test_idx in outer.split(X_dummy, strata):
        inner = StratifiedShuffleSplit(n_splits=n_repeats, test_size=val_size, random_state=random_state)
        tr, va = next(inner.split(X_dummy[train_val_idx], strata.iloc[train_val_idx]))
        train_idx, val_idx = train_val_idx[tr], train_val_idx[va]
        train_idx, val_idx, test_idx = (np.unique(a) for a in (train_idx, val_idx, test_idx))
        _check_split(train_idx, val_idx, test_idx)
        splits.append((train_idx, val_idx, test_idx))
    return splits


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
    """Pairwise overlap of the test partitions (non-zero for repeated random subsampling)."""
    tests = [set(s[2]) for s in splits]
    rows = []
    for i in range(len(tests)):
        for j in range(i + 1, len(tests)):
            rows.append({"a": i, "b": j, "shared_test_rows": len(tests[i] & tests[j])})
    return pd.DataFrame(rows)
