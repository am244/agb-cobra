"""Significance tests between methods, over the test folds of all the seeds of a data partition.

The test is the corrected resampled t-test of Nadeau and Bengio (2003). With v_1, ..., v_J the
differences between two methods in a metric over the J test folds (all seeds together),

    t = mean(v) / sqrt((1 / J + n_test / n_train) * var(v)),        J - 1 degrees of freedom,

where n_test and n_train are the numbers of trees in the test set of a fold and in the rest of the
data, and their ratio is averaged over the folds. The p-value is two-sided. For MBE the absolute
values are compared (the distance from zero).

When each group is held out in turn (biomes, source databases), the test folds are the same for
every seed. The metric of each held-out group is then first averaged over the seeds, and the test
is applied to these J averages without the term n_test / n_train (a paired t-test).

The methods compared are every COBRA variant of the run, every underlying model and BMA. The
underlying models and BMA are read from the last variant that aggregates the most models (in the
paper's configs, delta-COBRA with all thirteen).
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .config import DISPLAY_NAMES, GROUPED_SPLIT_LEVELS
from .labels import BMA_DEFAULT, VARIANTS

METRICS = ["RMSE", "MAE", "MBE"]
SIGNIFICANCE_LEVEL = 0.05


def corrected_resampled_ttest(differences: Sequence[float], test_over_train: float = 0.0) -> Tuple[float, float]:
    """(t, two-sided p) for the mean of ``differences``; ``test_over_train`` = 0 gives the paired t-test."""
    d = np.asarray(differences, dtype=float)
    n = len(d)
    stat = d.mean() / np.sqrt((1 / n + test_over_train) * d.var(ddof=1))
    return float(stat), float(2 * student_t.sf(abs(stat), n - 1))


def seed_folders(folder: Path) -> List[Path]:
    """The finished runs of a data partition: its ``seed_*`` folders, or the folder itself for a single run."""
    folder = Path(folder)
    runs = sorted(d for d in folder.glob("seed_*") if (d / "fold_metrics.csv").exists())
    return runs or [folder]


def _read(runs: Sequence[Path], name: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(d / name).assign(seed=d.name) for d in runs], ignore_index=True)


def method_metrics(runs: Sequence[Path]) -> Dict[str, pd.DataFrame]:
    """{method name as in the paper: its RMSE, MAE and MBE, one row per (seed, fold)}."""
    table = _read(runs, "fold_metrics.csv")
    variants = list(dict.fromkeys(table["variant"]))
    n_models = {v: table.loc[table["variant"] == v, "model"].nunique() for v in variants}
    widest = [v for v in variants if n_models[v] == max(n_models.values())][-1]

    def get(variant: str, model: str) -> pd.DataFrame:
        rows = table[(table["variant"] == variant) & (table["model"] == model)]
        return rows.set_index(["seed", "fold"]).sort_index()[METRICS]

    methods = {DISPLAY_NAMES.get(m, m): get(widest, m)
               for m in dict.fromkeys(table.loc[table["variant"] == widest, "model"]) if m not in ("cobra", "bma")}
    methods[BMA_DEFAULT.split(" (")[0]] = get(widest, "bma")
    for v in variants:
        methods[VARIANTS.get(v, v)] = get(v, "cobra")
    return methods


def ratio_of_test_to_train(runs: Sequence[Path]) -> float:
    """n_test / n_train, averaged over the folds (n_train: every tree outside the test set)."""
    if (runs[0] / "grouped_splits.csv").exists():
        s = _read(runs, "grouped_splits.csv")
        return float((s["test"] / (s["train"] + s["validation"])).mean())
    variant = pd.read_csv(runs[0] / "fold_metrics.csv")["variant"].iloc[0]
    sizes = np.array([len(np.load(p)["y_test"]) for p in sorted(runs[0].glob(f"predictions_{variant}_fold*.npz"))])
    return float((sizes / (sizes.sum() - sizes)).mean())


def same_test_folds_for_every_seed(run: Path) -> bool:
    """True when each group is held out in turn (biomes, source databases)."""
    level = json.loads((run / "config_used.json").read_text()).get("held_out")
    return bool(level) and GROUPED_SPLIT_LEVELS[level][1] == "leave_one_out"


def significance_table(folder: Path) -> pd.DataFrame:
    """One row per pair of methods and metric: mean and standard deviation over the test folds, t and p."""
    runs = seed_folders(folder)
    methods = method_metrics(runs)
    fixed = same_test_folds_for_every_seed(runs[0])
    ratio = 0.0 if fixed else ratio_of_test_to_train(runs)
    rows = []
    for a, b in combinations(methods, 2):
        for k in METRICS:
            va, vb = methods[a][k], methods[b][k]
            ca, cb = (va.abs(), vb.abs()) if k == "MBE" else (va, vb)
            d = ca - cb
            d = d.groupby(level="fold").mean() if fixed else d
            stat, p = corrected_resampled_ttest(d.to_numpy(), ratio)
            rows.append({"metric": k, "method_a": a, "method_b": b, "mean_a": va.mean(), "sd_a": va.std(ddof=1),
                         "mean_b": vb.mean(), "sd_b": vb.std(ddof=1), "test_folds": len(va), "seeds": len(runs),
                         "test": "paired t-test on the group means over the seeds" if fixed else "corrected resampled t-test",
                         "J": len(d), "test_over_train": ratio, "t": stat, "p": p, "significant": bool(p < SIGNIFICANCE_LEVEL)})
    return pd.DataFrame(rows)


def write_significance_tests(folder: Path) -> Path:
    """Write ``significance_tests.csv`` in the folder of a data partition and return its path."""
    path = Path(folder) / "significance_tests.csv"
    significance_table(folder).to_csv(path, index=False)
    return path


__all__ = ["corrected_resampled_ttest", "significance_table", "write_significance_tests"]
