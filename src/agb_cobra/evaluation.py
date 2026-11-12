"""Metrics and result tables.

Sign convention: MBE = mean(predicted - observed), the standard definition and the one given in
the paper (Section 3.3.1). Positive values mean over-estimation, negative under-estimation.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import DISPLAY_NAMES


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true)))


def mbe(y_true, y_pred) -> float:
    """Mean bias error, mean(predicted - observed): positive = over-estimation."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(y_pred - y_true))


METRICS = {"RMSE": rmse, "MAE": mae, "MBE": mbe}


def fold_metrics(y_true, predictions: Mapping[str, np.ndarray], fold: int) -> pd.DataFrame:
    """One row per model for one fold."""
    rows = []
    for model, pred in predictions.items():
        row = {"fold": fold, "model": model}
        row.update({name: fn(y_true, pred) for name, fn in METRICS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame, display_names: Mapping[str, str] = DISPLAY_NAMES, decimals: int = 2) -> pd.DataFrame:
    """Mean and standard deviation over folds per model, sorted by model display name."""
    agg = folds.groupby("model")[list(METRICS)].agg(["mean", "std"])
    agg.columns = [f"{m} {s}" for m, s in agg.columns]
    agg = agg.reset_index()
    agg["model"] = agg["model"].map(lambda m: display_names.get(m, m))
    num = [c for c in agg.columns if c != "model"]
    agg[num] = agg[num].round(decimals)
    return agg.sort_values("model").reset_index(drop=True)


def mean_pm_std(summary: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Collapse the 'X mean' / 'X std' pairs into one 'mean ± std' column per metric."""
    out = pd.DataFrame({"model": summary["model"]})
    for name in METRICS:
        out[name] = [f"{m:.{decimals}f} $\\pm$ {s:.{decimals}f}" for m, s in zip(summary[f"{name} mean"], summary[f"{name} std"])]
    return out


def to_latex(summary: pd.DataFrame, caption: str = "", label: str = "", bold_best: bool = True) -> str:
    """LaTeX tabular with mean ± std cells and the best mean per metric in bold.

    'Best' is the lowest mean for RMSE and MAE and the smallest absolute mean for MBE.
    """
    table = mean_pm_std(summary)
    if bold_best:
        for name in METRICS:
            means = summary[f"{name} mean"].abs() if name == "MBE" else summary[f"{name} mean"]
            i = int(means.idxmin())
            table.loc[i, name] = "\\textbf{" + table.loc[i, name] + "}"
    lines = ["\\begin{table*}[t]", "\\centering", "\\small",
             "\\begin{tabular}{l r r r}", "\\toprule",
             "\\textbf{Model} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{MBE} \\\\", "\\midrule"]
    for _, r in table.iterrows():
        lines.append(f"{r['model']} & {r['RMSE']} & {r['MAE']} & {r['MBE']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def metrics_by_group(y_true, y_pred, groups, group_name: str = "group") -> pd.DataFrame:
    """RMSE / MAE / MBE within each level of `groups` (e.g. AGB quartile, biome, database)."""
    df = pd.DataFrame({"y": np.asarray(y_true, float), "p": np.asarray(y_pred, float), group_name: np.asarray(groups)})
    rows = []
    for g, sub in df.groupby(group_name, observed=True):
        rows.append({group_name: g, "n": len(sub), **{k: fn(sub["y"], sub["p"]) for k, fn in METRICS.items()}})
    return pd.DataFrame(rows)


def agb_quartiles(y_true) -> pd.Categorical:
    """Q1..Q4 labels from the quartiles of y_true (as used for Figure 1 of the paper)."""
    y = np.asarray(y_true, float)
    q = np.percentile(y, [25, 50, 75])
    return pd.cut(y, bins=[-np.inf, *q, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
