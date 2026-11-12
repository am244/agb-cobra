"""Every table and figure of the paper, from the files a run writes.

``agb-run`` writes plain files into a results folder (fold_metrics.csv, hyperparameters.csv,
tuning.csv, cost.csv, predictions_*.npz, tree_descriptors.csv, checkpoints/). The functions here
read those files and return a table (DataFrame, with a LaTeX writer) or a figure.
``build_notebook`` writes and runs a notebook that calls them in the order of the paper and
saves the paper's files into ``<results folder>/paper/``.

Nothing here fits a model; a table or figure can be regenerated in seconds.

Names, abbreviations and axis labels come from ``labels.py`` and the visual style from
``style.py``, so that every table and figure uses the same words and the same colours.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import labels, style
from .cobra import aggregate
from .config import ALLOMETRIC_MACHINES, DISPLAY_NAMES, ML_MACHINES
from .evaluation import METRICS, mae, mbe, rmse

VARIANT_LABELS = labels.VARIANTS
BMA_LABELS = labels.BMA
SPLIT_LABELS = labels.SPLITS
AGB_CLASSES, AGB_CLASS_LABELS = labels.AGB_CLASSES


# ------------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------------
class Run:
    """The files of one results folder."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.name = self.dir.name
        self.fold_metrics = pd.read_csv(self.dir / "fold_metrics.csv")
        self.hyperparameters = pd.read_csv(self.dir / "hyperparameters.csv")
        self.tuning = pd.read_csv(self.dir / "tuning.csv")
        self.note = (self.dir / "NOTE.txt").read_text().strip() if (self.dir / "NOTE.txt").exists() else ""
        self.config = json.loads((self.dir / "config_used.json").read_text())
        self.cost = pd.read_csv(self.dir / "cost.csv") if (self.dir / "cost.csv").exists() else None
        self.bma_weights = pd.read_csv(self.dir / "bma_weights.csv") if (self.dir / "bma_weights.csv").exists() else None
        d = self.dir / "tree_descriptors.csv"
        self.descriptors = pd.read_csv(d, index_col="index") if d.exists() else None
        self.variants = list(dict.fromkeys(self.fold_metrics["variant"]))

    @property
    def dataset(self) -> str:
        return str(self.config.get("dataset", self.name))

    def predictions(self, variant: str) -> pd.DataFrame:
        """Test predictions of one variant pooled over repeats: y, cobra, one column per machine, repeat."""
        frames = []
        for f in sorted(self.dir.glob(f"predictions_{variant}_fold*.npz")):
            with np.load(f) as z:
                df = pd.DataFrame({k: z[k] for k in z.files if k not in ("dl_index", "test_index", "y_test")})
                df["y"], df["index"] = z["y_test"], z["test_index"]
            df["repeat"] = int(f.stem.rsplit("fold", 1)[1]) + 1
            frames.append(df)
        out = pd.concat(frames, ignore_index=True)
        if self.descriptors is not None:
            out = out.join(self.descriptors, on="index")
        return out


def load_runs(directories: Sequence[Path]) -> List[Run]:
    return [Run(d) for d in directories]


# ------------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------------
def _mean_std(values: pd.Series, decimals: int = 2) -> str:
    return f"{values.mean():.{decimals}f} $\\pm$ {values.std():.{decimals}f}"


def reference_variant(run: Run) -> str:
    """The variant whose fitted machines give the underlying-model rows: delta-COBRA if present.

    The D_k share is fixed, so a machine is the same fitted model in every experiment and its row
    does not depend on this choice; it only matters if a config overrides the share per variant.
    """
    dynamic = [v["name"] for v in run.config.get("variants", []) if v.get("dynamic")]
    with_all = [v for v in run.variants if run.fold_metrics[run.fold_metrics["variant"] == v]["model"].nunique() > 9]
    for candidates in (dynamic, with_all, run.variants):
        hit = [v for v in candidates if v in run.variants]
        if hit:
            return hit[-1]


def results_table(run: Run) -> pd.DataFrame:
    """One row per underlying estimator, per BMA baseline and per COBRA variant: mean and std over repeats.

    Underlying-model rows come from the reference variant (see ``reference_variant``); a machine
    not used by it (none in the paper's runs) is taken from the first variant that has it.
    """
    fm = run.fold_metrics
    ref = reference_variant(run)

    def row(group, label, sub):
        return {"group": group, "model": label, **{f"{k} mean": sub[k].mean() for k in METRICS}, **{f"{k} std": sub[k].std() for k in METRICS}}

    rows = []
    for group, names in [(labels.GROUPS["conventional"], ALLOMETRIC_MACHINES), (labels.GROUPS["ml"], ML_MACHINES)]:
        for m in names:
            sub = fm[fm["model"] == m]
            if sub.empty:
                continue
            chosen = ref if ref in set(sub["variant"]) else sub["variant"].iloc[0]
            rows.append(row(group, DISPLAY_NAMES[m], sub[sub["variant"] == chosen]))
    bma_variants = [v for v in run.variants if v in BMA_LABELS] or [ref]
    for v in bma_variants:
        sub = fm[(fm["variant"] == v) & (fm["model"] == "bma")]
        if not sub.empty:
            rows.append(row(labels.GROUPS["bma"], BMA_LABELS.get(v, labels.BMA_DEFAULT), sub))
    for v in run.variants:
        rows.append(row(labels.GROUPS["cobra"], VARIANT_LABELS.get(v, v), fm[(fm["variant"] == v) & (fm["model"] == "cobra")]))
    return pd.DataFrame(rows)


def grouped_split_table(runs: Sequence[Run]) -> pd.DataFrame:
    """Out-of-domain evaluation: error of each COBRA variant and BMA baseline under each split scheme.

    One row per (scheme, model). Metrics are computed on the test predictions pooled over the folds
    of a run (in a grouped run every tree is tested exactly once), in kg. ``MAE / random`` is the
    ratio to the same model's MAE under the random splits of the same dataset: the degradation.
    """
    from .evaluation import METRICS

    rows = []
    for run in runs:
        scheme = run.config.get("held_out")
        for variant in run.variants:
            pred = run.predictions(variant)
            for column, label in (("cobra", VARIANT_LABELS.get(variant, variant)), ("bma", BMA_LABELS.get(variant))):
                if label is None or column not in pred:
                    continue
                row = {"dataset": labels.dataset_label(run.dataset), "scheme": SPLIT_LABELS.get(scheme, scheme), "model": label,
                       "folds": pred["repeat"].nunique(), "test trees": len(pred)}
                row.update({name: fn(pred["y"], pred[column]) for name, fn in METRICS.items()})
                rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        reference = table[table["scheme"] == SPLIT_LABELS[None]].set_index(["dataset", "model"])["MAE"]
        keys = pd.MultiIndex.from_frame(table[["dataset", "model"]])
        table["MAE / random"] = table["MAE"].to_numpy() / reference.reindex(keys).to_numpy() if len(reference) else np.nan
    return table


def cost_table(run: Run) -> pd.DataFrame:
    """Computational cost per model: median over repeats of the wall-clock time, on one machine.

    Columns
    -------
    Trees used to fit : number of trees the fitting step works on
    Fit (s)           : seconds to fit, once
    Predict (ms per tree) : seconds to predict the test set, divided by the number of test trees

    What "fit" and "predict" mean for each kind of row
    --------------------------------------------------
    underlying model : fit = training the model on D_k; predict = the model's own prediction
    BMA              : fit = the EM algorithm on the models' predictions for D_l; predict = the
                       weighted average. Both exclude the underlying models' own times.
    COBRA variant    : fit = the hyperparameter search over (epsilon, alpha) on the validation set;
                       predict = the aggregation step (searching D_l for each test tree).
                       Both exclude the underlying models' own times.
    The full cost of BMA or COBRA is therefore its own row plus the rows of its underlying models.
    """
    if run.cost is None or run.cost.empty:
        return pd.DataFrame()
    c = run.cost.copy()
    c["predict_ms_per_tree"] = 1000 * c["predict_s"] / c["n_predict"]
    ref = reference_variant(run)

    def row(group, label, sub):
        return {"group": group, "model": label, "Trees used to fit": int(sub["n_fit"].median()),
                "Fit (s)": sub["fit_s"].median(), "Predict (ms per tree)": sub["predict_ms_per_tree"].median()}

    rows = []
    for group, names in [(labels.GROUPS["conventional"], ALLOMETRIC_MACHINES), (labels.GROUPS["ml"], ML_MACHINES)]:
        for m in names:
            sub = c[(c["model"] == m) & (c["variant"] == ref)]
            if not sub.empty:
                rows.append(row(group, DISPLAY_NAMES[m], sub))
    for v in [v for v in run.variants if v in BMA_LABELS] or [ref]:
        sub = c[(c["model"] == "bma") & (c["variant"] == v)]
        if not sub.empty:
            rows.append(row(labels.GROUPS["bma"], BMA_LABELS.get(v, labels.BMA_DEFAULT), sub))
    for v in run.variants:
        sub = c[(c["model"] == "cobra") & (c["variant"] == v)]
        if not sub.empty:
            rows.append(row(labels.GROUPS["cobra"], VARIANT_LABELS.get(v, v), sub))
    return pd.DataFrame(rows)


def bma_weights(run: Run) -> pd.DataFrame:
    """BMA weight of each machine, mean over repeats, one column per collective."""
    if run.bma_weights is None or run.bma_weights.empty:
        return pd.DataFrame()
    w = run.bma_weights.groupby(["variant", "model"], sort=False)["weight"].mean().unstack("variant")
    w = w[[v for v in w.columns if v in BMA_LABELS] or [reference_variant(run)]]   # delta-COBRA combines the same models as COBRA-combined
    w = w.reindex([m for m in ALLOMETRIC_MACHINES + ML_MACHINES if m in w.index])
    w.index = [DISPLAY_NAMES.get(m, m) for m in w.index]
    return w


def results_table_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    """The consolidated results table of the paper (mean ± std; best mean per metric in bold)."""
    best = {k: (table[f"{k} mean"].abs() if k == "MBE" else table[f"{k} mean"]).idxmin() for k in METRICS}
    lines = ["\\begin{table*}[t]", "\\centering", "\\small", "\\begin{tabularx}{\\textwidth}{p{4.2cm} X X X}", "\\toprule",
             "\\textbf{Model} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{MBE} \\\\"]
    for group, sub in table.groupby("group", sort=False):
        lines += ["\\midrule", f"\\multicolumn{{4}}{{l}}{{\\textit{{{group}}}}} \\\\"]
        for i, r in sub.iterrows():
            cells = []
            for k in METRICS:
                cell = f"{r[f'{k} mean']:.2f} $\\pm$ {r[f'{k} std']:.2f}"
                cells.append(f"\\textbf{{{cell}}}" if best[k] == i else cell)
            lines.append(f"{labels.latex(r['model'])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table*}"]
    return "\n".join(lines)


def selected_hyperparameters(runs: Sequence[Run]) -> pd.DataFrame:
    """Selected epsilon (kg) and alpha per variant and repeat; alpha as k/M, the notation of Biau et al. (2016)."""
    frames = []
    for run in runs:
        h = run.hyperparameters.copy()
        h["dataset"] = run.dataset
        fm = run.fold_metrics
        n_machines = {v: fm[(fm["variant"] == v) & ~fm["model"].isin(["cobra", "bma"])]["model"].nunique() for v in run.variants}
        h["M"] = h["variant"].map(n_machines)
        frames.append(h)
    h = pd.concat(frames, ignore_index=True)
    h["repeat"] = h["fold"] + 1
    h["alpha (k/M)"] = [alpha_label(int(a), int(m)) for a, m in zip(h["alpha"], h["M"])]
    extra = [c for c in ("epsilon_at_end_of_grid", "test_trees_without_neighbour", "test_trees_with_widened_epsilon") if c in h.columns]
    return h[["dataset", "variant", "repeat", "epsilon", "alpha (k/M)", "alpha", "M"] + extra]


def alpha_label(count: int, n_machines: int) -> str:
    """alpha as a proportion of the machines: 1/M, 2/M, ..., and 1 when all machines must agree."""
    return "1" if count == n_machines else f"{count}/M"


def selected_hyperparameters_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{l c c c}", "\\toprule",
             "\\textbf{Variant} & \\textbf{Repeat} & $\\epsilon$ (kg) & $\\alpha$ \\\\"]
    for (dataset, variant), sub in table.groupby(["dataset", "variant"], sort=False):
        lines.append("\\midrule")
        for n, (_, r) in enumerate(sub.iterrows()):
            name = f"{labels.latex(VARIANT_LABELS.get(variant, variant))} ({labels.dataset_label(dataset).lower()})" if n == 0 else ""
            lines.append(f"{name} & {int(r['repeat'])} & {r['epsilon']:.3g} & ${r['alpha (k/M)']}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(lines)


def cost_table_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{l r r r}", "\\toprule",
             "\\textbf{Model} & \\textbf{Trees used to fit} & \\textbf{Fit (s)} & \\textbf{Predict (ms per tree)} \\\\"]
    for group, sub in table.groupby("group", sort=False):
        lines += ["\\midrule", f"\\multicolumn{{4}}{{l}}{{\\textit{{{group}}}}} \\\\"]
        for _, r in sub.iterrows():
            lines.append(f"{labels.latex(r['model'])} & {int(r['Trees used to fit']):,} & {r['Fit (s)']:.2f} & {r['Predict (ms per tree)']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(lines)


def experiment_summary(runs: Sequence[Run]) -> pd.DataFrame:
    """The experiments side by side with their benchmarks: mean and standard deviation over repeats (kg).

    For each experiment: the COBRA variant, the BMA baseline on the same underlying models, and the
    best single underlying model of that collective (lowest mean MAE).
    """
    rows = []
    for run in runs:
        fm = run.fold_metrics
        for v in run.variants:
            sub = fm[fm["variant"] == v]
            machines = sub[~sub["model"].isin(["cobra", "bma"])]
            best = machines.groupby("model")["MAE"].mean().idxmin()
            for kind, model, label in (("COBRA variant", "cobra", VARIANT_LABELS.get(v, v)),
                                       ("BMA baseline", "bma", "BMA (same underlying models)"),
                                       ("Best underlying model", best, DISPLAY_NAMES.get(best, best))):
                m = sub[sub["model"] == model]
                if m.empty:
                    continue
                row = {"Experiment": labels.EXPERIMENTS.get(v, v), "Dataset": labels.dataset_label(run.dataset), "Row": kind,
                       "Model": label, "Underlying models (M)": machines["model"].nunique(), "Repeats": m["fold"].nunique()}
                for k in METRICS:
                    row[f"{k} mean"], row[f"{k} std"] = m[k].mean(), m[k].std()
                rows.append(row)
    return pd.DataFrame(rows)


def metrics_by_agb_class(run: Run, models: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """MAE and MBE by class of observed AGB, test predictions pooled over repeats.

    models : label -> "variant:column", e.g. {"δ-COBRA": "delta_cobra:cobra", "GBDT": "delta_cobra:boosting_regressor"}
    The relative MBE is the MBE of the class divided by the mean observed AGB of the class, in percent.
    """
    models = models or default_models(run)
    rows = []
    for label, spec in models.items():
        variant, column = spec.split(":")
        p = run.predictions(variant)
        cls = pd.cut(p["y"], AGB_CLASSES, labels=AGB_CLASS_LABELS, right=False)
        for c, sub in p.groupby(cls, observed=True):
            rows.append({"model": label, "spec": spec, labels.OBSERVED_AGB_CLASS: c, "n": len(sub), "MAE": mae(sub["y"], sub[column]),
                         "MBE": mbe(sub["y"], sub[column]), labels.RELATIVE_MBE: 100 * mbe(sub["y"], sub[column]) / sub["y"].mean()})
    return pd.DataFrame(rows)


def default_models(run: Run) -> Dict[str, str]:
    """The COBRA variants of the run plus three representative underlying models (GBDT, Random Forest, Multiple-log-DBH)."""
    models = {VARIANT_LABELS.get(v, v): f"{v}:cobra" for v in run.variants}
    widest = max(run.variants, key=lambda v: run.fold_metrics[run.fold_metrics["variant"] == v]["model"].nunique())
    have = set(run.fold_metrics[run.fold_metrics["variant"] == widest]["model"])
    for m in ("boosting_regressor", "random_forest", "multiple_1"):
        if m in have:
            models[DISPLAY_NAMES[m]] = f"{widest}:{m}"
    return models


SIZE_VARIABLES = {  # column -> (axis label, class edges, class labels)
    "DBH_cm": (labels.DBH, *labels.DBH_CLASSES),
    "height_m": (labels.H, *labels.H_CLASSES),
    "AGB_kg": (labels.AGB, *labels.AGB_CLASSES),
}


def sample_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Number and share of trees in each class of DBH, H and AGB (one row per variable and class)."""
    rows = []
    for column, (label, edges, names) in SIZE_VARIABLES.items():
        counts = pd.cut(data[column], edges, labels=names, right=False).value_counts(sort=False)
        for name, n in counts.items():
            rows.append({"Variable": label, "Class": name, labels.N_TREES: int(n), "Share of trees (%)": 100 * n / len(data)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
def fig_sample_distribution(data: pd.DataFrame):
    """Number of trees by class of DBH, H and AGB (one panel each)."""
    plt, _ = style.apply()
    counts = sample_counts(data)
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_WIDTH, 2.6), sharex=True)
    for ax, (label, sub) in zip(axes, counts.groupby("Variable", sort=False)):
        bars = ax.barh(sub["Class"].astype(str), sub[labels.N_TREES], color=style.SINGLE, height=0.7)
        ax.bar_label(bars, labels=[f"{n:,}" for n in sub[labels.N_TREES]], padding=3, fontsize=7.5, color=style.INK_SECONDARY)
        ax.set_title(label); ax.set_xlabel(labels.N_TREES)
        ax.invert_yaxis()                                           # smallest class at the top
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        style.grid(ax, "x"); style.thousands(ax, "x")
        ax.margins(x=0.2)
        ax.locator_params(axis="x", nbins=4)
    fig.tight_layout(w_pad=1.5)
    return fig


def find_land_shapefile() -> Optional[Path]:
    """Natural Earth land outline (ne_110m_land.shp) in the data folder, if it is there."""
    from .data.io import data_root
    from .data.sources import data_dir

    candidates = [data_dir() / "ne_110m_land" / "ne_110m_land.shp"]
    try:
        candidates.append(data_root().parent / "ne_110m_land" / "ne_110m_land.shp")
    except FileNotFoundError:
        pass
    return next((c for c in candidates if c.exists()), None)


def _draw_land(ax, coastline: Optional[Path]):
    coastline = Path(coastline) if coastline is not None else find_land_shapefile()
    if coastline is None or not coastline.exists():
        return
    try:                                       # land outline (Natural Earth 1:110m), drawn with pyshp
        import shapefile
    except ImportError:
        return
    for shape in shapefile.Reader(str(coastline)).shapes():
        pts = np.asarray(shape.points)
        bounds = list(shape.parts) + [len(pts)]
        for i, j in zip(bounds[:-1], bounds[1:]):
            ax.fill(pts[i:j, 0], pts[i:j, 1], facecolor=style.LAND, edgecolor="none", zorder=0)


def sample_sites(data: pd.DataFrame) -> pd.DataFrame:
    """One row per site (coordinates rounded to 0.1 degree) and source database, with its number of trees."""
    from .data.splits import site_labels

    d = data.assign(site=site_labels(data))
    return d.groupby(["database", "site"], as_index=False).agg(longitude=("longitude", "mean"), latitude=("latitude", "mean"),
                                                                trees=("site", "size"))


def fig_sample_map(data: pd.DataFrame, coastline: Optional[Path] = None):
    """Where the trees were sampled: one panel per source database, one dot per site (all dots the same size)."""
    plt, _ = style.apply()
    sites = sample_sites(data)
    order = [d for d in labels.DATABASES if d in set(sites["database"])]
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH, 3.9), sharex=True, sharey=True)
    for ax, db in zip(axes.ravel(), order):
        sub = sites[sites["database"] == db]
        _draw_land(ax, coastline)
        ax.scatter(sub["longitude"], sub["latitude"], s=7, color=style.SINGLE, alpha=0.85, linewidths=0, zorder=2)
        ax.set_title(labels.DATABASES[db])
        ax.text(1.0, 1.03, f"{len(sub):,} sites · {int(sub['trees'].sum()):,} trees", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7.5, color=style.INK_SECONDARY)
        ax.set_xlim(-170, 180); ax.set_ylim(-58, 80); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    for ax in axes.ravel()[len(order):]:
        ax.set_visible(False)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    return fig


def _comparison_rows(run: Run) -> pd.DataFrame:
    """results_table with a colour and marker per row and a vertical position (groups separated by a header row)."""
    t = results_table(run)
    colour_of = {VARIANT_LABELS.get(v, v): style.VARIANT_COLOURS.get(v, style.BLUE) for v in run.variants}
    marker_of = {VARIANT_LABELS.get(v, v): style.VARIANT_MARKERS.get(v, "o") for v in run.variants}
    rows, y = [], 0
    for group, sub in t.groupby("group", sort=False):
        rows.append({"y": y, "header": group}); y += 1
        for _, r in sub.iterrows():
            is_cobra, is_bma = group == labels.GROUPS["cobra"], group == labels.GROUPS["bma"]
            rows.append({**r.to_dict(), "y": y, "header": None,
                         "colour": colour_of.get(r["model"], style.BLUE) if is_cobra else style.BASELINE if is_bma else style.CONTEXT,
                         "marker": marker_of.get(r["model"], "o") if is_cobra else "D" if is_bma else "o"})
            y += 1
    return pd.DataFrame(rows)


def fig_model_comparison(run: Run):
    """Every model of a run side by side: RMSE, MAE and MBE, mean over repeats with one standard deviation.

    RMSE and MAE are on a logarithmic axis (they span two orders of magnitude); MBE is on a linear
    axis with a line at zero. COBRA variants are in colour, the BMA baseline in dark grey and the
    underlying models in mid grey.
    """
    plt, _ = style.apply()
    rows = _comparison_rows(run)
    models = rows[rows["header"].isna()]
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_WIDTH, 0.5 + 0.215 * len(rows)), sharey=True)
    for ax, metric in zip(axes, METRICS):
        for _, r in models.iterrows():
            ax.errorbar(r[f"{metric} mean"], r["y"], xerr=r[f"{metric} std"], fmt=r["marker"], color=r["colour"], markersize=5,
                        elinewidth=1.1, capsize=0, zorder=3)
        if metric == "MBE":
            ax.axvline(0, color=style.AXIS, linewidth=0.9, zorder=1)
            style.thousands(ax, "x")
        else:
            style.log_axis(ax, "x", subs=(1, 2, 5))
        ax.set_xlabel(labels.METRICS[metric])
        style.grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ax = axes[0]
    ax.set_yticks(models["y"]); ax.set_yticklabels(models["model"])
    ax.set_ylim(rows["y"].max() + 0.6, -0.6)
    for _, r in rows[rows["header"].notna()].iterrows():
        ax.text(-0.02, r["y"], r["header"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                fontweight="bold", color=style.INK, clip_on=False)
    for label, r in zip(ax.get_yticklabels(), models.itertuples()):
        if r.colour not in (style.CONTEXT,):
            label.set_color(style.INK)
    fig.tight_layout(w_pad=1.0)
    return fig


def fig_error_vs_size(run: Run, models: Optional[Dict[str, str]] = None):
    """MAE (logarithmic axis) and relative MBE by class of observed AGB, test predictions pooled over repeats."""
    plt, _ = style.apply()
    t = metrics_by_agb_class(run, models)
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 3.0))
    n_context = 0
    for (label, spec), sub in t.groupby(["model", "spec"], sort=False):
        variant, column = spec.split(":")
        if column == "cobra":
            kw = dict(color=style.VARIANT_COLOURS.get(variant, style.BLUE), marker=style.VARIANT_MARKERS.get(variant, "o"), zorder=3)
        else:
            kw = dict(color=style.CONTEXT, marker=style.CONTEXT_MARKERS[n_context], dashes=style.CONTEXT_DASHES[n_context],
                      linewidth=1.1, markersize=4.5, zorder=2)
            n_context += 1
        x = sub[labels.OBSERVED_AGB_CLASS].astype(str)
        axes[0].plot(x, sub["MAE"], label=label, **kw)
        axes[1].plot(x, sub[labels.RELATIVE_MBE], label=label, **kw)
    style.log_axis(axes[0], "y"); axes[0].set_ylabel(labels.METRICS["MAE"])
    axes[1].set_ylabel(labels.RELATIVE_MBE)
    axes[1].axhline(0, color=style.AXIS, linewidth=0.9, zorder=1)
    for ax in axes:
        ax.set_xlabel(labels.OBSERVED_AGB_CLASS); ax.tick_params(axis="x", labelsize=7.5); style.grid(ax)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), columnspacing=2.0, handletextpad=0.6)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=2.0)
    return fig


def fig_observed_vs_predicted(run: Run, log_axes: bool = False):
    """Observed against predicted AGB for each COBRA variant, test predictions pooled over repeats.

    log_axes=False (the paper's figure): linear axes, with the smallest convex polygon that contains
    all points. log_axes=True: logarithmic axes, which show the small trees; no polygon.
    """
    plt, _ = style.apply()
    n = len(run.variants)
    fig, axes = plt.subplots(1, n, figsize=(min(style.FULL_WIDTH, 2.6 * n + 0.6), 2.9), sharex=True, sharey=True, squeeze=False)
    preds = {v: run.predictions(v) for v in run.variants}
    top = max(max(p["y"].max(), p["cobra"].max()) for p in preds.values())
    low = min(p["y"][p["y"] > 0].min() for p in preds.values())
    if log_axes:                                # limits first, on every (shared) axis, then the logarithmic scale
        for ax in axes[0]:
            ax.set_xlim(low, top * 1.3); ax.set_ylim(low, top * 1.3)
            style.log_axis(ax, "x", every=2); style.log_axis(ax, "y", every=2)
    for ax, v in zip(axes[0], run.variants):
        p = preds[v]
        colour = style.VARIANT_COLOURS.get(v, style.BLUE)
        if log_axes:
            p = p[(p["y"] > 0) & (p["cobra"] > 0)]
            lim = (low, top * 1.3)
        else:
            lim = (0, top * 1.04)
            points = p[["y", "cobra"]].to_numpy(float)
            if len(points) > 3:
                from scipy.spatial import ConvexHull

                hull = points[ConvexHull(points).vertices]
                ax.fill(hull[:, 0], hull[:, 1], facecolor=style.GRID, edgecolor=style.AXIS, linewidth=0.8, alpha=0.55, zorder=1)
        ax.plot(lim, lim, color=style.BASELINE, linewidth=0.9, dashes=(4, 2), zorder=2)
        ax.scatter(p["y"], p["cobra"], s=7, alpha=0.45, color=colour, linewidths=0, zorder=3, rasterized=True)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(VARIANT_LABELS.get(v, v)); ax.set_xlabel(labels.OBSERVED_AGB)
        if not log_axes:
            style.thousands(ax, "x"); style.thousands(ax, "y"); ax.locator_params(nbins=4)
    axes[0][0].set_ylabel(labels.PREDICTED_AGB)
    axes[0][0].text(0.04, 0.97, "dashed line:\npredicted = observed", transform=axes[0][0].transAxes, ha="left", va="top",
                    fontsize=7, color=style.INK_SECONDARY)
    fig.tight_layout(w_pad=1.0)
    return fig


def has_tuning_record(run: Run, variant: Optional[str] = None) -> bool:
    t = run.tuning
    return not t.empty and (variant is None or (t["variant"] == variant).any())


def fig_tuning_curves(run: Run):
    """Validation MAE against ε for every candidate α, one panel per variant (first repeat).

    Returns None when the run has no record of the search (nothing is drawn in that case).
    """
    variants = [v for v in run.variants if has_tuning_record(run, v)]
    if not variants:
        return None
    plt, sns = style.apply()
    fig, axes = plt.subplots(1, len(variants), figsize=(min(style.FULL_WIDTH, 2.6 * len(variants) + 0.6), 2.9), squeeze=False)
    for ax, v in zip(axes[0], variants):
        t = run.tuning[(run.tuning["variant"] == v) & (run.tuning["fold"] == run.tuning["fold"].min())]
        best = t.loc[t["MAE"].idxmin()]
        t = t[t["machine_fraction"] == best["machine_fraction"]]
        n_machines = run.fold_metrics[(run.fold_metrics["variant"] == v) & ~run.fold_metrics["model"].isin(["cobra", "bma"])]["model"].nunique()
        alphas = sorted(t["alpha"].unique())
        shades = sns.light_palette(style.BLUE, n_colors=len(alphas) + 2)[2:]       # one hue, light to dark: α is ordered
        for alpha, shade in zip(alphas, shades):
            sub = t[t["alpha"] == alpha].sort_values("epsilon")
            ax.plot(sub["epsilon"], sub["MAE"], marker="o", markersize=3, linewidth=1.2, color=shade, label=f"α = {alpha_label(int(alpha), n_machines)}")
        ax.scatter([best["epsilon"]], [best["MAE"]], s=70, facecolors="none", edgecolors=style.INK, linewidths=1.0, zorder=5)
        style.log_axis(ax, "x"); ax.set_xlabel(labels.EPSILON); ax.set_title(VARIANT_LABELS.get(v, v)); style.grid(ax)
        ax.legend(title="circle: selected", title_fontsize=7, fontsize=7)
    axes[0][0].set_ylabel("Validation " + labels.METRICS["MAE"])
    fig.tight_layout(w_pad=1.0)
    return fig


def rmse_by_quartile_over_epsilon(run: Run, variant: str, repeat: int = 0) -> Optional[pd.DataFrame]:
    """RMSE of the smallest and the largest quarter of the trees for each candidate ε.

    Recomputed from the saved predictions of the underlying models (no model is fitted), at the α
    selected in that repeat. The trees are those of the validation set, split at the first and
    third quartile of observed AGB. Returns None when the run has no saved predictions to do this.
    """
    from .epsilon_search import quantile_grid
    from .experiment import Variant

    h = run.hyperparameters[(run.hyperparameters["variant"] == variant) & (run.hyperparameters["fold"] == repeat)]
    if h.empty:
        return None
    h = h.iloc[0]
    f = run.dir / "checkpoints" / f"machines_tune_repeat{repeat}_share{h['machine_fraction']}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        names = [str(n) for n in z["machines"]]
        dl_pred, y_l, val_pred, y_val = z["dl_pred"], z["y_l"], z["eval_pred"], z["y_eval"]
        evaluated_on = str(z["evaluated_on"]) if "evaluated_on" in z.files else "validation"
    v = Variant.from_config(next(s for s in run.config["variants"] if s["name"] == variant))
    idx = [names.index(m) for m in v.machines]
    t = run.tuning[(run.tuning["variant"] == variant) & (run.tuning["fold"] == repeat)]
    epsilons = sorted(t["epsilon"].unique()) if len(t) else list(quantile_grid(dl_pred[idx]))
    q1, q3 = np.percentile(y_val, [25, 75])
    rows = []
    for eps in epsilons:
        pred = aggregate(val_pred[idx], dl_pred[idx], y_l, eps, int(h["alpha"]), dynamic=v.dynamic)
        for label, mask in (("Smallest quarter of trees (Q1)", y_val <= q1), ("Largest quarter of trees (Q4)", y_val >= q3)):
            rows.append({"epsilon": eps, "quartile": label, "RMSE": rmse(y_val[mask], pred[mask]), "evaluated on": evaluated_on,
                         "alpha": alpha_label(int(h["alpha"]), len(idx))})
    return pd.DataFrame(rows)


def fig_rmse_by_quartile_over_epsilon(run: Run, variant: str, repeat: int = 0):
    """RMSE against ε for the smallest and the largest quarter of the trees (two panels: their scales differ).

    Returns None when the run has no saved predictions to compute it from.
    """
    t = rmse_by_quartile_over_epsilon(run, variant, repeat)
    if t is None:
        return None
    plt, _ = style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 2.7))
    colour = style.VARIANT_COLOURS.get(variant, style.BLUE)
    for ax, (label, sub) in zip(axes, t.groupby("quartile", sort=False)):
        ax.plot(sub["epsilon"], sub["RMSE"], marker=style.VARIANT_MARKERS.get(variant, "o"), markersize=4, color=colour)
        style.log_axis(ax, "x"); ax.set_title(label); ax.set_xlabel(labels.EPSILON); style.grid(ax); style.thousands(ax)
    axes[0].set_ylabel(labels.METRICS["RMSE"])
    fig.tight_layout(w_pad=2.0)
    return fig


def fig_bma_weights(run: Run):
    """BMA weight of each underlying model (mean over repeats), one panel per collective."""
    w = bma_weights(run)
    if w.empty:
        return None
    plt, _ = style.apply()
    fig, axes = plt.subplots(1, w.shape[1], figsize=(min(style.FULL_WIDTH, 2.4 * w.shape[1] + 1.2), 0.6 + 0.2 * len(w)), sharey=True, squeeze=False)
    for ax, column in zip(axes[0], w.columns):
        values = w[column]
        present = values.notna()
        bars = ax.barh(np.arange(len(w))[present], values[present], color=style.BASELINE, height=0.66)
        ax.bar_label(bars, labels=[f"{x:.2f}" for x in values[present]], padding=2, fontsize=7, color=style.INK_SECONDARY)
        ax.set_title(BMA_LABELS.get(column, labels.BMA_DEFAULT)); ax.set_xlim(0, 1.12); ax.set_xlabel("BMA weight")
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); style.grid(ax, "x")
    axes[0][0].set_yticks(np.arange(len(w))); axes[0][0].set_yticklabels(w.index); axes[0][0].invert_yaxis()
    fig.tight_layout(w_pad=1.0)
    return fig


# ------------------------------------------------------------------------------------------------
# the notebook
# ------------------------------------------------------------------------------------------------
def results_for_display(table: pd.DataFrame) -> pd.DataFrame:
    """``results_table`` with one column per metric, written as mean ± standard deviation (kg)."""
    out = table[["group", "model"]].rename(columns={"group": "Group", "model": "Model"})
    for k in METRICS:
        out[labels.METRICS[k]] = [f"{m:,.1f} ± {sd:,.1f}" for m, sd in zip(table[f"{k} mean"], table[f"{k} std"])]
    return out


def mae_by_class_for_display(run: Run) -> pd.DataFrame:
    """MAE (kg) of each model in each class of observed AGB: one row per model, classes in increasing order."""
    m = metrics_by_agb_class(run)
    wide = m.pivot(index="model", columns=labels.OBSERVED_AGB_CLASS, values="MAE")
    wide = wide.loc[list(dict.fromkeys(m["model"])), [c for c in AGB_CLASS_LABELS if c in wide.columns]]
    return wide.rename_axis(index="Model", columns=None).reset_index()


def hyperparameters_for_display(table: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Dataset": table["dataset"].map(labels.dataset_label), "COBRA variant": table["variant"].map(labels.variant_label),
                         "Repeat": table["repeat"], labels.EPSILON: [f"{e:.3g}" for e in table["epsilon"]], "α": table["alpha (k/M)"],
                         "Underlying models that must agree": table["alpha"], "Underlying models (M)": table["M"]})
    extra = {"epsilon_at_end_of_grid": "Selected ε at an end of the grid", "test_trees_without_neighbour": "Test trees without a neighbour",
             "test_trees_with_widened_epsilon": "Test trees with a widened ε"}
    for column, label in extra.items():
        if column in table.columns:
            out[label] = ["yes" if v else "no" for v in table[column]] if column == "epsilon_at_end_of_grid" else table[column].astype("Int64")
    return out


def show(table: pd.DataFrame, formats: Optional[Dict[str, str]] = None, precision: int = 2, index: bool = False):
    """A table for display in the notebook: thousands separators, fixed decimals, no row numbers.

    formats : column -> format string such as "{:.1f}"; other float columns get `precision` decimals.
    """
    from IPython.display import HTML

    out = table.copy()
    for column in out.columns:
        fmt = (formats or {}).get(column)
        if fmt is None and pd.api.types.is_float_dtype(out[column]):
            fmt = f"{{:,.{precision}f}}"
        elif fmt is None and pd.api.types.is_integer_dtype(out[column]):
            fmt = "{:,}"
        if fmt is not None:
            out[column] = [fmt.format(x) if pd.notna(x) else "" for x in out[column]]
    return HTML(out.to_html(index=index, border=0, na_rep=""))


GLOSSARY = (
    "| Term | Meaning |\n|---|---|\n"
    "| AGB | above-ground biomass of a tree (kg) |\n"
    "| DBH | diameter at breast height (cm) |\n"
    "| H | total tree height (m) |\n"
    "| RMSE, MAE | root mean squared error and mean absolute error (kg) |\n"
    "| MBE | mean bias error, predicted minus observed (kg); positive means over-estimation |\n"
    "| BMA | Bayesian model averaging of the underlying models (the baseline) |\n"
    "| underlying models | the seven conventional allometric models and five tree-based models that COBRA and BMA combine |\n"
    "| COBRA-conventional | COBRA on the seven conventional allometric models (Experiment 1) |\n"
    "| COBRA-combined | COBRA on all twelve underlying models (Experiment 2) |\n"
    "| δ-COBRA | COBRA on all twelve underlying models with ε adapted to each tree (Experiments 3.1 and 3.2) |\n"
    "| ε, α | COBRA's two hyperparameters: the closeness threshold (kg) and the proportion of models that must agree |\n"
    "| D_k, D_ℓ | the two parts of the training data: D_k fits the underlying models, D_ℓ is searched for neighbours |\n"
    "| repeat | one random draw of training, validation and test data; results are means over the repeats |\n"
)

NOTEBOOK_CELLS = [
    ("md", "# Results\n\nEvery table and figure of the paper, built from the files that `agb-run` wrote. No model is fitted here.\n\n"
           "- Figures and tables marked **(paper)** appear in the manuscript; their files are saved in the `paper/` folder next to this notebook.\n"
           "- Those marked **(extra)** are for checking and are not in the manuscript.\n- To rebuild: `agb-report {dirs}`\n\n"
           "## Terms and abbreviations\n\n" + GLOSSARY),
    ("code", "from pathlib import Path\nimport matplotlib.pyplot as plt\nimport pandas as pd\nfrom IPython.display import display, Markdown\nfrom agb_cobra import labels, report\n"
             "from agb_cobra.data import load_compiled\n\npd.options.display.float_format = '{{:,.2f}}'.format\n"
             "RESULTS = {dirs_list}\nall_runs = report.load_runs(RESULTS)\n"
             "runs = [r for r in all_runs if not r.config.get('held_out')] or all_runs      # random-split runs; grouped-split runs are in section 4\n"
             "PAPER = Path(RESULTS[0]) / 'paper'\nPAPER.mkdir(exist_ok=True)\n\n"
             "def save(fig, name):\n    \"\"\"Save a figure for the paper as PNG and PDF.\"\"\"\n    fig.savefig(PAPER / f'{{name}}.png'); fig.savefig(PAPER / f'{{name}}.pdf')\n\n"
             "def name_of(run):\n    return labels.dataset_label(run.dataset)"),
    ("md", "## What this notebook covers\n\nOne results folder per dataset. The two datasets are:"),
    ("code", "display(report.show(pd.DataFrame([{{'Dataset': v['label'], 'Key in the code': k, 'What it is': v['description']}} for k, v in labels.DATASETS.items()])))\n"
             "display(report.show(pd.DataFrame([{{'Dataset': name_of(r), 'Results folder': r.name, 'Experiments': ', '.join(f\"{{labels.EXPERIMENTS.get(v, v)}} ({{labels.variant_label(v)}})\" for v in r.variants),\n"
             "                       'Repeats': r.fold_metrics['fold'].nunique()}} for r in runs])))\n"
             "for r in runs:\n    if r.note:\n        display(Markdown(f'> **Note on {{name_of(r)}}:** {{r.note}}'))"),

    ("md", "## 1. The data\n\n### 1.1 Number of trees by size and biomass class (paper)\n\n"
           "Number of trees in each class of DBH, H and AGB. A class includes its lower bound and excludes its upper bound."),
    ("code", "data = load_compiled(runs[0].dataset)\ndisplay(Markdown(f'**{{name_of(runs[0])}}** ({{len(data):,}} trees)'))\nfig = report.fig_sample_distribution(data); save(fig, 'sample_distribution')"),
    ("code", "counts = report.sample_counts(data); counts.to_csv(PAPER / 'sample_counts.csv', index=False)\nreport.show(counts, {{'Share of trees (%)': '{{:.1f}}'}})"),
    ("md", "### 1.2 Where the trees were sampled (paper)\n\nOne panel per source database. Each dot is one site: the trees whose latitude and longitude are equal after rounding to 0.1°. All dots are the same size."),
    ("code", "fig = report.fig_sample_map(data); save(fig, 'sample_map')"),

    ("md", "## 2. Results of the experiments\n\n### 2.1 The experiments and their benchmarks side by side (extra)\n\n"
           "For each experiment: the COBRA variant, the BMA baseline on the same underlying models, and the best single underlying model (lowest mean MAE). "
           "Mean ± standard deviation over the repeats, in kg."),
    ("code", "s = report.experiment_summary(runs)\ns.to_csv(PAPER / 'experiment_summary.csv', index=False)\n"
             "show = s[['Experiment', 'Dataset', 'Row', 'Model', 'Underlying models (M)']].copy()\n"
             "for k in ('RMSE', 'MAE', 'MBE'):\n    show[labels.METRICS[k]] = [f'{{m:,.1f}} ± {{sd:,.1f}}' for m, sd in zip(s[f'{{k}} mean'], s[f'{{k}} std'])]\n"
             "report.show(show)"),
    ("md", "### 2.2 Every model, per dataset (paper: the results tables; the figure is extra)\n\n"
           "Each point is the mean over the repeats and the bar is one standard deviation. RMSE and MAE are on a logarithmic axis. "
           "COBRA variants are in colour, the BMA baseline in dark grey, the underlying models in mid grey. The underlying models are the ones "
           "COBRA and BMA combine: they are fitted on D_k and are the same fitted models in every experiment of a dataset."),
    ("code", "for run in runs:\n    display(Markdown(f'**{{name_of(run)}}**'))\n    fig = report.fig_model_comparison(run); save(fig, f'model_comparison_{{run.dataset}}'); display(fig); plt.close(fig)\n"
             "    t = report.results_table(run)\n"
             "    (PAPER / f'results_{{run.dataset}}.tex').write_text(report.results_table_latex(t, "
             "f'Performance on the {{name_of(run).lower()}}: mean $\\\\pm$ standard deviation over the repeats of RMSE, MAE and MBE (kg). The underlying models are the members of the collectives, fitted on $D_k$, and are the same fitted models in every experiment', f'tab:results_{{run.dataset}}'))\n"
             "    display(report.show(report.results_for_display(t)))"),
    ("md", "### 2.3 Selected hyperparameters (paper)\n\nThe search is the same for every experiment and repeat. This is the ε (kg) and α it selected. "
           "α is written as in Biau et al. (2016): k/M means that at least k of the M underlying models must agree.\n\n"
           "The last columns are checks. *Selected ε at an end of the grid* should be \"no\": \"yes\" would mean that the best candidate was the largest or smallest "
           "value tried, so a better one might lie beyond. *Test trees without a neighbour* counts the test trees for which COBRA found no tree "
           "in D_ℓ and therefore predicted 0. *Test trees with a widened ε* applies to δ-COBRA only."),
    ("code", "h = report.selected_hyperparameters(runs)\n(PAPER / 'hyperparameters_selected.tex').write_text(report.selected_hyperparameters_latex(h, "
             "'Selected hyperparameters per repeat for each COBRA variant; $\\\\alpha$ is the proportion of the $M$ underlying models that must agree', 'tab:hyperparameters_selected'))\n"
             "report.show(report.hyperparameters_for_display(h))"),
    ("md", "### 2.4 BMA weights (extra)\n\nWeight given by BMA to each underlying model, mean over the repeats. The weights of a panel sum to one. "
           "A weight near one means that BMA is in effect selecting that single model."),
    ("code", "for run in runs:\n    fig = report.fig_bma_weights(run)\n    if fig is None:\n        print(name_of(run), ': no BMA weights recorded')\n    else:\n        display(Markdown(f'**{{name_of(run)}}**')); save(fig, f'bma_weights_{{run.dataset}}'); display(fig); plt.close(fig)"),

    ("md", "## 3. Where the error comes from\n\n### 3.1 Error by size of tree (paper)\n\n"
           "Left: MAE in each class of observed AGB (logarithmic axis). Right: MBE in each class as a percentage of the mean observed AGB of the class. "
           "Test predictions of all repeats together. COBRA variants in colour; three underlying models (GBDT, Random Forest, Multiple-log-DBH) in grey for reference."),
    ("code", "for run in runs:\n    display(Markdown(f'**{{name_of(run)}}**'))\n    fig = report.fig_error_vs_size(run); save(fig, f'error_vs_size_{{run.dataset}}'); display(fig); plt.close(fig)\n"
             "    display(Markdown('MAE (kg) by class of observed AGB (kg):')); display(report.show(report.mae_by_class_for_display(run), precision=1))"),
    ("md", "### 3.2 Observed against predicted AGB (paper)\n\nEach dot is one test tree, all repeats together. The grey area is the smallest convex polygon that contains all the dots; "
           "the dashed line is where predicted equals observed. Linear axes, as in the manuscript."),
    ("code", "for run in runs:\n    display(Markdown(f'**{{name_of(run)}}**')); fig = report.fig_observed_vs_predicted(run); save(fig, f'observed_vs_predicted_{{run.dataset}}'); display(fig); plt.close(fig)"),
    ("md", "The same on logarithmic axes, which show the small trees **(extra)**:"),
    ("code", "for run in runs:\n    display(Markdown(f'**{{name_of(run)}}**')); fig = report.fig_observed_vs_predicted(run, log_axes=True); save(fig, f'observed_vs_predicted_log_{{run.dataset}}'); display(fig); plt.close(fig)"),
    ("md", "### 3.3 Effect of ε on small and large trees (paper)\n\nRMSE for the smallest and the largest quarter of the trees as ε grows, at the α selected in the first repeat. "
           "It is computed from the saved predictions of the underlying models, so it is only drawn for runs that saved them."),
    ("code", "for run in runs:\n    for v in run.variants:\n        fig = report.fig_rmse_by_quartile_over_epsilon(run, v)\n        if fig is None:\n            print(f'{{name_of(run)}}, {{labels.variant_label(v)}}: no saved predictions of the underlying models, so this figure cannot be drawn')\n            continue\n"
             "        t = report.rmse_by_quartile_over_epsilon(run, v)\n"
             "        display(Markdown(f\"**{{name_of(run)}}, {{labels.variant_label(v)}}** (α = {{t['alpha'].iloc[0]}}; {{t['evaluated on'].iloc[0]}} set of the first repeat)\"))\n"
             "        save(fig, f'rmse_by_quartile_{{run.dataset}}_{{v}}'); display(fig); plt.close(fig)"),
    ("md", "### 3.4 The hyperparameter search (extra)\n\nValidation MAE for every candidate ε and α in the first repeat. Only drawn for runs that recorded the search."),
    ("code", "for run in runs:\n    fig = report.fig_tuning_curves(run)\n    if fig is None:\n        print(f'{{name_of(run)}}: this results folder has no record of the search, so there is nothing to draw')\n    else:\n"
             "        display(Markdown(f'**{{name_of(run)}}**')); save(fig, f'tuning_curves_{{run.dataset}}'); display(fig); plt.close(fig)"),

    ("md", "## 4. Out-of-domain evaluation: grouped splits (paper)\n\nError when whole sites, ecoregions, biomes or databases are held out of training, computed over all held-out trees, "
           "next to the same model's error under the random splits. `MAE / random` is the ratio between the two: 1 means no loss, 2 means the error doubles.\n\n"
           "Filled in once the grouped runs exist: `agb-run <config> --held-out site` (and `ecoregion`, `biome`, `database`), then pass those folders to `agb-report` together with the random-split folder."),
    ("code", "g = report.grouped_split_table(all_runs)\nif g['scheme'].nunique() > 1:\n    g.to_csv(PAPER / 'grouped_splits.csv', index=False)\n    display(report.show(g))\nelse:\n    print('No grouped-split results were passed to this notebook.')"),

    ("md", "## 5. Computational cost (paper)\n\nWall-clock time on the computer described below, median over the repeats.\n\n"
           "- **Trees used to fit**: the number of trees the fitting step works on.\n- **Fit (s)**: seconds to fit, once.\n- **Predict (ms per tree)**: time to predict the test set divided by the number of test trees.\n\n"
           "What is timed depends on the row:\n\n"
           "| Row | Fit | Predict |\n|---|---|---|\n"
           "| An underlying model | training the model on D_k | the model's own prediction |\n"
           "| BMA | estimating the weights on D_ℓ | the weighted average of the underlying models' predictions |\n"
           "| A COBRA variant | the search over ε and α on the validation set | finding the neighbours in D_ℓ and averaging them |\n\n"
           "The BMA and COBRA rows do not include the time of their underlying models. The full cost of using either is its own row plus the rows of the underlying models it combines."),
    ("code", "import json\nfor run in runs:\n    c = report.cost_table(run)\n    if c.empty:\n        print(f'{{name_of(run)}}: no cost was recorded for this results folder')\n        continue\n"
             "    (PAPER / f'cost_{{run.dataset}}.tex').write_text(report.cost_table_latex(c, f'Computational cost on the {{name_of(run).lower()}}: wall-clock time, median over the repeats', f'tab:cost_{{run.dataset}}'))\n"
             "    display(Markdown(f'**{{name_of(run)}}**')); display(report.show(c.rename(columns={{'group': 'Group', 'model': 'Model'}}), {{'Predict (ms per tree)': '{{:.3f}}'}}))\n"
             "env = runs[0].dir / 'environment.json'\nif env.exists():\n    display(pd.Series(json.loads(env.read_text()), name='Computer and software').to_frame())"),
]


def build_notebook(results_dirs: Sequence[Path], out: Optional[Path] = None, execute: bool = True) -> Path:
    """Write (and by default run) the results notebook for one or more results folders."""
    import nbformat

    dirs = [str(Path(d).resolve()) for d in results_dirs]
    out = Path(out) if out is not None else Path(dirs[0]) / "results.ipynb"
    fill = {"dirs": " ".join(dirs), "dirs_list": repr(dirs)}
    nb = nbformat.v4.new_notebook()
    for kind, text in NOTEBOOK_CELLS:
        text = text.format(**fill) if kind == "code" or "{dirs}" in text else text
        nb.cells.append(nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text))
    nbformat.write(nb, out)
    if execute:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
        nbformat.write(nb, out)
    return out
