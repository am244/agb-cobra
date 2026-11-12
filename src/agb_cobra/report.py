"""Every table and figure of the paper, from the files a run writes.

``agb-run`` writes plain files into a results folder (fold_metrics.csv, hyperparameters.csv,
tuning.csv, predictions_*.npz, tree_descriptors.csv, checkpoints/). The functions here read
those files and return a table (DataFrame, with a LaTeX writer) or a matplotlib figure.
``build_notebook`` writes and runs a notebook that calls them in the order of the paper and
saves the paper's files into ``<results folder>/paper/``.

Nothing here fits a model; a table or figure can be regenerated in seconds.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .cobra import aggregate
from .config import ALLOMETRIC_MACHINES, DISPLAY_NAMES, ML_MACHINES
from .evaluation import METRICS, mae, mbe, rmse

# Okabe-Ito palette (distinguishable with colour-vision deficiency)
PALETTE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
           "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
VARIANT_LABELS = {"cobra_conventional": "COBRA-conventional", "cobra_combined": "COBRA-combined",
                  "delta_cobra": r"$\delta$-COBRA", "delta_cobra_expanded": r"$\delta$-COBRA"}
VARIANT_COLOURS = {"cobra_conventional": PALETTE["orange"], "cobra_combined": PALETTE["sky"],
                   "delta_cobra": PALETTE["vermillion"], "delta_cobra_expanded": PALETTE["vermillion"]}
AGB_CLASSES = [0, 10, 100, 1000, 10000, np.inf]
AGB_CLASS_LABELS = ["<10", "10-100", "100-1,000", "1,000-10,000", ">10,000"]
DBH_CLASSES = [1, 10, 20, 40, 60, 100, np.inf]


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


BMA_LABELS = {"cobra_conventional": "BMA (conventional models)", "cobra_combined": "BMA (all models)"}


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
    for group, names in [("Conventional allometric models", ALLOMETRIC_MACHINES), ("Tree-based machine learning models", ML_MACHINES)]:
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
            rows.append(row("Bayesian model averaging", BMA_LABELS.get(v, "BMA (all models)"), sub))
    for v in run.variants:
        rows.append(row("COBRA variants", VARIANT_LABELS.get(v, v), fm[(fm["variant"] == v) & (fm["model"] == "cobra")]))
    return pd.DataFrame(rows)


SPLIT_LABELS = {None: "Random (reference)", "site": "Site held out", "ecoregion": "Ecoregion held out",
                "biome": "Biome held out", "database": "Database held out"}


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
            for column, label in (("cobra", variant), ("bma", BMA_LABELS.get(variant))):
                if label is None or column not in pred:
                    continue
                row = {"dataset": run.dataset, "scheme": SPLIT_LABELS.get(scheme, scheme), "model": label,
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
    """Seconds to fit and milliseconds to predict one tree, per model: median over repeats.

    Machines: fitting on D_k of the final refit (reference variant). COBRA variants: the whole
    hyperparameter search, and aggregation of the test set. BMA: the EM algorithm on D_l.
    """
    if run.cost is None:
        return pd.DataFrame()
    c = run.cost.copy()
    c["predict_ms_per_tree"] = 1000 * c["predict_s"] / c["n_predict"]
    ref = reference_variant(run)
    rows = []
    for m in ALLOMETRIC_MACHINES + ML_MACHINES:
        sub = c[(c["model"] == m) & (c["variant"] == ref)]
        if not sub.empty:
            rows.append({"model": DISPLAY_NAMES[m], "trees fitted on": int(sub["n_fit"].median()), "fit (s)": sub["fit_s"].median(), "predict (ms per tree)": sub["predict_ms_per_tree"].median()})
    for v in [v for v in run.variants if v in BMA_LABELS] or [ref]:
        sub = c[(c["model"] == "bma") & (c["variant"] == v)]
        if not sub.empty:
            rows.append({"model": BMA_LABELS.get(v, "BMA (all models)"), "trees fitted on": int(sub["n_fit"].median()), "fit (s)": sub["fit_s"].median(), "predict (ms per tree)": sub["predict_ms_per_tree"].median()})
    for v in run.variants:
        sub = c[(c["model"] == "cobra") & (c["variant"] == v)]
        if not sub.empty:
            rows.append({"model": VARIANT_LABELS.get(v, v), "trees fitted on": int(sub["n_fit"].median()), "fit (s)": sub["fit_s"].median(), "predict (ms per tree)": sub["predict_ms_per_tree"].median()})
    return pd.DataFrame(rows)


def cost_table_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{l r r r}", "\\toprule",
             "\\textbf{Model} & \\textbf{Trees used to fit} & \\textbf{Fit (s)} & \\textbf{Predict (ms per tree)} \\\\", "\\midrule"]
    for _, r in table.iterrows():
        lines.append(f"{r['model']} & {int(r['trees fitted on']):,} & {r['fit (s)']:.2f} & {r['predict (ms per tree)']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(lines)


def bma_weights(run: Run) -> pd.DataFrame:
    """BMA weight of each machine, mean over repeats, one column per collective."""
    if run.bma_weights is None or run.bma_weights.empty:
        return pd.DataFrame()
    w = run.bma_weights.groupby(["variant", "model"], sort=False)["weight"].mean().unstack("variant")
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
            lines.append(f"{r['model']} & " + " & ".join(cells) + " \\\\")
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
    return h[["dataset", "variant", "repeat", "epsilon", "alpha (k/M)", "alpha", "M"]]


def alpha_label(count: int, n_machines: int) -> str:
    """alpha as a proportion of the machines: 1/M, 2/M, ..., and 1 when all machines must agree."""
    return "1" if count == n_machines else f"{count}/M"


def selected_hyperparameters_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{l c c c}", "\\toprule",
             "\\textbf{Variant} & \\textbf{Repeat} & $\\epsilon$ (kg) & $\\alpha$ \\\\"]
    for (dataset, variant), sub in table.groupby(["dataset", "variant"], sort=False):
        lines.append("\\midrule")
        for n, (_, r) in enumerate(sub.iterrows()):
            name = f"{VARIANT_LABELS.get(variant, variant)} ({dataset})" if n == 0 else ""
            lines.append(f"{name} & {int(r['repeat'])} & {r['epsilon']:.3g} & ${r['alpha (k/M)']}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(lines)


def metrics_by_agb_class(run: Run, models: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """MAE and relative bias by class of true AGB, test predictions pooled over repeats.

    models : label -> "variant:column", e.g. {"delta-COBRA": "delta_cobra:cobra", "GBDT": "delta_cobra:boosting_regressor"}
    """
    models = models or default_models(run)
    rows = []
    for label, spec in models.items():
        variant, column = spec.split(":")
        p = run.predictions(variant)
        cls = pd.cut(p["y"], AGB_CLASSES, labels=AGB_CLASS_LABELS, right=False)
        for c, sub in p.groupby(cls, observed=True):
            rows.append({"model": label, "AGB class (kg)": c, "n": len(sub), "MAE": mae(sub["y"], sub[column]),
                         "MBE": mbe(sub["y"], sub[column]), "MBE % of mean AGB": 100 * mbe(sub["y"], sub[column]) / sub["y"].mean()})
    return pd.DataFrame(rows)


def default_models(run: Run) -> Dict[str, str]:
    """The COBRA variants of the run plus three representative machines (as in the paper's error-versus-size figure)."""
    models = {VARIANT_LABELS.get(v, v): f"{v}:cobra" for v in run.variants}
    widest = max(run.variants, key=lambda v: run.fold_metrics[run.fold_metrics["variant"] == v]["model"].nunique())
    have = set(run.fold_metrics[run.fold_metrics["variant"] == widest]["model"])
    for m in ("boosting_regressor", "random_forest", "multiple_1"):
        if m in have:
            models[DISPLAY_NAMES[m]] = f"{widest}:{m}"
    return models


def sample_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Number of trees by DBH class (rows) and AGB range (columns)."""
    dbh = pd.cut(data["DBH_cm"], DBH_CLASSES, right=False, labels=["1-10", "10-20", "20-40", "40-60", "60-100", ">100"])
    agb = pd.cut(data["AGB_kg"], AGB_CLASSES, right=False, labels=AGB_CLASS_LABELS)
    return pd.crosstab(dbh, agb, margins=True, margins_name="Total", dropna=False)


# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
                                "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def fig_sample_distribution(data: pd.DataFrame):
    """Tree size and biomass of the sample: DBH against AGB (log scales) with the two distributions in the margins."""
    plt = _plt()
    fig = plt.figure(figsize=(6.2, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1.1), height_ratios=(1.1, 4), wspace=0.04, hspace=0.04)
    ax, top, right = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 1])
    x, y = data["DBH_cm"].to_numpy(float), data["AGB_kg"].to_numpy(float)
    ok = (x > 0) & (y > 0)
    hb = ax.hexbin(x[ok], y[ok], xscale="log", yscale="log", gridsize=45, bins="log", cmap="viridis", mincnt=1, linewidths=0)
    ax.set_xlabel("Diameter at breast height (cm)")
    ax.set_ylabel("Above-ground biomass (kg)")
    xb = np.logspace(np.log10(x[ok].min()), np.log10(x[ok].max()), 40)
    yb = np.logspace(np.log10(y[ok].min()), np.log10(y[ok].max()), 40)
    top.hist(x[ok], bins=xb, color=PALETTE["blue"])
    top.set_xscale("log"); top.set_xlim(ax.get_xlim()); top.tick_params(labelbottom=False); top.set_ylabel("Trees")
    right.hist(y[ok], bins=yb, orientation="horizontal", color=PALETTE["blue"])
    right.set_yscale("log"); right.set_ylim(ax.get_ylim()); right.tick_params(labelleft=False); right.set_xlabel("Trees")
    cax = ax.inset_axes([0.05, 0.9, 0.38, 0.03])
    fig.colorbar(hb, cax=cax, orientation="horizontal", label="Trees per cell")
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


def fig_sample_map(data: pd.DataFrame, coastline: Optional[Path] = None):
    """Sample locations by source database; marker area grows with the number of trees at a location."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    coastline = Path(coastline) if coastline is not None else find_land_shapefile()
    if coastline is not None and coastline.exists():
        try:                                   # land outline (Natural Earth 1:110m), drawn with pyshp
            import shapefile

            for shape in shapefile.Reader(str(coastline)).shapes():
                pts = np.asarray(shape.points)
                bounds = list(shape.parts) + [len(pts)]
                for i, j in zip(bounds[:-1], bounds[1:]):
                    ax.fill(pts[i:j, 0], pts[i:j, 1], facecolor="#eeeeee", edgecolor="#bbbbbb", linewidth=0.3, zorder=0)
        except ImportError:
            pass
    names = {"baad": "BAAD", "chave_df": "Chave et al. (2014)", "FIA_df": "Legacy Tree Data", "sch_df": "Schepaschenko et al. (2017)"}
    colours = [PALETTE["vermillion"], PALETTE["green"], PALETTE["blue"], PALETTE["orange"]]
    for (db, sub), c in zip(data.groupby("database"), colours):
        n = sub.groupby(["longitude", "latitude"]).size().reset_index(name="n")
        ax.scatter(n["longitude"], n["latitude"], s=4 + 6 * np.sqrt(n["n"]), color=c, alpha=0.6, linewidths=0, label=names.get(db, db))
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 85); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(frameon=False, fontsize=7, loc="lower left", markerscale=0.6)
    return fig


def fig_error_vs_size(run: Run, models: Optional[Dict[str, str]] = None):
    """MAE (log scale) and bias as a percentage of the class mean, by class of true AGB."""
    plt = _plt()
    t = metrics_by_agb_class(run, models)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3))
    colours = [PALETTE["orange"], PALETTE["sky"], PALETTE["vermillion"], PALETTE["black"], PALETTE["green"], PALETTE["purple"]]
    markers = ["o", "s", "D", "^", "v", "x"]
    for (label, sub), c, mk in zip(t.groupby("model", sort=False), colours, markers):
        axes[0].plot(sub["AGB class (kg)"].astype(str), sub["MAE"], marker=mk, color=c, label=label, linewidth=1.2, markersize=4)
        axes[1].plot(sub["AGB class (kg)"].astype(str), sub["MBE % of mean AGB"], marker=mk, color=c, linewidth=1.2, markersize=4)
    axes[0].set_yscale("log"); axes[0].set_ylabel("Mean absolute error (kg)"); axes[1].set_ylabel("Mean bias (% of class mean AGB)")
    axes[1].axhline(0, color="#999999", linewidth=0.6)
    for ax in axes:
        ax.set_xlabel("True AGB (kg)"); ax.tick_params(axis="x", labelsize=7)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def fig_actual_vs_predicted(run: Run):
    """Observed against predicted AGB for each COBRA variant, test predictions pooled over repeats."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(run.variants), figsize=(3.1 * len(run.variants), 3), sharex=True, sharey=True, squeeze=False)
    for ax, v in zip(axes[0], run.variants):
        p = run.predictions(v)
        ok = (p["y"] > 0) & (p["cobra"] > 0)
        ax.scatter(p["y"][ok], p["cobra"][ok], s=3, alpha=0.3, color=VARIANT_COLOURS.get(v, PALETTE["blue"]), linewidths=0)
        lim = [p["y"][ok].min(), p["y"][ok].max()]
        ax.plot(lim, lim, color="black", linewidth=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(VARIANT_LABELS.get(v, v), fontsize=9); ax.set_xlabel("Observed AGB (kg)")
    axes[0][0].set_ylabel("Predicted AGB (kg)")
    fig.tight_layout()
    return fig


def fig_tuning_curves(run: Run):
    """Validation MAE against epsilon for every alpha, one panel per variant (repeat 1, selected D_k share)."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(run.variants), figsize=(3.3 * len(run.variants), 3), squeeze=False)
    for ax, v in zip(axes[0], run.variants):
        t = run.tuning[(run.tuning["variant"] == v) & (run.tuning["fold"] == run.tuning["fold"].min())]
        if t.empty:
            ax.set_title(f"{VARIANT_LABELS.get(v, v)}: no tuning record", fontsize=9)
            continue
        best = t.loc[t["MAE"].idxmin()]
        t = t[t["machine_fraction"] == best["machine_fraction"]]
        for alpha, sub in t.groupby("alpha"):
            sub = sub.sort_values("epsilon")
            ax.plot(sub["epsilon"], sub["MAE"], marker="o", markersize=3, linewidth=1, label=f"alpha = {alpha}")
        ax.scatter([best["epsilon"]], [best["MAE"]], s=60, facecolors="none", edgecolors="black", zorder=5)
        ax.set_xscale("log"); ax.set_xlabel("epsilon (kg)"); ax.set_title(VARIANT_LABELS.get(v, v), fontsize=9)
    axes[0][0].set_ylabel("Validation MAE (kg)")
    if axes[0][-1].get_legend_handles_labels()[0]:
        axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def rmse_by_quartile_over_epsilon(run: Run, variant: str, repeat: int = 0) -> pd.DataFrame:
    """Validation RMSE of the first and fourth quartile of true AGB for each candidate epsilon.

    Recomputed from the checkpointed machine predictions (no model is fitted), at the selected alpha
    and D_k share of that repeat.
    """
    h = run.hyperparameters[(run.hyperparameters["variant"] == variant) & (run.hyperparameters["fold"] == repeat)].iloc[0]
    f = run.dir / "checkpoints" / f"machines_tune_repeat{repeat}_share{h['machine_fraction']}.npz"
    with np.load(f) as z:
        names = [str(n) for n in z["machines"]]
        dl_pred, y_l, val_pred, y_val = z["dl_pred"], z["y_l"], z["eval_pred"], z["y_eval"]
    spec = next(v for v in run.config["variants"] if v["name"] == variant)
    from .experiment import Variant

    v = Variant.from_config(spec)
    idx = [names.index(m) for m in v.machines]
    t = run.tuning[(run.tuning["variant"] == variant) & (run.tuning["fold"] == repeat) & (run.tuning["machine_fraction"] == h["machine_fraction"])]
    q1, q3 = np.percentile(y_val, [25, 75])
    rows = []
    for eps in sorted(t["epsilon"].unique()):
        pred = aggregate(val_pred[idx], dl_pred[idx], y_l, eps, int(h["alpha"]), dynamic=v.dynamic)
        for label, mask in (("Q1 (smallest trees)", y_val <= q1), ("Q4 (largest trees)", y_val >= q3)):
            rows.append({"epsilon": eps, "quartile": label, "RMSE": rmse(y_val[mask], pred[mask])})
    return pd.DataFrame(rows)


def fig_rmse_by_quartile_over_epsilon(run: Run, variant: str, repeat: int = 0):
    plt = _plt()
    t = rmse_by_quartile_over_epsilon(run, variant, repeat)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, (label, sub) in zip(axes, t.groupby("quartile")):
        ax.plot(sub["epsilon"], sub["RMSE"], marker="o", markersize=3, color=PALETTE["blue"])
        ax.set_xscale("log"); ax.set_title(label, fontsize=9); ax.set_xlabel("epsilon (kg)"); ax.set_ylabel("Validation RMSE (kg)")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------
# the notebook
# ------------------------------------------------------------------------------------------------
NOTEBOOK_CELLS = [
    ("md", "# Results\n\nEvery table and figure of the paper, regenerated from the files written by `agb-run`. "
           "No model is fitted here. The paper's files are saved to the `paper/` folder next to this notebook.\n\n"
           "To rebuild: `agb-report {dirs}`"),
    ("code", "from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display\nfrom agb_cobra import report\n"
             "from agb_cobra.data import load_compiled\n\nRESULTS = {dirs_list}\nruns = report.load_runs(RESULTS)\n"
             "all_runs = runs\nif any(not r.config.get('held_out') for r in runs):\n    runs = [r for r in all_runs if not r.config.get('held_out')]   # the grouped-split runs are shown in section 2b\n"
             "PAPER = Path(RESULTS[0]) / 'paper'\nPAPER.mkdir(exist_ok=True)\n"
             "def save(fig, name):\n    fig.savefig(PAPER / f'{{name}}.png'); fig.savefig(PAPER / f'{{name}}.pdf')\n"
             "for r in runs:\n    print(r.name, '|', r.dataset, '|', r.variants, ('| NOTE: ' + r.note) if r.note else '')"),
    ("md", "## 1. The data (Section 3.1)\n\nTree size and biomass of the sample, the same counts as a table, and the map of sample locations."),
    ("code", "data = load_compiled(runs[0].dataset)\nfig = report.fig_sample_distribution(data); save(fig, 'sample_distribution')\n"
             "counts = report.sample_counts(data); counts.to_csv(PAPER / 'sample_counts.csv'); counts"),
    ("code", "fig = report.fig_sample_map(data); save(fig, 'sample_map')"),
    ("md", "## 2. Main results (Section 4)\n\nOne table per dataset: every underlying estimator and every COBRA variant, mean ± standard deviation over the three repeats (kg). MBE is predicted minus observed."),
    ("code", "for run in runs:\n    t = report.results_table(run)\n    (PAPER / f'results_{{run.dataset}}.tex').write_text(report.results_table_latex(t, "
             "f'Performance on the {{run.dataset}} dataset: mean $\\\\pm$ standard deviation over the three repeats of RMSE, MAE and MBE (kg). The underlying estimators are the members of the collectives, fitted on $D_k$, and are the same fitted models in every experiment', f'tab:results_{{run.dataset}}'))\n"
             "    print(run.dataset); display(t.round(2))"),
    ("md", "## 2b. Out-of-domain evaluation: grouped splits\n\nError when whole sites, ecoregions, biomes or databases are held out of training, "
           "pooled over all held-out trees, and its ratio to the error under the random splits. Empty until the grouped runs (`agb-run <config> --held-out site`, ...) are passed to `agb-report`."),
    ("code", "g = report.grouped_split_table(all_runs)\nif len(g):\n    g.to_csv(PAPER / 'grouped_splits.csv', index=False)\ng.round(2)"),
    ("md", "## 3. Selected hyperparameters\n\nThe search is the same for every variant and repeat; this is what it selected."),
    ("code", "h = report.selected_hyperparameters(runs)\n(PAPER / 'hyperparameters_selected.tex').write_text(report.selected_hyperparameters_latex(h, "
             "'Selected hyperparameters per repeat for each COBRA variant; $\\\\alpha$ is the proportion of the $M$ machines that must agree', 'tab:hyperparameters_selected'))\nh"),
    ("md", "## 3b. Bayesian model averaging: the weights\n\nWeight of each underlying model in the BMA baseline (mean over repeats). Weights concentrated on one model mean BMA is in effect choosing that model."),
    ("code", "for run in runs:\n    display(report.bma_weights(run).round(3))"),
    ("md", "## 3c. Computational cost\n\nSeconds to fit and milliseconds to predict one tree, median over repeats. For the COBRA variants, fitting is the whole hyperparameter search."),
    ("code", "for run in runs:\n    c = report.cost_table(run)\n    if len(c):\n        (PAPER / f'cost_{{run.dataset}}.tex').write_text(report.cost_table_latex(c, f'Computational cost on the {{run.dataset}} dataset', f'tab:cost_{{run.dataset}}'))\n        display(c.round(3))\n(runs[0].dir / 'environment.json').read_text() if (runs[0].dir / 'environment.json').exists() else 'no environment record'"),
    ("md", "## 4. Error by tree size\n\nMean absolute error and relative bias by class of true AGB, test predictions pooled over repeats."),
    ("code", "for run in runs:\n    fig = report.fig_error_vs_size(run); save(fig, f'error_vs_size_{{run.dataset}}')\n"
             "report.metrics_by_agb_class(runs[0]).pivot(index='AGB class (kg)', columns='model', values='MAE').round(1)"),
    ("md", "## 5. Observed against predicted"),
    ("code", "for run in runs:\n    fig = report.fig_actual_vs_predicted(run); save(fig, f'actual_vs_predicted_{{run.dataset}}')"),
    ("md", "## 6. Context (not in the paper)\n\nHow the validation error moves with ε for each α, and how ε affects the smallest and largest trees differently."),
    ("code", "for run in runs:\n    fig = report.fig_tuning_curves(run); save(fig, f'tuning_curves_{{run.dataset}}')"),
    ("code", "run = runs[0]\nfor v in run.variants:\n    try:\n        fig = report.fig_rmse_by_quartile_over_epsilon(run, v); fig.suptitle(v, fontsize=9); save(fig, f'rmse_by_quartile_{{v}}')\n"
             "    except FileNotFoundError:\n        print(v, ': checkpoints not available')"),
    ("code", "pd.concat([r.fold_metrics.assign(dataset=r.dataset) for r in runs]).query(\"model == 'cobra'\").round(2)"),
]


def build_notebook(results_dirs: Sequence[Path], out: Optional[Path] = None, execute: bool = True) -> Path:
    """Write (and by default run) the results notebook for one or more results folders."""
    import nbformat

    dirs = [str(Path(d).resolve()) for d in results_dirs]
    out = Path(out) if out is not None else Path(dirs[0]) / "results.ipynb"
    fill = {"dirs": " ".join(dirs), "dirs_list": repr(dirs)}
    nb = nbformat.v4.new_notebook()
    for kind, text in NOTEBOOK_CELLS:
        text = text.format(**fill)
        nb.cells.append(nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text))
    nbformat.write(nb, out)
    if execute:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
        nbformat.write(nb, out)
    return out
