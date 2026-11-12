"""Command-line entry points: agb-data, agb-run, agb-report, agb-tables, agb-make-splits."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import __version__
from .checkpoint import Checkpoint, fingerprint
from .config import CONFIG_DIR, GROUPED_SPLIT_LEVELS, RANDOM_SEED, RESULTS_DIR, set_global_seed
from .data import describe_grouped_splits, load_dataset, load_splits, make_grouped_splits, make_outer_splits, save_splits
from .data.splits import test_set_overlap
from .evaluation import summarise, to_latex
from .cost import environment_info
from .experiment import Variant, bma_weight_table, cost_table, hyperparameter_table, results_table, run_experiment


def make_splits() -> None:
    ap = argparse.ArgumentParser(description="Write the outer train/validation/test splits as JSON.")
    ap.add_argument("--dataset", default="harvest", help="'harvest' (destructive harvest dataset), 'expanded' (the same plus the very large trees), or a CSV path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--held-out", choices=sorted(GROUPED_SPLIT_LEVELS), default=None,
                    help="write grouped splits that hold out whole groups at this level (default: random splits)")
    a = ap.parse_args()
    X, y = load_dataset(a.dataset)
    splits = make_grouped_splits(X, y, a.held_out) if a.held_out else make_outer_splits(y)
    save_splits(splits, a.out)
    print(f"wrote {len(splits)} splits to {a.out}")
    if a.held_out:
        print(describe_grouped_splits(X, splits, a.held_out).to_string(index=False))
    else:
        print(test_set_overlap(splits).to_string(index=False))


def run_experiment_cli() -> None:
    ap = argparse.ArgumentParser(
        description="Run the experiments described in a YAML config. Safe to interrupt: running the same "
                    "command again continues from the last finished piece.")
    ap.add_argument("config", type=Path, help=f"YAML file, e.g. one of {sorted(p.name for p in CONFIG_DIR.glob('*.yaml'))}")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="subset of outer repeats (default: all)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/<config name>)")
    ap.add_argument("--n-jobs", type=int, default=None, help="threads given to each model (changes results in the last decimals)")
    ap.add_argument("--parallel-folds", type=int, default=1,
                    help="number of repeats (or folds) run at the same time, each in its own process; results are unchanged")
    ap.add_argument("--fresh", action="store_true", help="discard the checkpoints in the output folder and start again")
    ap.add_argument("--no-report", action="store_true", help="do not build the results notebook at the end")
    ap.add_argument("--held-out", choices=sorted(GROUPED_SPLIT_LEVELS), default=None,
                    help="out-of-domain evaluation: hold out whole groups at this level instead of random splits "
                         "(results go to results/<config name>_held_out_<level>)")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    held_out = a.held_out or cfg.get("held_out")
    if held_out and cfg.get("splits"):
        raise SystemExit("give either a splits file or --held-out, not both")
    cfg["held_out"] = held_out                                     # recorded in config_used.json and the checkpoint
    out = a.out or RESULTS_DIR / (a.config.stem + (f"_held_out_{held_out}" if held_out else ""))
    out.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("random_state", RANDOM_SEED))
    set_global_seed(seed)
    X, y = load_dataset(cfg["dataset"])
    if held_out:
        splits = make_grouped_splits(X, y, held_out, random_state=seed)
        describe_grouped_splits(X, splits, held_out).to_csv(out / "grouped_splits.csv", index=False)
    else:
        splits = load_splits(Path(cfg["splits"])) if cfg.get("splits") else make_outer_splits(y, random_state=seed)
    variants = [Variant.from_config(v) for v in cfg["variants"]]

    ckpt_dir = out / "checkpoints"
    if a.fresh and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    checkpoint = Checkpoint(ckpt_dir, fingerprint(cfg, y, splits, __version__, X))
    tracker = _start_energy_tracker(out)
    try:
        results = run_experiment(X, y, splits, variants, folds=a.folds, random_state=seed, n_jobs=a.n_jobs, checkpoint=checkpoint,
                                 parallel_folds=a.parallel_folds)
    finally:
        if tracker is not None:
            tracker.stop()
    write_outputs(results, variants, out, cfg, X)
    if not a.no_report:
        from .report import build_notebook
        path = build_notebook([out])
        print(f"\nresults notebook: {path}")


def _start_energy_tracker(out: Path):
    """Energy use and CO2-equivalent of the run with CodeCarbon, if it is installed (pip install codecarbon).

    Each session of an interrupted run appends one line to ``emissions.csv``; the total is their sum.
    """
    try:
        from codecarbon import EmissionsTracker
    except ImportError:
        print("codecarbon is not installed: energy use is not recorded (pip install codecarbon)")
        return None
    tracker = EmissionsTracker(output_dir=str(out), output_file="emissions.csv", log_level="error", save_to_file=True)
    tracker.start()
    return tracker


def write_outputs(results, variants, out: Path, cfg, X: pd.DataFrame) -> None:
    """Everything the results notebook reads, as plain CSV / npz files in the results folder."""
    folds = results_table(results)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    hyperparameter_table(results).to_csv(out / "hyperparameters.csv", index=False)
    cost_table(results).to_csv(out / "cost.csv", index=False)
    bma_weight_table(results).to_csv(out / "bma_weights.csv", index=False)
    (out / "environment.json").write_text(json.dumps(environment_info(), indent=2, default=str))
    pd.concat([r.tuning for r in results], ignore_index=True).to_csv(out / "tuning.csv", index=False)
    for r in results:
        np.savez_compressed(out / f"predictions_{r.variant}_fold{r.fold}.npz", y_test=r.y_test.to_numpy(),
                            test_index=r.y_test.index.to_numpy(), dl_index=r.dl_index,
                            **{k: v for k, v in r.predictions.items()})
    # descriptive columns of the test trees, for per-group tables and figures
    keep = [c for c in ["DBH_cm", "height_m", "BIOME", "ECO_NAME", "database", "latitude", "longitude"] if c in X.columns]
    X[keep].to_csv(out / "tree_descriptors.csv", index_label="index")
    for v in variants:
        s = summarise(folds[folds["variant"] == v.name])
        s.to_csv(out / f"summary_{v.name}.csv", index=False)
        (out / f"table_{v.name}.tex").write_text(to_latex(s, caption=v.name, label=f"tab:{v.name}"))
        print(f"\n== {v.name}\n{s.to_string(index=False)}")
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2, default=str))


def data_cli() -> None:
    ap = argparse.ArgumentParser(description="Check which source data are on disk, or build the compiled datasets from them.")
    sub = ap.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="list every source: present or missing, and where to download it")
    st.add_argument("--data-dir", type=Path, default=None)
    b = sub.add_parser("build", help="compile and clean the sources into Compiled/harvest.csv (destructive harvest dataset) and "
                                       "Compiled/expanded.csv (the same plus the studies of very large trees)")
    b.add_argument("--data-dir", type=Path, default=None)
    b.add_argument("--google-api-key", default=None, help="only needed when elevation_lookup.csv does not exist yet")
    f = sub.add_parser("finalise", help="re-apply the last cleaning steps to Compiled/harvest.csv and Compiled/expanded.csv "
                                         "already on disk (use after a change to those steps, without recompiling the sources)")
    f.add_argument("--data-dir", type=Path, default=None)
    a = ap.parse_args()
    from .data import sources
    root = a.data_dir or sources.data_dir()
    if a.command == "finalise":
        from .data.preprocess import finalise, load_wood_density_reference
        wd_reference = load_wood_density_reference(root / "R_BIOMASS" / "wdData.rda")
        for name in ("harvest", "expanded"):
            path = root / "Compiled" / f"{name}.csv"
            before = pd.read_csv(path, low_memory=False)
            after = finalise(before, wd_reference=wd_reference)
            after.to_csv(path, index=False)
            print(f"{name}: {len(before)} trees -> {len(after)} trees, written to {path}")
        return
    table = sources.status(root)
    if a.command == "status":
        print(f"data folder: {root}\n")
        for _, r in table.iterrows():
            print(f"[{'ok' if r['ready'] else 'MISSING'}] {r['source']}  ({r['files present']} files; used for {r['used for']})")
            if not r["ready"]:
                print(f"      get it from: {r['get it from']}" + (f"  ({r['note']})" if r["note"] else ""))
                print(f"      expected at: {root / r['first missing file']}")
        return
    raw_sources = table[~table["source"].str.startswith("compiled") & ~table["source"].str.startswith("Elevation")]
    if not raw_sources["ready"].all():
        raise SystemExit("some sources are missing; run `agb-data status` to see which")
    from .data.compile import compile_all
    from .data.preprocess import infill_taxonomy_ncbi, load_wood_density_reference, preprocess, split_variants
    lookup_path = root / "elevation_lookup.csv"
    lookup = pd.read_csv(lookup_path) if lookup_path.exists() else None
    if lookup is None and not a.google_api_key:
        raise SystemExit("elevation_lookup.csv not found: pass --google-api-key once to create it")
    raw = compile_all(root, elevation_lookup=lookup, google_api_key=a.google_api_key)
    if lookup is None:
        raw[["latitude", "longitude", "altitude_masl"]].drop_duplicates().to_csv(lookup_path, index=False)
    compiled = root / "Compiled"
    compiled.mkdir(exist_ok=True)
    raw.to_csv(compiled / "raw.csv", index=False)
    expanded = preprocess(raw, load_wood_density_reference(root / "R_BIOMASS" / "wdData.rda"),
                          taxonomy=infill_taxonomy_ncbi)
    harvest, expanded = split_variants(expanded)
    harvest.to_csv(compiled / "harvest.csv", index=False)
    expanded.to_csv(compiled / "expanded.csv", index=False)
    print(f"wrote {len(harvest)} trees to {compiled / 'harvest.csv'} and {len(expanded)} to {compiled / 'expanded.csv'}")


def report_cli() -> None:
    ap = argparse.ArgumentParser(description="Build the results notebook (all tables and figures of the paper) from results folders.")
    ap.add_argument("results_dirs", type=Path, nargs="+", help="e.g. results/paper_harvest results/paper_expanded")
    ap.add_argument("--out", type=Path, default=None, help="notebook path (default: <first folder>/results.ipynb)")
    ap.add_argument("--no-execute", action="store_true", help="write the notebook without running it")
    a = ap.parse_args()
    from .report import build_notebook
    print(build_notebook(a.results_dirs, a.out, execute=not a.no_execute))


def make_tables() -> None:
    ap = argparse.ArgumentParser(description="Summary tables (mean ± std over folds) from a results folder.")
    ap.add_argument("results_dir", type=Path)
    a = ap.parse_args()
    folds = pd.read_csv(a.results_dir / "fold_metrics.csv")
    for variant, sub in folds.groupby("variant"):
        s = summarise(sub)
        print(f"\n== {variant}\n{s.to_string(index=False)}\n")
        print(to_latex(s, caption=variant, label=f"tab:{variant}"))

