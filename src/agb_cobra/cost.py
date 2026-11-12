"""Recording computational cost (Reviewer 1: "Report computational cost").

What to report, and why
-----------------------
Good practice for a methods paper is to report, per stage and per fold:

* **wall-clock time** (what a user waits for) and **CPU time** (what the machine does; with
  ``n_jobs > 1`` CPU time exceeds wall time), both as medians over repeats;
* **peak resident memory**;
* the **hardware and software** the numbers were obtained on (CPU model, core count, RAM, OS,
  Python and library versions, ``n_jobs``);
* **training and inference separately**: the cost of fitting the machines, of predicting D_l,
  of the hyperparameter grid (number of (epsilon, alpha, split) combinations x validation size),
  of the final refit, and the **per-tree prediction latency** of COBRA on the test set, since
  COBRA's prediction is a search over D_l and scales with |D_l| x M, unlike a fitted tree model
  whose prediction cost is constant;
* for delta-COBRA, how often the epsilon widening loop ran and how far (its cost is data-dependent).

This module provides a small, dependency-free recorder.  ``run_fold`` wraps each stage in
``timed(...)``; the rows are written next to the results as ``cost.csv`` together with
``environment.json`` from :func:`environment_info`.  Nothing here changes the numerical results.

Usage::

    rec = CostRecorder()
    with rec.stage("fit_machines", fold=0, fraction=0.2):
        cobra.fit(X_k, y_k, X_l, y_l)
    rec.to_frame().to_csv(out / "cost.csv", index=False)
    (out / "environment.json").write_text(json.dumps(environment_info(), indent=2))
"""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

import pandas as pd


def _peak_rss_mb() -> float:
    """Peak resident set size of this process in MB (ru_maxrss is bytes on macOS, KB on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


@dataclass
class CostRecorder:
    """Collects one row per timed stage: wall and CPU seconds, peak memory, free-form labels."""

    rows: List[Dict] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str, **labels) -> Iterator[Dict]:
        row: Dict = {"stage": name, **labels}
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            yield row                      # the caller may add e.g. n_items=len(X_test)
        finally:
            row["wall_s"] = time.perf_counter() - t0
            row["cpu_s"] = time.process_time() - c0
            row["peak_rss_mb"] = _peak_rss_mb()
            self.rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> pd.DataFrame:
        """Median and total wall/CPU seconds per stage (over folds and repeats)."""
        df = self.to_frame()
        if df.empty:
            return df
        return df.groupby("stage").agg(n=("wall_s", "size"), wall_median_s=("wall_s", "median"),
                                       wall_total_s=("wall_s", "sum"), cpu_median_s=("cpu_s", "median"),
                                       cpu_total_s=("cpu_s", "sum"), peak_rss_mb=("peak_rss_mb", "max")).reset_index()


def environment_info(n_jobs: Optional[int] = None) -> Dict:
    """Hardware and software description to publish alongside the timings."""
    info = {
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "n_jobs": n_jobs, "python": platform.python_version(),
    }
    for mod in ("numpy", "pandas", "sklearn", "lightgbm"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:        # pragma: no cover
            info[mod] = None
    try:                          # total RAM where available (macOS / Linux)
        if sys.platform == "darwin":
            import subprocess
            info["ram_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
        else:
            info["ram_gb"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:             # pragma: no cover
        info["ram_gb"] = None
    return info


def cost_table_latex(summary: pd.DataFrame, caption: str = "Computational cost per stage", label: str = "tab:cost") -> str:
    """Compact LaTeX table of median wall-clock and CPU seconds per stage."""
    lines = ["\\begin{table}[t]", "\\centering", "\\begin{tabular}{lrrr}", "\\toprule",
             "\\textbf{Stage} & \\textbf{Wall (s)} & \\textbf{CPU (s)} & \\textbf{Peak RSS (MB)} \\\\", "\\midrule"]
    for _, r in summary.iterrows():
        lines.append(f"{r['stage'].replace('_', ' ')} & {r['wall_median_s']:.1f} & {r['cpu_median_s']:.1f} & {r['peak_rss_mb']:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(lines)


__all__ = ["CostRecorder", "environment_info", "cost_table_latex"]
