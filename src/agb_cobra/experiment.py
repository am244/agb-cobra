"""Nested validation of COBRA variants on machines shared between the variants.

Protocol (paper, Experimental Design), for each fold (train / validation / test):

  tuning   impute with a ``FeatureImputer`` fitted on the training
           set, fit the machines on D_k (a stratified part of the training set), predict the rest
           of the training set (D_l), and score every (epsilon, alpha) pair on the validation set;
           keep the combination with the lowest validation MAE
  refit    impute with a ``FeatureImputer`` fitted on train + validation, split train + validation
           into D_k / D_l with the chosen share, fit the machines on D_k, predict D_l, and predict
           the test set with COBRA and with every machine

The search is the same for every variant and fold: the candidate epsilons are quantiles of the
machines' prediction differences on D_l (``epsilon_search``), followed by a finer pass around the
best value; the candidate alphas are proportions of the number of machines; the share of the
training data given to the machines (D_k) is fixed, so every variant uses the same machines. Nothing about the search uses the test set.

Machines are fitted once per (fold, stage, D_k share) and every variant (COBRA on the
conventional machines, COBRA on all machines, delta-COBRA) aggregates those same fitted machines.

Interruptions: with a ``Checkpoint`` every finished piece is saved, and a rerun of the same
command skips what is already done (see ``checkpoint.py``).
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .bma_baseline import BEM
from .checkpoint import Checkpoint
from .cobra import ExtendedCobra
from .config import (ALLOMETRIC_MACHINES, ALPHA_CANDIDATES, BEM_SCALE, BMA_CORRECTION, MACHINE_FRACTION, ML_MACHINES,
                     RANDOM_SEED, set_global_seed)
from .data.splits import Split, split_machines_aggregator
from .epsilon_search import EpsilonGrid, refine_grid
from .evaluation import fold_metrics, mae, rmse
from .data_preprocessing import FeatureImputer
from .machines import make_machines

ALL_MACHINES = ML_MACHINES + ALLOMETRIC_MACHINES
COLLECTIVES = {"conventional": ALLOMETRIC_MACHINES, "ml": ML_MACHINES, "combined": ALL_MACHINES}


def alpha_counts(spec: Sequence[Union[str, float]], n_machines: int) -> List[int]:
    """Candidate alphas as numbers of machines, from proportions in the notation of Biau et al. (2016).

    An entry is "k/M" (k of the M machines), a proportion "a/b" or a number in (0, 1] (that share of
    the machines, rounded up), or 1 (all machines).
    Example: M = 12 and ["1/M", "2/M", "1/2", "5/6", "1"] -> [1, 2, 6, 10, 12]; M = 7 -> [1, 2, 4, 6, 7].
    """
    counts = []
    for a in spec:
        key = str(a).strip()
        if key.endswith("/M"):
            count = int(key[:-2])
        else:
            proportion = float(Fraction(key))
            if not 0 < proportion <= 1:
                raise ValueError(f"alpha {a!r} is not a proportion in (0, 1]; write k machines as 'k/M'")
            count = math.ceil(proportion * n_machines - 1e-9)
        if not 1 <= count <= n_machines:
            raise ValueError(f"alpha {a!r} gives {count} machines, outside 1..{n_machines}")
        counts.append(count)
    return sorted(set(counts))


@dataclass
class Variant:
    """One COBRA configuration to tune and evaluate."""

    name: str
    machines: Sequence[str]                              # machine names aggregated by this variant
    epsilon: EpsilonGrid = field(default_factory=EpsilonGrid)
    alpha: Sequence[Union[str, float]] = tuple(ALPHA_CANDIDATES)
    dynamic: bool = False                                # delta-COBRA
    machine_fractions: Sequence[float] = (MACHINE_FRACTION,)   # one value in the paper's runs

    @property
    def alphas(self) -> List[int]:
        return alpha_counts(self.alpha, len(self.machines))

    @classmethod
    def from_config(cls, d: Dict) -> "Variant":
        """Only ``name`` and ``machines`` are needed; the search defaults to the common one."""
        machines = d.get("machines", "combined")
        machines = COLLECTIVES.get(machines, machines) if isinstance(machines, str) else machines
        return cls(name=d["name"], machines=list(machines), epsilon=EpsilonGrid.from_config(d.get("epsilon")),
                   alpha=list(d.get("alpha", ALPHA_CANDIDATES)), dynamic=bool(d.get("dynamic", False)),
                   machine_fractions=list(d.get("machine_fractions", [MACHINE_FRACTION])))


@dataclass
class FoldResult:
    fold: int
    variant: str
    best: Dict
    tuning: pd.DataFrame
    predictions: Dict[str, np.ndarray]   # machine name -> test predictions, plus 'cobra' and 'bma'
    y_test: pd.Series
    dl_index: np.ndarray
    seconds: Dict[str, float] = field(default_factory=dict)
    bma_weights: Dict[str, float] = field(default_factory=dict)   # machine name -> BEM weight
    cost: List[Dict] = field(default_factory=list)                # one row per model: seconds to fit and to predict
    test_counts: Dict[str, int] = field(default_factory=dict)     # test trees without a neighbour / with a widened epsilon
    bma_fit: Dict = field(default_factory=dict)                   # EM iterations of BEM and whether it converged

    def metrics(self) -> pd.DataFrame:
        return fold_metrics(self.y_test, self.predictions, self.fold).assign(variant=self.variant)

    # -- saving and loading one finished result ------------------------------------------------
    @staticmethod
    def _stem(variant: str, fold: int) -> str:
        return f"result_{variant}_repeat{fold}"

    def save(self, ckpt: Checkpoint) -> None:
        stem = self._stem(self.variant, self.fold)
        ckpt.save_table(stem + "_tuning.csv", self.tuning)
        ckpt.save_arrays(stem + ".npz", y_test=self.y_test.to_numpy(float), test_index=np.asarray(self.y_test.index),
                         dl_index=np.asarray(self.dl_index), **{f"pred__{k}": v for k, v in self.predictions.items()})
        ckpt.save_json(stem + ".json", {"fold": self.fold, "variant": self.variant, "best": self.best, "seconds": self.seconds,
                                        "bma_weights": self.bma_weights, "cost": self.cost, "test_counts": self.test_counts,
                                        "bma_fit": self.bma_fit})

    @classmethod
    def exists(cls, ckpt: Checkpoint, variant: str, fold: int) -> bool:
        return ckpt.has(cls._stem(variant, fold) + ".json")          # the .json is written last

    @classmethod
    def load(cls, ckpt: Checkpoint, variant: str, fold: int) -> "FoldResult":
        stem = cls._stem(variant, fold)
        meta, arrays = ckpt.load_json(stem + ".json"), ckpt.load_arrays(stem + ".npz")
        y_test = pd.Series(arrays["y_test"], index=arrays["test_index"], name="AGB_kg")
        preds = {k[len("pred__"):]: v for k, v in arrays.items() if k.startswith("pred__")}
        return cls(fold=fold, variant=variant, best=meta["best"], tuning=ckpt.load_table(stem + "_tuning.csv"),
                   predictions=preds, y_test=y_test, dl_index=arrays["dl_index"], seconds=meta["seconds"],
                   bma_weights=meta.get("bma_weights", {}), cost=meta.get("cost", []), test_counts=meta.get("test_counts", {}),
                   bma_fit=meta.get("bma_fit", {}))


class SharedMachines:
    """Machines fitted once per (stage, fold, D_k share) and reused by every variant.

    ``get`` returns an ``ExtendedCobra`` holding the machines' predictions on D_l, together with
    their predictions on the data to be predicted at that stage (validation or test). If the
    piece is in the checkpoint, the predictions are read back and no machine is fitted.
    ``X`` and ``X_eval`` must already be imputed.
    """

    def __init__(self, machine_names: Sequence[str], random_state: int = RANDOM_SEED, n_jobs: Optional[int] = None,
                 checkpoint: Optional[Checkpoint] = None):
        self.machine_names = list(machine_names)
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.checkpoint = checkpoint or Checkpoint()
        self._cache: Dict[Tuple, Tuple[ExtendedCobra, np.ndarray]] = {}

    def get(self, stage: str, fold: int, X: pd.DataFrame, y: pd.Series, fraction: float,
            X_eval: pd.DataFrame, y_eval: pd.Series) -> Tuple[ExtendedCobra, np.ndarray]:
        key = (stage, fold, fraction)
        if key in self._cache:
            return self._cache[key]
        name = f"machines_{stage}_repeat{fold}_share{fraction}.npz"
        if self.checkpoint.has(name):
            z = self.checkpoint.load_arrays(name)
            cobra = ExtendedCobra.from_predictions([str(n) for n in z["machines"]], z["dl_pred"], z["y_l"], z["dl_index"],
                                                   random_state=self.random_state)
            cobra.fit_seconds_ = dict(zip(cobra.machine_names, z["fit_seconds"].tolist()))
            cobra.predict_seconds_ = dict(zip(cobra.machine_names, z["predict_seconds"].tolist()))
            cobra.n_fit_ = int(z["n_fit"])
            eval_pred = z["eval_pred"]
        else:
            X_k, y_k, X_l, y_l = split_machines_aggregator(X, y, fraction, random_state=self.random_state)
            all_machines = make_machines("combined", self.random_state, self.n_jobs)
            machines = {n: all_machines[n] for n in self.machine_names}
            cobra = ExtendedCobra(machines, random_state=self.random_state).fit(X_k, y_k, X_l, y_l)
            eval_pred = cobra.predict_machines(X_eval)
            cobra.n_fit_ = len(y_k)
            self.checkpoint.save_arrays(name, machines=np.array(cobra.machine_names), dl_pred=cobra.dl_pred, y_l=cobra.y_l_,
                                        dl_index=cobra.dl_index_, eval_pred=eval_pred, y_eval=np.asarray(y_eval, dtype=float),
                                        fit_seconds=np.array([cobra.fit_seconds_[n] for n in cobra.machine_names]),
                                        predict_seconds=np.array([cobra.predict_seconds_[n] for n in cobra.machine_names]),
                                        n_fit=np.array(cobra.n_fit_))
        self._cache[key] = (cobra, eval_pred)
        return self._cache[key]


def _tune(cobra: ExtendedCobra, val_pred: np.ndarray, y_val, variant: Variant, fraction: float, fold: int,
          random_state: int, ckpt: Checkpoint) -> pd.DataFrame:
    """Score the variant's (epsilon, alpha) candidates on the validation set for one D_k share.

    Coarse pass: every candidate epsilon with every candidate alpha. Fine pass (if the grid asks
    for one): evenly spaced epsilons between the neighbours of the best coarse value, at the best
    alpha. Each score is saved as soon as it is computed.
    """
    done_name = f"tuning_{variant.name}_repeat{fold}_share{fraction}.csv"
    if ckpt.has(done_name):
        return ckpt.load_table(done_name)
    part_name = done_name.replace(".csv", ".partial.csv")
    rows = ckpt.load_table(part_name).to_dict("records") if ckpt.has(part_name) else []
    scored = {(r["stage"], int(r["candidate"]), int(r["alpha"])) for r in rows}

    def score(stage: str, candidate: int, eps: float, alphas: Sequence[int]) -> None:
        """Score one epsilon with every alpha not scored yet, in one pass over the validation set."""
        todo = [a for a in dict.fromkeys(int(a) for a in alphas) if (stage, candidate, a) not in scored]
        if not todo:
            return
        preds = cobra.aggregate_alphas(val_pred, todo, epsilon=eps)
        for alpha in todo:
            pred = preds[alpha]
            rows.append({"fold": fold, "variant": variant.name, "machine_fraction": fraction, "stage": stage, "candidate": candidate,
                         "epsilon": float(eps), "alpha": int(alpha), "MAE": mae(y_val, pred), "RMSE": rmse(y_val, pred),
                         "zero_predictions": int(np.sum(pred == 0))})
            scored.add((stage, candidate, alpha))
        ckpt.save_table(part_name, pd.DataFrame(rows))

    grid = [float(e) for e in variant.epsilon.resolve(cobra.dl_pred, random_state)]
    for i, eps in enumerate(grid):
        score("coarse", i, eps, variant.alphas)
    if variant.epsilon.refine > 0:
        coarse = pd.DataFrame([r for r in rows if r["stage"] == "coarse"])
        best = coarse.loc[coarse["MAE"].idxmin()]
        for i, eps in enumerate(refine_grid(grid, float(best["epsilon"]), variant.epsilon.refine)):
            score("fine", i, eps, [int(best["alpha"])])
    table = pd.DataFrame(rows)
    ckpt.save_table(done_name, table)
    if ckpt.has(part_name):
        ckpt.path(part_name).unlink()
    return table


def run_fold(fold: int, split: Split, X: pd.DataFrame, y: pd.Series, variants: Sequence[Variant], *,
             random_state: int = RANDOM_SEED, n_jobs: Optional[int] = None, verbose: bool = True,
             checkpoint: Optional[Checkpoint] = None, bma_correction: bool = BMA_CORRECTION) -> List[FoldResult]:
    """Tune and evaluate every variant on one outer split, sharing fitted machines between them.

    bma_correction : correct BMA's back-transformation from the log scale to kg.

    The global seed is set at the start, so the result of a fold does not depend on which other
    folds ran before it or in which process it runs.
    """
    set_global_seed(random_state)
    log = print if verbose else (lambda *a, **k: None)
    ckpt = checkpoint or Checkpoint()
    if all(FoldResult.exists(ckpt, v.name, fold) for v in variants):
        log(f"fold {fold}: already finished, loaded from {ckpt.directory}")
        return [FoldResult.load(ckpt, v.name, fold) for v in variants]

    train_idx, val_idx, test_idx = split
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_te, y_te = X.iloc[test_idx], y.iloc[test_idx]
    X_tv, y_tv = pd.concat([X_tr, X_val]), pd.concat([y_tr, y_val])

    # label-free imputation: fitted on the training data of each stage, applied to everything
    tune_imputer = FeatureImputer().fit(X_tr)
    X_tr_i, X_val_i = tune_imputer.transform(X_tr), tune_imputer.transform(X_val)
    refit_imputer = FeatureImputer().fit(X_tv)
    X_tv_i, X_te_i = refit_imputer.transform(X_tv), refit_imputer.transform(X_te)

    all_names = sorted({m for v in variants for m in v.machines}, key=ALL_MACHINES.index)
    shared = SharedMachines(all_names, random_state, n_jobs, ckpt)
    results = []
    for v in variants:
        if FoldResult.exists(ckpt, v.name, fold):
            results.append(FoldResult.load(ckpt, v.name, fold))
            log(f"fold {fold} {v.name}: already finished, loaded")
            continue
        t0 = time.perf_counter()
        tuning, t_search = [], 0.0
        for frac in v.machine_fractions:
            full, val_pred = shared.get("tune", fold, X_tr_i, y_tr, frac, X_val_i, y_val)
            idx = [full.machine_names.index(m) for m in v.machines]
            cobra = full.subset(v.machines).set_params(dynamic=v.dynamic)
            t1 = time.perf_counter()
            tuning.append(_tune(cobra, val_pred[idx], y_val, v, frac, fold, random_state, ckpt))
            t_search += time.perf_counter() - t1                      # the search only: the models are fitted once and shared
            log(f"fold {fold} {v.name}: tuned D_k share {frac}")
        tuning = pd.concat(tuning, ignore_index=True)
        best = tuning.loc[tuning["MAE"].idxmin()]
        searched = tuning[(tuning["machine_fraction"] == best["machine_fraction"]) & (tuning["stage"] == "coarse")]
        best_coarse = float(searched.loc[searched["MAE"].idxmin(), "epsilon"])
        best = {"epsilon": float(best["epsilon"]), "alpha": int(best["alpha"]), "machine_fraction": float(best["machine_fraction"]),
                # a check for the reader: True if the best first-pass candidate is the largest or smallest value of the grid
                "epsilon_at_end_of_grid": bool(best_coarse in (searched["epsilon"].min(), searched["epsilon"].max()))}
        t_tune = time.perf_counter() - t0

        t0 = time.perf_counter()
        full, test_pred_all = shared.get("refit", fold, X_tv_i, y_tv, best["machine_fraction"], X_te_i, y_te)
        idx = [full.machine_names.index(m) for m in v.machines]
        cobra = full.subset(v.machines).set_params(dynamic=v.dynamic, epsilon=best["epsilon"], alpha=best["alpha"])
        test_pred = test_pred_all[idx]
        preds = cobra.machine_prediction_dict(test_pred=test_pred)
        t1 = time.perf_counter()
        preds["cobra"], used = cobra.aggregate(test_pred, info=True)
        t_cobra = time.perf_counter() - t1
        # test trees for which no D_l point was kept (their prediction is 0), and, for delta-COBRA, trees whose epsilon was widened
        test_counts = {"test_trees_without_neighbour": int((used["n_selected"] == 0).sum()),
                       "test_trees_with_widened_epsilon": int((used["n_widenings"] > 0).sum())}
        # baseline: Bayesian model averaging with EM on the same machines and the same D_l
        t1 = time.perf_counter()
        bem = BEM(scale=BEM_SCALE, correction=bma_correction).fit(cobra.dl_pred, cobra.y_l_)
        t_bem_fit = time.perf_counter() - t1
        t1 = time.perf_counter()
        preds["bma"] = bem.predict(test_pred)
        t_bem_predict = time.perf_counter() - t1
        # cost: seconds to fit (each model on D_k; COBRA's search over epsilon and alpha; BEM's EM on D_l) and to
        # predict the test set (COBRA and BMA: their own step only, without the underlying models' predictions)
        n_test = len(y_te)
        cost = [{"model": m, "fit_s": full.fit_seconds_[m], "n_fit": full.n_fit_, "predict_s": full.predict_seconds_[m], "n_predict": n_test}
                for m in v.machines]
        cost.append({"model": "cobra", "fit_s": t_search, "n_fit": len(cobra.y_l_), "predict_s": t_cobra, "n_predict": n_test})
        cost.append({"model": "bma", "fit_s": t_bem_fit, "n_fit": len(cobra.y_l_), "predict_s": t_bem_predict, "n_predict": n_test})
        result = FoldResult(fold=fold, variant=v.name, best=best, tuning=tuning, predictions=preds, y_test=y_te,
                            dl_index=np.asarray(cobra.dl_index_),
                            seconds={"tune": t_tune, "refit_and_test": time.perf_counter() - t0},
                            bma_weights=bem.weight_table(cobra.machine_names), cost=cost, test_counts=test_counts,
                            bma_fit={"bma_iterations": int(bem.n_iter_), "bma_converged": bool(bem.converged_)})
        result.save(ckpt)
        results.append(result)
        log(f"fold {fold} {v.name}: best {best}, test RMSE {rmse(y_te, preds['cobra']):.2f} MAE {mae(y_te, preds['cobra']):.2f}")
    return results


def run_experiment(X: pd.DataFrame, y: pd.Series, splits: Sequence[Split], variants: Sequence[Variant], *,
                   folds: Optional[Iterable[int]] = None, random_state: int = RANDOM_SEED, parallel_folds: int = 1,
                   **kwargs) -> List[FoldResult]:
    """Run every variant on every fold.

    parallel_folds : number of folds run at the same time, each in its own process. The results
                     are the same as with 1: every fold is seeded on its own and the models keep
                     their settings. Each process holds its own copy of the data.
    """
    set_global_seed(random_state)
    folds = list(range(len(splits))) if folds is None else list(folds)
    if parallel_folds > 1 and len(folds) > 1:
        from joblib import Parallel, delayed

        per_fold = Parallel(n_jobs=min(parallel_folds, len(folds)))(
            delayed(run_fold)(k, splits[k], X, y, variants, random_state=random_state, **kwargs) for k in folds)
    else:
        per_fold = [run_fold(k, splits[k], X, y, variants, random_state=random_state, **kwargs) for k in folds]
    return [result for results in per_fold for result in results]


def results_table(results: Sequence[FoldResult]) -> pd.DataFrame:
    """Long table: one row per (variant, fold, model) with RMSE / MAE / MBE."""
    return pd.concat([r.metrics() for r in results], ignore_index=True)


def hyperparameter_table(results: Sequence[FoldResult]) -> pd.DataFrame:
    return pd.DataFrame([{"variant": r.variant, "fold": r.fold, **r.best, **r.test_counts, **r.bma_fit, "tune_s": r.seconds.get("tune"),
                          "refit_and_test_s": r.seconds.get("refit_and_test")} for r in results])


def cost_table(results: Sequence[FoldResult]) -> pd.DataFrame:
    """One row per (variant, fold, model): seconds to fit and to predict the test set.

    For a machine, fitting is on D_k of the refit stage. For COBRA, "fitting" is the whole search
    on the validation set (all candidates, all D_k shares), which is the cost of using it; when a
    run is resumed from checkpoints this figure covers only the part computed in the last session.
    For BMA it is the EM algorithm on D_l.
    """
    rows = [{"variant": r.variant, "fold": r.fold, **c} for r in results for c in r.cost]
    return pd.DataFrame(rows)


def bma_weight_table(results: Sequence[FoldResult]) -> pd.DataFrame:
    return pd.DataFrame([{"variant": r.variant, "fold": r.fold, "model": m, "weight": w} for r in results for m, w in r.bma_weights.items()])
