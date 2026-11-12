"""COBRA (Biau, Fischer, Guedj and Malley, 2016) and delta-COBRA on top of pycobra.

``ExtendedCobra`` inherits :class:`pycobra.cobra.Cobra` and is used for every experiment. It keeps
pycobra's attributes and helpers (``estimators_``, ``machine_predictions_``, ``X_l_``, ``y_l_``,
``load_machine``, ``load_machine_predictions``) and changes three things:

1. **Consensus rule.** For a test point x, a point (X_i, Y_i) of the aggregation set D_l is kept
   when *at least* alpha machines agree within epsilon,

       #{ m : |r_m(x) - r_m(X_i)| <= epsilon }  >=  alpha,

   as in Biau et al. (2016, eq. 2.1) and in Algorithm 1 of the pycobra paper. pycobra 0.2.4 tests
   ``== alpha`` (exactly alpha machines), which only coincides with the published rule when
   alpha equals the number of machines. ``pred`` is overridden to use ``>=``.
2. **delta-COBRA.** With ``dynamic=True``, a test point for which no D_l point is kept has its
   epsilon widened (ten steps of x1.1, then up to ninety steps of x2) until at least one is.
3. **Machines and data.** Machines are arbitrary scikit-learn estimators given as a dictionary,
   fitted on D_k; X may be a DataFrame with categorical columns (pycobra's ``check_array`` is
   not applied). Machine predictions are computed for the whole batch at once, so a prediction
   never depends on which other rows are predicted with it.

The prediction is the unweighted mean of the kept Y_i, and 0 if none is kept (as in pycobra).
"""
from __future__ import annotations

import time
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from pycobra.cobra import Cobra
from sklearn.base import clone

# delta-COBRA epsilon schedule: (factor, number of steps), applied in order
DEFAULT_SCHEDULE = ((1.1, 10), (2.0, 90))


def expand_epsilon(epsilon: float, step: int, schedule=DEFAULT_SCHEDULE) -> Optional[float]:
    """Epsilon after `step` widening steps, or None once the schedule is exhausted."""
    remaining = step
    eps = epsilon
    for factor, n in schedule:
        take = min(remaining, n)
        eps = eps * factor**take
        remaining -= take
        if remaining == 0:
            return eps
    return None


def aggregate(test_pred: np.ndarray, dl_pred: np.ndarray, y_l: np.ndarray, epsilon: float, alpha: int, *,
              dynamic: bool = False, schedule=DEFAULT_SCHEDULE, return_info: bool = False):
    """COBRA predictions for a batch of test points, from machine predictions only.

    test_pred : (M, n) machine predictions for the n test points
    dl_pred   : (M, l) machine predictions on the aggregation set D_l
    y_l       : (l,)   responses of D_l
    epsilon   : closeness threshold (the starting threshold when ``dynamic``)
    alpha     : number of machines that must agree, an integer in 1..M ("at least alpha")
    dynamic   : delta-COBRA widening of epsilon when no point is kept

    Returns the (n,) predictions (0 where no point could be kept) and, with ``return_info``, a
    DataFrame with n_selected, epsilon_used and n_widenings per test point.
    """
    test_pred = np.asarray(test_pred, dtype=float)
    dl_pred = np.asarray(dl_pred, dtype=float)
    y_l = np.asarray(y_l, dtype=float)
    if test_pred.ndim == 1:
        test_pred = test_pred[:, None]
    n_machines, n = test_pred.shape
    if dl_pred.shape[0] != n_machines:
        raise ValueError(f"test_pred has {n_machines} machines but dl_pred has {dl_pred.shape[0]}")
    if not (1 <= alpha <= n_machines):
        raise ValueError(f"alpha must be in 1..{n_machines}, got {alpha}")

    pred = np.zeros(n)
    n_selected = np.zeros(n, dtype=int)
    epsilon_used = np.full(n, np.nan)
    n_widenings = np.zeros(n, dtype=int)
    for j in range(n):
        distance = np.abs(dl_pred - test_pred[:, j][:, None])     # (M, l)
        eps, step = float(epsilon), 0
        while True:
            keep = (distance <= eps).sum(axis=0) >= alpha          # at least alpha machines agree
            k = int(keep.sum())
            if k > 0:
                pred[j] = y_l[keep].mean()
                n_selected[j], epsilon_used[j], n_widenings[j] = k, eps, step
                break
            if not dynamic:
                break
            step += 1
            eps = expand_epsilon(float(epsilon), step, schedule)
            if eps is None:
                break
    if return_info:
        return pred, pd.DataFrame({"n_selected": n_selected, "epsilon_used": epsilon_used, "n_widenings": n_widenings})
    return pred


def aggregate_alphas(test_pred: np.ndarray, dl_pred: np.ndarray, y_l: np.ndarray, epsilon: float, alphas: Sequence[int], *,
                     dynamic: bool = False, schedule=DEFAULT_SCHEDULE) -> Dict[int, np.ndarray]:
    """COBRA predictions for several values of alpha at once: {alpha: (n,) predictions}.

    Gives exactly the predictions of ``aggregate`` called once per alpha. It is faster because the
    work that does not depend on alpha is done once per test point: the distances between the
    machines' predictions, and the number of machines that agree on each D_l point for a given
    epsilon. Each alpha then only compares that count with its own threshold. With ``dynamic``,
    each alpha widens epsilon as far as it needs; the counts of a widening step are reused.
    """
    test_pred = np.asarray(test_pred, dtype=float)
    dl_pred = np.asarray(dl_pred, dtype=float)
    y_l = np.asarray(y_l, dtype=float)
    if test_pred.ndim == 1:
        test_pred = test_pred[:, None]
    n_machines, n = test_pred.shape
    if dl_pred.shape[0] != n_machines:
        raise ValueError(f"test_pred has {n_machines} machines but dl_pred has {dl_pred.shape[0]}")
    alphas = list(dict.fromkeys(int(a) for a in alphas))
    for alpha in alphas:
        if not (1 <= alpha <= n_machines):
            raise ValueError(f"alpha must be in 1..{n_machines}, got {alpha}")

    pred = {alpha: np.zeros(n) for alpha in alphas}
    for j in range(n):
        distance = np.abs(dl_pred - test_pred[:, j][:, None])     # (M, l), shared by every alpha
        agreeing = {}                                             # widening step -> machines agreeing on each D_l point

        def count(step: int):
            if step not in agreeing:
                eps = float(epsilon) if step == 0 else expand_epsilon(float(epsilon), step, schedule)
                agreeing[step] = None if eps is None else (distance <= eps).sum(axis=0)
            return agreeing[step]

        for alpha in alphas:
            step = 0
            while True:
                c = count(step)
                if c is None:                                     # the widening schedule is exhausted: prediction stays 0
                    break
                keep = c >= alpha
                if keep.any():
                    pred[alpha][j] = y_l[keep].mean()
                    break
                if not dynamic:
                    break
                step += 1
    return pred


class ExtendedCobra(Cobra):
    """pycobra's COBRA with the published ">= alpha" rule, arbitrary machines and delta-COBRA.

    Parameters
    ----------
    machines : dict name -> unfitted scikit-learn estimator; each is cloned and fitted on D_k
    epsilon  : closeness threshold (pycobra's attribute); can be overridden per call
    alpha    : number of machines that must agree; default (None) is all machines, as in pycobra
    dynamic  : True for delta-COBRA
    random_state : kept for pycobra compatibility; the machines carry their own seeds

    Fitted attributes (pycobra's): ``estimators_``, ``machine_predictions_``, ``all_predictions_``,
    ``X_k_``, ``y_k_``, ``X_l_``, ``y_l_``; plus ``dl_index_`` and ``fit_seconds_``.
    """

    def __init__(self, machines: Optional[Mapping[str, object]] = None, epsilon: Optional[float] = None,
                 alpha: Optional[int] = None, dynamic: bool = False, random_state: Optional[int] = None):
        super().__init__(random_state=random_state, epsilon=epsilon, machine_list=None)
        self.machines = machines
        self.alpha = alpha
        self.dynamic = dynamic

    # ------------------------------------------------------------------ fitting
    def fit(self, X_k, y_k, X_l, y_l):
        """Fit every machine on D_k = (X_k, y_k) and store its predictions on D_l = (X_l, y_l)."""
        if not self.machines:
            raise ValueError("no machines given")
        self.X_k_, self.y_k_, self.X_l_ = X_k, y_k, X_l
        self.y_l_ = np.asarray(y_l, dtype=float)
        self.dl_index_ = np.asarray(y_l.index) if isinstance(y_l, pd.Series) else np.arange(len(self.y_l_))
        self.estimators_, self.fit_seconds_ = {}, {}
        for name, machine in self.machines.items():
            t0 = time.perf_counter()
            self.load_machine(name, clone(machine).fit(X_k, y_k))   # clone: nothing is shared between fits
            self.fit_seconds_[name] = time.perf_counter() - t0
        self.load_machine_predictions()                             # pycobra: predictions on X_l_
        return self

    @classmethod
    def from_predictions(cls, machine_names: Iterable[str], dl_pred: np.ndarray, y_l, dl_index=None, **params):
        """An aggregator over stored D_l predictions (no fitted machines), e.g. from a results file."""
        names = list(machine_names)
        dl_pred = np.asarray(dl_pred, dtype=float)
        if dl_pred.shape[0] != len(names):
            raise ValueError("dl_pred must have one row per machine")
        self = cls(**params)
        self.estimators_ = {}
        self.y_l_ = np.asarray(y_l, dtype=float)
        self.X_l_ = np.empty((len(self.y_l_), 0))
        self.dl_index_ = np.arange(len(self.y_l_)) if dl_index is None else np.asarray(dl_index)
        self.load_machine_predictions(predictions={n: dl_pred[i] for i, n in enumerate(names)})
        return self

    def subset(self, machine_names: Iterable[str]) -> "ExtendedCobra":
        """The same fitted machines and D_l restricted to some machines (e.g. the allometric ones)."""
        names = list(machine_names)
        params = self.get_params(deep=False)
        params.pop("machines")
        sub = type(self)(machines={n: self.machines[n] for n in names} if self.machines else None, **params)
        sub.estimators_ = {n: self.estimators_[n] for n in names if n in self.estimators_}
        sub.X_l_, sub.y_l_, sub.dl_index_ = self.X_l_, self.y_l_, self.dl_index_
        sub.load_machine_predictions(predictions={n: self.machine_predictions_[n] for n in names})
        return sub

    # ------------------------------------------------------------------ accessors
    @property
    def machine_names(self) -> Sequence[str]:
        return list(self.machine_predictions_)

    @property
    def n_machines(self) -> int:
        return len(self.machine_predictions_)

    @property
    def dl_pred(self) -> np.ndarray:
        """(M, l) machine predictions on D_l."""
        return np.stack([np.asarray(self.machine_predictions_[n], dtype=float).ravel() for n in self.machine_names])

    def predict_machines(self, X) -> np.ndarray:
        """(M, n) predictions of every machine on X, each machine predicting the whole batch once."""
        if not self.estimators_:
            raise RuntimeError("this aggregator holds stored predictions only; use aggregate(test_pred)")
        out, self.predict_seconds_ = [], {}
        for n in self.machine_names:
            t0 = time.perf_counter()
            out.append(np.asarray(self.estimators_[n].predict(X), dtype=float).ravel())
            self.predict_seconds_[n] = time.perf_counter() - t0          # seconds to predict the whole of X
        return np.stack(out)

    def machine_prediction_dict(self, X=None, test_pred: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        if test_pred is None:
            test_pred = self.predict_machines(X)
        return {n: test_pred[i] for i, n in enumerate(self.machine_names)}

    # ------------------------------------------------------------------ prediction
    def aggregate(self, test_pred: np.ndarray, alpha: Optional[int] = None, epsilon: Optional[float] = None,
                  info: bool = False):
        """COBRA prediction from the machines' predictions (M, n) of the points to predict.

        Lets a grid of (epsilon, alpha) be evaluated without predicting with the machines again.
        """
        alpha = self._alpha(alpha)
        epsilon = self.epsilon if epsilon is None else epsilon
        if epsilon is None:
            raise ValueError("epsilon is not set")
        return aggregate(test_pred, self.dl_pred, self.y_l_, epsilon, alpha, dynamic=self.dynamic, return_info=info)

    def aggregate_alphas(self, test_pred: np.ndarray, alphas: Sequence[int], epsilon: Optional[float] = None) -> Dict[int, np.ndarray]:
        """COBRA predictions for several alphas in one pass; identical to ``aggregate`` called once per alpha."""
        epsilon = self.epsilon if epsilon is None else epsilon
        if epsilon is None:
            raise ValueError("epsilon is not set")
        return aggregate_alphas(test_pred, self.dl_pred, self.y_l_, epsilon, [self._alpha(a) for a in alphas], dynamic=self.dynamic)

    def pred(self, X, alpha, info=False):
        """Overrides :meth:`pycobra.cobra.Cobra.pred` (one point): '>= alpha' and optional widening."""
        out = self.aggregate(self.predict_machines(X), alpha=alpha, info=info)
        if info:
            return float(out[0][0]), out[1]
        return float(out[0])

    def predict(self, X, alpha=None, info=False):
        """COBRA prediction for every row of X."""
        return self.aggregate(self.predict_machines(X), alpha=alpha, info=info)

    def _alpha(self, alpha: Optional[int]) -> int:
        if alpha is None:
            alpha = self.alpha
        return self.n_machines if alpha is None else int(alpha)
