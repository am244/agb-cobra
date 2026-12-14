"""The epsilon search: one procedure for every variant, data partition and fold.

epsilon is the distance, in kg, within which a machine's prediction for a tree of D_l must fall
from its prediction for the tree being predicted. Its useful values depend on how far apart the
machines' predictions are, which differs between collectives of machines. The candidate values
are therefore taken from the data that COBRA already has, never from the validation or test set:

    1. take random pairs of trees of D_l and, for every machine, the absolute difference between
       its two predictions;
    2. the candidate epsilons are fixed quantiles of these differences (``EPSILON_QUANTILES``).

The quantile levels are the same in every variant, data partition and fold; the kg values follow from the
machines. A candidate at level q means "a machine agrees with about a fraction q of D_l".
This is the data-dependent calibration of Biau et al. (2016, Section 3), who search a grid up to
the largest difference between predictions, with the grid placed on quantiles instead of evenly.

Optionally a second, finer pass (``refine``) places evenly spaced values between the two
neighbours of the best coarse value.

A grid can also be given explicitly (a list, or ``{min, max, n}``), e.g. for quick tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Union

import numpy as np

from .config import EPSILON_N_PAIRS, EPSILON_QUANTILES, EPSILON_REFINE_POINTS, RANDOM_SEED


def prediction_differences(dl_pred: np.ndarray, n_pairs: int = EPSILON_N_PAIRS, random_state: int = RANDOM_SEED) -> np.ndarray:
    """|r_m(X_i) - r_m(X_j)| for ``n_pairs`` random pairs (i, j) of D_l trees, pooled over machines."""
    dl_pred = np.asarray(dl_pred, dtype=float)
    rng = np.random.RandomState(random_state)
    i = rng.randint(0, dl_pred.shape[1], size=n_pairs)
    j = rng.randint(0, dl_pred.shape[1], size=n_pairs)
    keep = i != j
    return np.abs(dl_pred[:, i[keep]] - dl_pred[:, j[keep]]).ravel()


def quantile_grid(dl_pred: np.ndarray, levels: Sequence[float] = EPSILON_QUANTILES, n_pairs: int = EPSILON_N_PAIRS,
                  random_state: int = RANDOM_SEED) -> np.ndarray:
    """Candidate epsilons: the ``levels`` quantiles of the machines' prediction differences on D_l."""
    diffs = prediction_differences(dl_pred, n_pairs, random_state)
    positive = diffs[diffs > 0]
    if positive.size == 0:
        raise ValueError("all machine predictions on D_l are identical")
    grid = np.quantile(positive, sorted(levels))
    return np.unique(grid)


def refine_grid(grid: Sequence[float], best: float, n_points: int = EPSILON_REFINE_POINTS) -> np.ndarray:
    """``n_points`` evenly spaced values strictly between the two grid neighbours of ``best``."""
    grid = np.sort(np.asarray(grid, dtype=float))
    j = int(np.argmin(np.abs(grid - best)))
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    if n_points <= 0 or hi <= lo:
        return np.array([])
    fine = np.linspace(lo, hi, n_points + 2)[1:-1]
    return fine[~np.isclose(fine, grid[j])]


@dataclass
class EpsilonGrid:
    """Where a variant's candidate epsilons come from.

    kind    "quantiles" (from D_l, the paper's search) or "values" (given explicitly)
    values  quantile levels, or the epsilon values themselves
    refine  number of points of the second pass (0 = no second pass)
    """

    kind: str = "quantiles"
    values: Sequence[float] = tuple(EPSILON_QUANTILES)
    refine: int = EPSILON_REFINE_POINTS

    @classmethod
    def from_config(cls, spec: Union[None, Sequence[float], Dict]) -> "EpsilonGrid":
        if spec is None:
            return cls()
        if isinstance(spec, dict):
            if "quantiles" in spec:
                return cls("quantiles", list(spec["quantiles"]), int(spec.get("refine", EPSILON_REFINE_POINTS)))
            if {"min", "max", "n"} <= set(spec):
                return cls("values", np.linspace(spec["min"], spec["max"], int(spec["n"])).tolist(), int(spec.get("refine", 0)))
            raise ValueError(f"epsilon: expected 'quantiles' or 'min/max/n', got {sorted(spec)}")
        return cls("values", [float(e) for e in spec], 0)

    def resolve(self, dl_pred: np.ndarray, random_state: int = RANDOM_SEED) -> np.ndarray:
        """The candidate epsilons for one fitted collective."""
        if self.kind == "quantiles":
            return quantile_grid(dl_pred, self.values, random_state=random_state)
        return np.asarray(self.values, dtype=float)


def quantile_level(dl_pred: np.ndarray, epsilon: float, random_state: int = RANDOM_SEED) -> float:
    """The share of prediction differences on D_l that are below ``epsilon`` (for reporting)."""
    diffs = prediction_differences(dl_pred, random_state=random_state)
    return float(np.mean(diffs <= epsilon))
