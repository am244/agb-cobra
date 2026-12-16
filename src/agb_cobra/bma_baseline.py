"""Bayesian model averaging with Expectation-Maximization (BEM): the baseline.

Method: Picard, Henry, Mortier, Trotta and Saint-Andre (2012, Forest Science 58:15-23), "BMA of
deterministic models", and Picard, Besic, Meliho, Sainte-Marie, Mortier and Legay (2025,
Ecological Modelling 510:111355). Each model k has a weight w_k, the posterior probability that
it is the model that generated an observation; the weights sum to one. The distribution of the
response is the finite mixture

    f(y | x) = sum_k  w_k  phi(y ; M_k(x), sigma_k),

phi being the normal density (2012, eq. 7). The weights w_k and the standard deviations sigma_k
are estimated by maximum likelihood with the EM algorithm; the prediction is the weighted mean
sum_k w_k M_k(x). As in the 2012 paper the mixture is fitted to log-transformed biomass, which
stabilises the variance.

The EM loop is a line-by-line port of ``bmabern.data.frame`` in the R code published with the
2025 paper (supplementary file mmc4.r):

    R code (2025)                                   here
    --------------------------------------------   --------------------------------------------
    w <- rep(1/K, K);  z <- matrix(1/K, n, K)       same initial values
    E step: new.z <- sweep(lik, 2, w, "*");         same, with lik the likelihood of each
            new.z <- new.z / rowSums(new.z)         observation under each model
    M step: new.w <- colMeans(new.z)                same
    delta <- max(abs(z - new.z), abs(w - new.w))    same
    while (delta > epsilon & iter < maxiter)        same, epsilon = 1e-6, maxiter = 1e5

Two alignments with this study, and nothing else:

  * the response. The 2025 code is written for presence / absence, so its likelihood is
    Bernoulli, q^y (1 - q)^(1 - y). Biomass is continuous, so the likelihood is the normal density
    of the 2012 paper, and the M step also updates sigma_k with the 2012 formula
    sigma_k^2 = sum_i z_ik (y_i - M_k(x_i))^2 / sum_i z_ik. (The likelihood is computed on the log
    scale and normalised with log-sum-exp, which gives the same numbers without underflow.)
    sigma_k has no counterpart in the R code; it starts from the root mean squared residual of
    model k. Biomass is transformed as log(1 + AGB), observed and predicted, after setting
    predictions below zero to zero: some machines predict zero or less, for which the logarithm
    is not defined. Predictions are returned to kg with exp(. + s^2 / 2) - 1, the
    correction factor exp(s^2 / 2) of Picard et al. (2015, Annals of Forest Science), with s^2 the BMA
    predictive variance of the tree (between-model plus within-model). ``correction=False`` gives
    exp(.) - 1.
  * the models and data. The models are the machines fitted on D_k (all of the "identity" kind
    in the R code: their predictions are used as given, nothing is refitted), and the weights are
    estimated on D_l, so BEM receives exactly the data COBRA receives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.special import logsumexp

from .config import BEM_EPSILON, BEM_MAX_ITERATIONS, BMA_CORRECTION


def _transform(values: np.ndarray, scale: str) -> np.ndarray:
    """Biomass on the scale the mixture is fitted on: log(1 + AGB), as elsewhere in the package, or kg."""
    values = np.asarray(values, dtype=float)
    if scale == "log":
        return np.log1p(np.clip(values, 0.0, None))
    if scale == "kg":
        return values
    raise ValueError(f"scale must be 'log' or 'kg', got {scale!r}")


def _log_normal_density(y: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """log phi(y_i ; mean_ik, sigma_k) as an (n, K) array."""
    return -0.5 * np.log(2 * np.pi) - np.log(sigma)[None, :] - 0.5 * ((y[:, None] - mean) / sigma[None, :]) ** 2


@dataclass
class BEM:
    """Bayesian model averaging of fixed predictions, fitted with the EM algorithm.

    scale    "log" (default, as in Picard et al. 2012) or "kg"
    correction  correct the back-transformation from the log scale to kg (default). It has no effect
             with scale="kg", where nothing is back-transformed.
    epsilon  convergence threshold on the largest change in any weight or latent probability
    maxiter  maximum number of EM iterations

    Fitted attributes: ``weights_`` (K,), ``sigma_`` (K,), ``latent_`` (n, K) the probability that
    each model generated each observation, ``n_iter_``, ``converged_``.
    """

    scale: str = "log"
    correction: bool = BMA_CORRECTION
    epsilon: float = BEM_EPSILON
    maxiter: int = BEM_MAX_ITERATIONS
    weights_: Optional[np.ndarray] = field(default=None, init=False)
    sigma_: Optional[np.ndarray] = field(default=None, init=False)
    latent_: Optional[np.ndarray] = field(default=None, init=False)
    n_iter_: int = field(default=0, init=False)
    converged_: bool = field(default=False, init=False)

    def fit(self, dl_pred: np.ndarray, y_l: np.ndarray) -> "BEM":
        """dl_pred: (K, n) predictions of the K models for the n calibration trees; y_l: (n,) observed AGB."""
        m = _transform(dl_pred, self.scale).T                       # (n, K)
        y = _transform(y_l, self.scale)
        n, K = m.shape
        # initialization (R: w <- rep(1/K, K); z <- matrix(1/K, n, K)); sigma from equally weighted residuals
        w = np.full(K, 1.0 / K)
        z = np.full((n, K), 1.0 / K)
        sigma = np.sqrt(np.maximum(np.mean((y[:, None] - m) ** 2, axis=0), np.finfo(float).tiny))
        delta, iteration = np.inf, 0
        while delta > self.epsilon and iteration < self.maxiter:
            # E step
            log_lik = _log_normal_density(y, m, sigma) + np.log(w)[None, :]
            new_z = np.exp(log_lik - logsumexp(log_lik, axis=1, keepdims=True))
            # M step
            new_w = new_z.mean(axis=0)
            sigma = np.sqrt(np.maximum((new_z * (y[:, None] - m) ** 2).sum(axis=0) / np.maximum(new_z.sum(axis=0), np.finfo(float).tiny),
                                       np.finfo(float).tiny))
            # checking convergence
            iteration += 1
            delta = max(np.abs(z - new_z).max(), np.abs(w - new_w).max())
            z, w = new_z, np.maximum(new_w, np.finfo(float).tiny)
        self.weights_, self.sigma_, self.latent_ = w / w.sum(), sigma, z
        self.n_iter_, self.converged_ = iteration, bool(delta <= self.epsilon)
        return self

    def predict(self, test_pred: np.ndarray) -> np.ndarray:
        """Weighted mean of the models' predictions on the fitting scale, returned in kg."""
        if self.weights_ is None:
            raise RuntimeError("call fit first")
        mean = self.weights_ @ _transform(test_pred, self.scale)
        if self.correction and self.scale == "log":
            variance = self.variance(test_pred)
            mean = mean + (variance["between"] + variance["within"]) / 2
        return np.expm1(mean) if self.scale == "log" else mean

    def variance(self, test_pred: np.ndarray) -> Dict[str, np.ndarray]:
        """Between-model and within-model variance on the fitting scale (2012 paper; R: predict.bma)."""
        m = _transform(test_pred, self.scale)
        mean = self.weights_ @ m
        return {"between": self.weights_ @ (m - mean[None, :]) ** 2, "within": np.full(m.shape[1], float(self.weights_ @ self.sigma_ ** 2))}

    def weight_table(self, names: Sequence[str]) -> Dict[str, float]:
        return {n: float(w) for n, w in zip(names, self.weights_)}


__all__ = ["BEM"]
