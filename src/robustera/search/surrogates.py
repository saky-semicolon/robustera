"""Surrogate models of the margin function ``g(s)`` on the unit hypercube.

* :class:`GPSurrogate` — Gaussian process with an ARD Matérn-5/2 kernel and
  **heteroscedastic, known noise**: each observation's bootstrap variance is placed on the
  diagonal (``alpha``), plus a small learned white-noise term for model misspecification.
* :class:`ForestSurrogate` — extremely randomised trees for mixed/higher-dimensional
  spaces. Tree-spread uncertainty is notoriously mis-calibrated, so it is rescaled by a
  factor estimated from K-fold standardised residuals before being used in
  probability-based acquisitions.

Both return predictive mean and standard deviation in margin units. Surrogate intervals
are heuristics for *where to look next*; they are never reported as guarantees.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np


def _small_blas(n: int) -> Any:
    """Single-threaded BLAS for small GP problems: multithreading tiny Cholesky solves
    only adds contention (measured: up to ~4x slower on a loaded 8-core machine)."""
    import contextlib

    if n > 400:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - threadpoolctl ships with scikit-learn
        return contextlib.nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def _white_noise_level(kernel: Any) -> float:
    """Sum of WhiteKernel noise levels inside a (sum/product) kernel tree."""
    from sklearn.gaussian_process.kernels import Product, Sum, WhiteKernel

    if isinstance(kernel, WhiteKernel):
        return float(kernel.noise_level)
    if isinstance(kernel, Sum):
        return _white_noise_level(kernel.k1) + _white_noise_level(kernel.k2)
    if isinstance(kernel, Product):  # white noise inside a product is not additive noise
        return 0.0
    return 0.0


class Surrogate(ABC):
    @abstractmethod
    def fit(self, U: np.ndarray, g: np.ndarray, se: np.ndarray | None = None) -> Surrogate: ...

    @abstractmethod
    def predict(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


class GPSurrogate(Surrogate):
    def __init__(
        self,
        seed: int = 0,
        n_restarts: int = 2,
        min_noise: float = 1e-8,
        kernel: Any = None,
        optimize: bool = True,
    ) -> None:
        self.seed = seed
        self.n_restarts = n_restarts
        self.min_noise = min_noise
        self.init_kernel = kernel
        self.optimize = optimize
        self._gp = None
        self._mu = 0.0
        self._sd = 1.0

    def fit(self, U: np.ndarray, g: np.ndarray, se: np.ndarray | None = None) -> GPSurrogate:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        U = np.atleast_2d(np.asarray(U, dtype=float))
        g = np.asarray(g, dtype=float)
        d = U.shape[1]
        self._mu = float(np.mean(g))
        self._sd = float(np.std(g)) or 1.0
        y = (g - self._mu) / self._sd
        alpha = np.full(len(g), self.min_noise)
        if se is not None:
            s = np.nan_to_num(np.asarray(se, dtype=float), nan=0.0)
            alpha = alpha + (s / self._sd) ** 2
        if self.init_kernel is not None:
            kernel = self.init_kernel
        else:
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
                length_scale=np.full(d, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5
            ) + WhiteKernel(1e-4, (1e-8, 1e-1))
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            normalize_y=False,
            n_restarts_optimizer=self.n_restarts if self.optimize else 0,
            optimizer="fmin_l_bfgs_b" if self.optimize else None,
            random_state=self.seed % (2**32 - 1),
        )
        with warnings.catch_warnings(), _small_blas(len(g)):
            warnings.simplefilter("ignore")  # convergence warnings at bounds are expected
            gp.fit(U, y)
        self._gp = gp
        return self

    @property
    def kernel_(self) -> Any:
        """Fitted kernel (hyperparameters), reusable as a warm start."""
        assert self._gp is not None, "fit first"
        return self._gp.kernel_

    def predict(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and **latent** standard deviation of g.

        scikit-learn's predictive std includes the fitted ``WhiteKernel`` noise (it is part
        of ``kernel_.diag``). The boundary is a property of the noise-free function, so the
        learned white-noise variance is removed; otherwise uncertainty near the boundary
        could never fall below the observation noise."""
        assert self._gp is not None, "fit first"
        with _small_blas(len(self._gp.y_train_)):
            m, s = self._gp.predict(np.atleast_2d(U), return_std=True)
        var = np.maximum(s**2 - _white_noise_level(self._gp.kernel_), 0.0)
        return m * self._sd + self._mu, np.maximum(np.sqrt(var) * self._sd, 1e-12)


class ForestSurrogate(Surrogate):
    def __init__(
        self, seed: int = 0, n_estimators: int = 200, calibrate: bool = True, n_folds: int = 5
    ) -> None:
        self.seed = seed
        self.n_estimators = n_estimators
        self.calibrate = calibrate
        self.n_folds = n_folds
        self.scale_ = 1.0
        self._model = None

    def _make(self) -> Any:
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=2,
            max_features=1.0,
            bootstrap=True,
            random_state=self.seed % (2**32 - 1),
            n_jobs=1,
        )

    @staticmethod
    def _spread(model: Any, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = np.stack([t.predict(U) for t in model.estimators_])
        return preds.mean(axis=0), preds.std(axis=0)

    def fit(self, U: np.ndarray, g: np.ndarray, se: np.ndarray | None = None) -> ForestSurrogate:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        g = np.asarray(g, dtype=float)
        self._noise = 0.0 if se is None else float(np.nanmean(np.asarray(se, float) ** 2))
        self._model = self._make().fit(U, g)
        self.scale_ = 1.0
        n = len(g)
        if self.calibrate and n >= 2 * self.n_folds:
            rng = np.random.default_rng(self.seed)
            folds = rng.permutation(n) % self.n_folds
            z2 = []
            for k in range(self.n_folds):
                tr, te = folds != k, folds == k
                m = self._make().fit(U[tr], g[tr])
                mu, sd = self._spread(m, U[te])
                sd = np.sqrt(sd**2 + self._noise) + 1e-12
                z2.append(((g[te] - mu) / sd) ** 2)
            self.scale_ = float(np.clip(np.sqrt(np.mean(np.concatenate(z2))), 0.5, 10.0))
        return self

    def predict(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self._model is not None, "fit first"
        mu, sd = self._spread(self._model, np.atleast_2d(U))
        return mu, np.maximum(np.sqrt(sd**2 + self._noise) * self.scale_, 1e-12)


def make_surrogate(
    kind: Literal["auto", "gp", "forest"],
    continuous: bool,
    ndim: int,
    seed: int,
    kernel: Any = None,
    optimize: bool = True,
) -> Surrogate:
    if kind == "gp" or (kind == "auto" and continuous and ndim <= 8):
        return GPSurrogate(seed=seed, kernel=kernel, optimize=optimize)
    return ForestSurrogate(seed=seed)
