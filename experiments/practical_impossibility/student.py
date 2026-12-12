"""Random Fourier features + ridge student for the practical-impossibility test.

The ridge is solved from float64 Gram matrices with a lambda grid selected on
an internal validation split. The float32 normal-equation path was numerically
unstable for underdetermined / highly correlated features and produced
exploding predictions; this version is the stable baseline.
"""

import time

import numpy as np


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _gram(phi, y):
    phi = np.asarray(phi, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return phi.T @ phi, phi.T @ y


def _solve_ridge(a, b, lam):
    d = a.shape[0]
    return np.linalg.solve(a + float(lam) * np.eye(d, dtype=np.float64), b)


class RFFStudent:
    """Gaussian random Fourier features + ridge regression/classification."""

    def __init__(
        self,
        n_features=1024,
        gamma_grid=(0.5, 1.0, 2.0, 4.0, 8.0),
        lam_grid=(1e-6, 1e-3, 1e-1, 1.0, 10.0, 100.0),
        seed=0,
        val_fraction=0.2,
    ):
        self.n_features = int(n_features)
        self.gamma_grid = tuple(float(g) for g in gamma_grid)
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.seed = int(seed)
        self.val_fraction = float(val_fraction)
        self._params = {}
        self.best_gamma = None
        self.best_lam = None
        self.fit_seconds = 0.0
        self.val_r2 = None

    def _params_for(self, gamma):
        key = float(gamma)
        if key not in self._params:
            rng = np.random.default_rng(self.seed + int(round(gamma * 1000)))
            w = rng.normal(0.0, gamma, size=(2, self.n_features)).astype(np.float32)
            b = rng.uniform(0.0, 2.0 * np.pi, size=(self.n_features,)).astype(np.float32)
            self._params[key] = (w, b)
        return self._params[key]

    def _features(self, x, gamma):
        x = np.asarray(x, dtype=np.float32)
        w, b = self._params_for(gamma)
        return np.cos(x @ w + b).astype(np.float32)

    def fit(self, x, height, biome):
        t0 = time.perf_counter()
        x = np.asarray(x, dtype=np.float32)
        height = np.asarray(height, dtype=np.float64).reshape(-1)
        biome = np.asarray(biome, dtype=np.int64).reshape(-1)
        n = x.shape[0]
        if n < 8:
            raise ValueError("need at least 8 training points")

        rng = np.random.default_rng(self.seed + 17)
        idx = rng.permutation(n)
        n_val = max(1, int(round(n * self.val_fraction)))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]

        best = None
        for gamma in self.gamma_grid:
            phi_tr = self._features(x[train_idx], gamma)
            phi_val = self._features(x[val_idx], gamma)
            a, b = _gram(phi_tr, height[train_idx])
            for lam in self.lam_grid:
                beta = _solve_ridge(a, b, lam)
                pred = phi_val.astype(np.float64) @ beta
                score = r2_score(height[val_idx], pred)
                if best is None or score > best[0]:
                    best = (score, gamma, lam)

        self.val_r2, self.best_gamma, self.best_lam = best
        phi = self._features(x, self.best_gamma)
        a, b = _gram(phi, height)
        self.beta_height = _solve_ridge(a, b, self.best_lam)

        onehot = np.zeros((n, 4), dtype=np.float64)
        onehot[np.arange(n), np.clip(biome, 0, 3)] = 1.0
        a, b = _gram(phi, onehot)
        self.beta_biome = _solve_ridge(a, b, self.best_lam)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, x):
        if self.best_gamma is None:
            raise RuntimeError("fit() first")
        phi = self._features(x, self.best_gamma).astype(np.float64)
        height = phi @ self.beta_height
        biome = np.argmax(phi @ self.beta_biome, axis=1)
        return height, biome
