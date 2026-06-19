from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR

from nsmd.core.registry import register_model


@dataclass
class SklearnRegressor:
    estimator: Any
    name: str
    max_train_rows: int | None = None
    random_state: int = 42

    def _subsample(self, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.max_train_rows is None or len(X) <= self.max_train_rows:
            return X, Y
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(X), size=self.max_train_rows, replace=False)
        idx.sort()
        return X[idx], Y[idx]

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "SklearnRegressor":
        Xf, Yf = self._subsample(X, Y)
        self.estimator.fit(Xf, Yf)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = self.estimator.predict(X)
        return np.asarray(pred)

    def meta(self) -> dict[str, Any]:
        return {"name": self.name, "estimator": type(self.estimator).__name__, "max_train_rows": self.max_train_rows}


def make_ridge(cfg: dict[str, Any]) -> SklearnRegressor:
    return SklearnRegressor(Ridge(alpha=float(cfg.get("alpha", 1.0))), "ridge")


def make_elasticnet(cfg: dict[str, Any]) -> SklearnRegressor:
    base = ElasticNet(alpha=float(cfg.get("alpha", 0.001)), l1_ratio=float(cfg.get("l1_ratio", 0.2)), max_iter=int(cfg.get("max_iter", 10000)))
    return SklearnRegressor(MultiOutputRegressor(base), "elasticnet")


def make_kernel_ridge(cfg: dict[str, Any]) -> SklearnRegressor:
    gamma = cfg.get("gamma", None)
    est = KernelRidge(alpha=float(cfg.get("alpha", 1.0)), kernel=cfg.get("kernel", "rbf"), gamma=gamma)
    return SklearnRegressor(est, "kernel_ridge", max_train_rows=cfg.get("max_train_rows"))


def make_gpr(cfg: dict[str, Any]) -> SklearnRegressor:
    kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=float(cfg.get("alpha", 1e-6)))
    base = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42, optimizer=None)
    return SklearnRegressor(MultiOutputRegressor(base), "gpr", max_train_rows=int(cfg.get("max_train_rows", 5000)))


def make_gbdt(cfg: dict[str, Any]) -> SklearnRegressor:
    # Use classic GradientBoostingRegressor for the MVP. It is stable for small-to-medium
    # coefficient tables and avoids backend-specific slowdowns observed with histogram GBDT.
    base = GradientBoostingRegressor(
        n_estimators=int(cfg.get("n_estimators", cfg.get("max_iter", 80))),
        learning_rate=float(cfg.get("learning_rate", 0.05)),
        max_depth=int(cfg.get("max_depth", 3)),
        random_state=42,
    )
    return SklearnRegressor(MultiOutputRegressor(base), "gbdt")


def make_svr(cfg: dict[str, Any]) -> SklearnRegressor:
    base = SVR(C=float(cfg.get("C", 10.0)), epsilon=float(cfg.get("epsilon", 0.01)), kernel=cfg.get("kernel", "rbf"))
    return SklearnRegressor(MultiOutputRegressor(base), "svr", max_train_rows=int(cfg.get("max_train_rows", 10000)))


@register_model("ridge")
def _ridge(cfg: dict[str, Any]) -> SklearnRegressor:
    return make_ridge(cfg)


@register_model("elasticnet")
def _elasticnet(cfg: dict[str, Any]) -> SklearnRegressor:
    return make_elasticnet(cfg)


@register_model("kernel_ridge")
def _kernel_ridge(cfg: dict[str, Any]) -> SklearnRegressor:
    return make_kernel_ridge(cfg)


@register_model("gpr")
def _gpr(cfg: dict[str, Any]) -> SklearnRegressor:
    return make_gpr(cfg)


@register_model("gbdt")
def _gbdt(cfg: dict[str, Any]) -> SklearnRegressor:
    return make_gbdt(cfg)


@register_model("svr")
def _svr(cfg: dict[str, Any]) -> SklearnRegressor:
    return make_svr(cfg)
