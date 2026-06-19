from __future__ import annotations

import numpy as np


def coeff_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    diff = yt - yp
    rmse = np.sqrt(np.nanmean(np.abs(diff) ** 2))
    mae = np.nanmean(np.abs(diff))
    denom = np.nansum(np.abs(yt - np.nanmean(yt, axis=0, keepdims=True)) ** 2) + 1e-12
    r2 = 1.0 - float(np.nansum(np.abs(diff) ** 2) / denom)
    return {"coeff_rmse": float(rmse), "coeff_mae": float(mae), "coeff_r2": float(r2)}
