from __future__ import annotations

import numpy as np


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    gx = x @ x.T
    gy = y @ y.T
    numerator = float(np.sum(gx * gy))
    denom = float(np.sqrt(np.sum(gx * gx) * np.sum(gy * gy)))
    return numerator / denom if denom > 1e-10 else 0.0
