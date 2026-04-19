from __future__ import annotations

import numpy as np


def ema(previous: np.ndarray | None, current: np.ndarray | None, alpha: float) -> np.ndarray | None:
    if current is None:
        return previous
    current_arr = np.asarray(current, dtype=np.float64)
    if previous is None:
        return current_arr.copy()
    prev_arr = np.asarray(previous, dtype=np.float64)
    return alpha * current_arr + (1.0 - alpha) * prev_arr
