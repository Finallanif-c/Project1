from __future__ import annotations

from typing import Iterable

import numpy as np


def match_timestamps(left_ts: Iterable[float], right_ts: Iterable[float], max_delta_s: float) -> list[tuple[int, int, float]]:
    left = np.asarray(list(left_ts), dtype=np.float64)
    right = np.asarray(list(right_ts), dtype=np.float64)
    matches: list[tuple[int, int, float]] = []
    if left.size == 0 or right.size == 0:
        return matches
    right_used: set[int] = set()
    for i, ts in enumerate(left):
        diffs = np.abs(right - ts)
        order = np.argsort(diffs)
        for j in order:
            if int(j) in right_used:
                continue
            delta = float(diffs[j])
            if delta <= max_delta_s:
                right_used.add(int(j))
                matches.append((i, int(j), delta))
                break
            break
    return matches
