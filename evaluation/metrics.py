"""Evaluation metric helpers (Wilson 95% CI, percentages, percentiles)."""

from __future__ import annotations

import math


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval bounds as percentages."""
    if total == 0:
        return (0.0, 0.0)
    phat = successes / total
    denom = 1.0 + (z * z) / total
    center = (phat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def pct(num: int, den: int) -> float:
    """Return percentage rounded to 2 decimals, or 0.0 when denominator is 0."""
    return round((num / den) * 100.0, 2) if den else 0.0


def p95(values: list[float]) -> float:
    """Return 95th percentile of a list of latency measurements."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    return round(ordered[idx], 4)
