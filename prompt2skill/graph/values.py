"""Variance-aware value estimates for noisy pass rates."""
from __future__ import annotations

import math


def wilson_interval(passes: int, n: int, z: float = 1.6449) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 90% two-sided)."""
    if n == 0:
        return (0.0, 1.0)
    p = passes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def beta_mean(passes: int, n: int, alpha: float = 1.0, beta: float = 1.0) -> float:
    """Posterior mean under a Beta(alpha, beta) prior — smoothed value for UCT."""
    return (passes + alpha) / (n + alpha + beta)
