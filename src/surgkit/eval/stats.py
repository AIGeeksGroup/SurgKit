"""Statistics for reporting evaluation results.

Success rates in robot learning are proportions estimated from tens of
episodes, so every number needs an interval and every comparison a test.
The functions here cover what a benchmark table needs and use NumPy only.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred to the normal ("Wald") interval, which is wrong near 0 and 1 and
    for small ``n`` -- exactly where success rates live.
    """
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    # At the extremes the bound is exactly 0 or 1; avoid returning 1e-17.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    confidence: float = 0.95,
    n_boot: int = 10000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap interval of ``statistic`` over ``values``."""
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return (float("nan"), float("nan"))
    if data.size == 1:
        return (float(data[0]), float(data[0]))
    rng = np.random.default_rng(seed)
    index = rng.integers(0, data.size, size=(n_boot, data.size))
    if statistic is np.mean:
        estimates = data[index].mean(axis=1)
    else:
        estimates = np.array([statistic(data[row]) for row in index])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
    return (float(low), float(high))


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    confidence: float = 0.95,
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """Mean difference ``a - b`` over paired episodes, with interval and p-value.

    ``a[i]`` and ``b[i]`` must come from the same episode seed.  The two-sided
    p-value is the bootstrap probability that the difference has the opposite
    sign, doubled.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("paired samples must be 1-D and of equal length")
    if x.size == 0:
        raise ValueError("no paired samples")
    diff = x - y
    rng = np.random.default_rng(seed)
    index = rng.integers(0, diff.size, size=(n_boot, diff.size))
    estimates = diff[index].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
    tail = min(float(np.mean(estimates <= 0.0)), float(np.mean(estimates >= 0.0)))
    return {
        "difference": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "p_value": float(min(1.0, 2.0 * tail)),
        "n": int(diff.size),
    }


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    """Exact McNemar test for two policies' success on the same episodes.

    Only discordant pairs carry information: ``b01`` episodes where only ``b``
    succeeded and ``b10`` where only ``a`` did.  Under the null hypothesis each
    discordant pair is a fair coin; the p-value is the two-sided binomial tail.
    """
    x = np.asarray(a, dtype=bool)
    y = np.asarray(b, dtype=bool)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("paired samples must be 1-D and of equal length")
    b10 = int(np.sum(x & ~y))
    b01 = int(np.sum(~x & y))
    n = b10 + b01
    if n == 0:
        p_value = 1.0
    else:
        k = min(b10, b01)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
        p_value = min(1.0, 2.0 * tail)
    return {"a_only": b10, "b_only": b01, "p_value": float(p_value), "n": int(x.size)}


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, in the order given.

    Use it whenever one table reports more than one comparison.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return [float(v) for v in adjusted]


def summarize(values: Sequence[float], *, confidence: float = 0.95, seed: int = 0) -> Dict[str, Optional[float]]:
    """Mean, sample standard deviation and bootstrap interval of the mean."""
    data = np.asarray([v for v in values if v is not None], dtype=np.float64)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return {"n": 0, "mean": None, "std": None, "low": None, "high": None}
    low, high = bootstrap_ci(data, confidence=confidence, seed=seed)
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
        "low": low,
        "high": high,
    }
