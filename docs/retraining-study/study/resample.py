"""Paired bootstrap over days: both models are always compared on the same resampled days."""

from functools import cache

import numpy as np

DRAWS, SEED = 10_000, 20261223


@cache
def day_draws(days: int) -> np.ndarray:
    """One row per resample: the numbers of the days that were drawn."""
    return np.random.default_rng(SEED).integers(0, days, (DRAWS, days))


@cache
def day_weights(days: int) -> np.ndarray:
    """One row per resample: how often each day was drawn. Another random stream than day_draws()."""
    return np.random.default_rng(SEED).multinomial(days, np.full(days, 1 / days), size=DRAWS)


def low(values: np.ndarray) -> float:
    """Lower end of the 95% interval."""
    return float(np.quantile(values, .025))


def high(values: np.ndarray) -> float:
    return float(np.quantile(values, .975))
