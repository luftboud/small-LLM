"""Bootstrap confidence intervals shared by every evaluation script."""

import numpy as np


def bootstrap_ci(values, n_samples=1000, seed=0, level=0.95):
    """CI of the mean of per-example scores (accuracy, ROUGE-L, prompt-level IFEval)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_samples, len(values)))
    return _percentiles(values[idx].mean(axis=1), level)


def bootstrap_ratio_ci(numerators, denominators, n_samples=1000, seed=0, level=0.95):
    """CI of sum(numerators) / sum(denominators), resampling whole examples.

    Used for instruction-level IFEval: instructions of one prompt are resampled together.
    """
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    if len(num) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_samples, len(num)))
    return _percentiles(num[idx].sum(axis=1) / den[idx].sum(axis=1), level)


def _percentiles(stats, level):
    tail = (1 - level) / 2 * 100
    return float(np.percentile(stats, tail)), float(np.percentile(stats, 100 - tail))
