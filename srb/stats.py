"""Paired comparison of two systems over the same queries."""
import numpy as np
from scipy.stats import wilcoxon


def paired(a, b, n_boot=10000, seed=0):
    """a, b: arrays of per-query scores (same query order). Returns mean difference,
    95% bootstrap CI of the mean difference, and a two-sided Wilcoxon signed-rank p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, len(d))).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b).pvalue)
    return float(d.mean()), float(lo), float(hi), p
