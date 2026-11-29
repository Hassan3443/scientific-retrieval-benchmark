"""Score fusion: reciprocal rank fusion and a weighted sum of min-max normalised scores."""
import numpy as np


def rrf(score_lists, k=60, top=1000):
    """score_lists: list of 1-D arrays (one score per doc). Returns doc index order."""
    n = len(score_lists[0])
    total = np.zeros(n)
    for s in score_lists:
        order = np.argsort(-s, kind="stable")[:top]
        total[order] += 1.0 / (k + np.arange(1, len(order) + 1))
    return total


def minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def weighted(sparse_s, dense_s, alpha):
    """alpha = weight of the dense score."""
    return alpha * minmax(dense_s) + (1 - alpha) * minmax(sparse_s)
