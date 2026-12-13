"""Binary relevance, domain weighting and paired question bootstrap."""
from math import log2

import numpy as np


def ndcg(ranking, positives, k=10):
    gold = set(positives)
    if not gold or k <= 0:
        return 0.0
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(gold))))
    return 100 * sum(1 / log2(i + 2) for i, x in enumerate(ranking[:k]) if x in gold) / ideal


def contributions(scores, known, recurrence):
    """One contribution per question, averaging all its history observations."""
    if not 0 <= recurrence <= 1:
        raise ValueError("Invalid recurrence weight")
    counts = known.sum(axis=1, keepdims=True)
    n = known.shape[1]
    if (counts == 0).any() or (counts == n).any():
        raise ValueError("Each history must have both kinds of question")
    weight = np.where(known, recurrence / counts, (1 - recurrence) / (n - counts))
    return n * (weight * scores).mean(axis=0)


def paired(groups, seed=20261213, draws=10000):
    rng = np.random.default_rng(seed)
    samples = []
    for group in groups:
        idx = rng.integers(0, len(group), (draws, len(group)))
        samples.append(group[idx].mean(axis=1))
    return np.percentile(np.mean(samples, axis=0), [2.5, 97.5]).tolist()
