"""Match prior issues and promote at most one passage."""
import numpy as np


def match(similarity, histories, margin=0.03):
    """Return a history key index per probe, or -1 when confidence is low."""
    values = np.asarray(similarity, dtype=float)
    histories = np.asarray(histories, dtype=int)
    if histories.ndim != 2 or histories.shape[1] < 2:
        raise ValueError("Each history needs at least two keys")
    if values.ndim != 2 or not np.isfinite(values).all() or margin < 0:
        raise ValueError("Invalid similarities or margin")
    if histories.min() < 0 or histories.max() >= values.shape[1]:
        raise ValueError("Unknown history key")
    scores = values[:, histories].transpose(1, 0, 2)
    order = np.argsort(-scores, axis=2, kind="stable")[:, :, :2]
    best = np.take_along_axis(scores, order, axis=2)
    keys = np.take_along_axis(histories[:, None, :], order[:, :, :1], axis=2)
    return np.where(best[:, :, 0] - best[:, :, 1] >= margin, keys[:, :, 0], -1)


def promote(ranking, passage):
    """An unresolved match or a passage outside the pool leaves the list intact."""
    if passage is None or passage not in ranking:
        return list(ranking)
    return [passage] + [x for x in ranking if x != passage]
