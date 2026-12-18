"""Softmax with temperature and nucleus (top-p) filtering, as used when sampling a token."""
from __future__ import annotations

import numpy as np


def probabilities(logits, temperature: float = 1.0, top_p: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:  # greedy: all the probability goes to the best token
        out = np.zeros_like(z)
        out[int(z.argmax())] = 1.0
        return out
    z = z / temperature
    p = np.exp(z - z.max())
    p /= p.sum()
    if top_p < 1:
        order = np.argsort(-p)
        before = np.cumsum(p[order]) - p[order]  # probability ahead of each token
        p[order[before >= top_p]] = 0
        p /= p.sum()
    return p
