from __future__ import annotations

from typing import List, Tuple

import numpy as np

Weights = List[np.ndarray]


def fedavg(weights_and_sizes: List[Tuple[Weights, int]]) -> Weights:
    total_examples = sum(n for _, n in weights_and_sizes)
    if total_examples == 0:
        raise ValueError("Total examples is zero; cannot aggregate.")
    agg = [np.zeros_like(w) for w in weights_and_sizes[0][0]]
    for w, n in weights_and_sizes:
        for i, param in enumerate(w):
            agg[i] += param * n
    return [param / total_examples for param in agg]
