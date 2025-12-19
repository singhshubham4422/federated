from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

Weights = List[np.ndarray]


def aggregate_masked(
    masked_and_sizes: List[Tuple[Weights, int]],
    round_cfg: Dict,
) -> Tuple[Weights, bool]:
    """
    Aggregates masked client contributions.

    Assumes pairwise masks cancel when all selected clients respond.
    If dropout occurs, masks will not perfectly cancel and aggregation
    success flag will be False.
    """
    total_examples = sum(n for _, n in masked_and_sizes)
    if total_examples == 0:
        raise ValueError("Total examples is zero; cannot aggregate.")
    agg = [np.zeros_like(w) for w in masked_and_sizes[0][0]]
    for masked, n in masked_and_sizes:
        for i, param in enumerate(masked):
            agg[i] += param
    # Masks are assumed to cancel in the sum. Divide by total_examples to recover weights.
    aggregated = [param / total_examples for param in agg]
    dropout_rate = round_cfg.get("dropout_rate", 0.0)
    success = dropout_rate == 0.0 and round_cfg.get("actual_dropout", 0.0) == 0.0
    return aggregated, success
