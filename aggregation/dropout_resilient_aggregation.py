from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

Weights = List[np.ndarray]


def aggregate_dropout_resilient(
    masked_and_sizes: List[Tuple[Weights, int, Weights]],
    round_cfg: Dict,
) -> Tuple[Weights, bool]:
    """
    Aggregates masked contributions with dropout handling.

    masked_and_sizes: list of (masked_contribution, num_examples, mask_reveal)
    round_cfg contains dropout metadata for logging.
    Returns aggregated weights and success flag.
    """
    total_examples = sum(n for _, n, _ in masked_and_sizes)
    if total_examples == 0:
        raise ValueError("Total examples is zero; cannot aggregate.")

    masked_sum = [np.zeros_like(w) for w in masked_and_sizes[0][0]]
    reveal_sum = [np.zeros_like(w) for w in masked_and_sizes[0][0]]
    for masked, _, reveal in masked_and_sizes:
        for i, param in enumerate(masked):
            masked_sum[i] += param
        for i, r in enumerate(reveal):
            reveal_sum[i] += r

    # Remove revealed masks, then average.
    unmasked_sum = [m - r for m, r in zip(masked_sum, reveal_sum)]
    aggregated = [param / total_examples for param in unmasked_sum]
    actual_dropout = round_cfg.get("actual_dropout", 0.0)
    success = actual_dropout < 0.5  # heuristic success definition
    return aggregated, success
