from __future__ import annotations

import random
from typing import List, Tuple


def choose_active_clients(
    all_client_ids: List[str],
    dropout_rate: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    shuffled = all_client_ids[:]
    rng.shuffle(shuffled)
    num_drop = int(len(shuffled) * dropout_rate)
    dropped = sorted(shuffled[:num_drop])
    active = sorted(shuffled[num_drop:])
    return active, dropped
