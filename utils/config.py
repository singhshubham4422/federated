from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    num_clients: int = 20
    clients_per_round: int = 20
    num_rounds: int = 5
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.01
    momentum: float = 0.9
    dirichlet_alpha: float = 0.5
    base_seed: int = 7
    data_dir: str = "./data"


PROTOCOLS = ["fedavg", "masked", "dropout_resilient"]
DROPOUT_RATES = [0.0, 0.1, 0.3, 0.5]
