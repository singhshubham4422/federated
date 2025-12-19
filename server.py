from __future__ import annotations

import math
import time
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import flwr as fl
import numpy as np
import torch
from flwr.common import MetricsAggregationFn, Scalar, ndarrays_to_parameters, parameters_to_ndarrays

from aggregation.dropout_resilient_aggregation import aggregate_dropout_resilient
from aggregation.fedavg import fedavg
from aggregation.masked_aggregation import aggregate_masked
from model import MnistCNN
from utils.metrics import estimate_bytes, now

Weights = List[np.ndarray]


def get_shapes() -> List[Tuple[int, ...]]:
    model = MnistCNN()
    return [p.detach().cpu().numpy().shape for p in model.state_dict().values()]


def decode_mask_reveal(raw: bytes, shapes: Sequence[Tuple[int, ...]]) -> Weights:
    flat = np.frombuffer(raw, dtype=np.float32)
    weights: Weights = []
    cursor = 0
    for shape in shapes:
        size = math.prod(shape)
        weights.append(flat[cursor : cursor + size].reshape(shape))
        cursor += size
    return weights


def evaluation_fn(test_loader):
    def evaluate(server_round: int, parameters, config):
        model = MnistCNN()
        weights = parameters_to_ndarrays(parameters)
        state_dict = model.state_dict()
        for key, w in zip(state_dict.keys(), weights):
            state_dict[key] = np.array(w)
        model.load_state_dict({k: torch.tensor(v) for k, v in state_dict.items()})
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        correct = 0
        total = 0
        loss_total = 0.0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                loss = criterion(outputs, target)
                loss_total += loss.item() * data.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == target).sum().item()
                total += target.size(0)
        return loss_total / total, {"accuracy": correct / total}

    return evaluate


class SecureAggregationStrategy(fl.server.strategy.FedAvg):
    def __init__(
        self,
        protocol: str,
        dropout_rate: float,
        base_seed: int,
        shapes: Sequence[Tuple[int, ...]],
        eval_fn: Optional[Callable] = None,
    ) -> None:
        super().__init__(fraction_fit=1.0, min_fit_clients=2, min_available_clients=2, evaluate_fn=eval_fn)
        self.protocol = protocol
        self.dropout_rate = dropout_rate
        self.base_seed = base_seed
        self.shapes = shapes

    def _round_seed(self, server_round: int) -> int:
        return self.base_seed + server_round * 997

    def configure_fit(self, server_round: int, parameters, client_manager):  # type: ignore[override]
        all_clients = list(client_manager.all().keys())
        rng = np.random.default_rng(self._round_seed(server_round))
        shuffled = all_clients.copy()
        rng.shuffle(shuffled)
        num_drop = int(len(shuffled) * self.dropout_rate)
        dropped = sorted(shuffled[:num_drop])
        active = sorted(shuffled[num_drop:])

        fit_ins = fl.common.FitIns(parameters, {})
        instructions = []
        for cid in active:
            cfg = {
                "protocol": self.protocol,
                "round": server_round,
                "active_ids_json": json.dumps([int(x) for x in active]),
                "dropped_ids_json": json.dumps([int(x) for x in dropped]),
                "base_seed": self._round_seed(server_round),
            }
            fit_ins = fl.common.FitIns(parameters, cfg)
            instructions.append((client_manager.clients[cid], fit_ins))
        return instructions

    def aggregate_fit(self, server_round: int, results, failures):  # type: ignore[override]
        start = now()
        actual_dropout = max(0.0, self.dropout_rate - len(results) / max(1, len(results) + len(failures)))

        if len(results) == 0:
            return None, {}

        # Decode client results
        processed = []
        total_bytes = 0
        for _, fit_res in results:
            weights = parameters_to_ndarrays(fit_res.parameters)
            num_examples = fit_res.num_examples
            bytes_sent = fit_res.metrics.get("bytes_sent", estimate_bytes(weights))
            total_bytes += bytes_sent
            if self.protocol == "dropout_resilient":
                raw_reveal = fit_res.metrics.get("mask_reveal", b"")
                reveal = decode_mask_reveal(raw_reveal, self.shapes) if raw_reveal else [np.zeros_like(w) for w in weights]
                processed.append((weights, num_examples, reveal))
            else:
                processed.append((weights, num_examples))

        if self.protocol == "fedavg":
            aggregated = fedavg(processed)  # type: ignore[arg-type]
            success = True
        elif self.protocol == "masked":
            aggregated, success = aggregate_masked(processed, {"dropout_rate": self.dropout_rate, "actual_dropout": actual_dropout})
        else:
            aggregated, success = aggregate_dropout_resilient(processed, {"actual_dropout": actual_dropout})

        elapsed = now() - start
        metrics = {
            "aggregation_success": success,
            "bytes_per_client": total_bytes / len(results),
            "round_time": elapsed,
        }
        return ndarrays_to_parameters(aggregated), metrics

    def aggregate_evaluate(self, server_round, results, failures):  # type: ignore[override]
        return super().aggregate_evaluate(server_round, results, failures)
