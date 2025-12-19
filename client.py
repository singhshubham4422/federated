from __future__ import annotations

import hashlib
import math
import json
from typing import Dict, List, Sequence, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from aggregation.masked_aggregation import Weights
from model import MnistCNN


# -------------------- tensor helpers --------------------

def get_weights(model: nn.Module) -> Weights:
    return [p.detach().cpu().numpy().copy() for p in model.state_dict().values()]


def set_weights(model: nn.Module, weights: Weights) -> None:
    state_dict = model.state_dict()
    for key, w in zip(state_dict.keys(), weights):
        state_dict[key] = torch.tensor(w)
    model.load_state_dict(state_dict)


def flatten_weights(weights: Weights) -> np.ndarray:
    return np.concatenate([w.reshape(-1) for w in weights])


def unflatten_weights(flat: np.ndarray, shapes: Sequence[Tuple[int, ...]]) -> Weights:
    weights: Weights = []
    cursor = 0
    for shape in shapes:
        size = math.prod(shape)
        weights.append(flat[cursor : cursor + size].reshape(shape))
        cursor += size
    return weights


# -------------------- masking utilities --------------------

def _pair_seed(round_id: int, a: int, b: int, base_seed: int) -> int:
    h = hashlib.sha256(f"{round_id}-{a}-{b}-{base_seed}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)


def build_pairwise_mask(
    client_id: int,
    peer_ids: Sequence[int],
    round_id: int,
    shapes: Sequence[Tuple[int, ...]],
    base_seed: int,
) -> Weights:
    total_mask = [np.zeros(shape, dtype=np.float32) for shape in shapes]
    for peer in peer_ids:
        if peer == client_id:
            continue
        seed = _pair_seed(round_id, min(client_id, peer), max(client_id, peer), base_seed)
        rng = np.random.default_rng(seed)
        sign = 1.0 if client_id < peer else -1.0
        for i, shape in enumerate(shapes):
            total_mask[i] += sign * rng.standard_normal(size=shape, dtype=np.float32)
    return total_mask


def extract_reveal(
    client_id: int,
    dropped_ids: Sequence[int],
    round_id: int,
    shapes: Sequence[Tuple[int, ...]],
    base_seed: int,
) -> Weights:
    reveal = [np.zeros(shape, dtype=np.float32) for shape in shapes]
    for peer in dropped_ids:
        seed = _pair_seed(round_id, min(client_id, peer), max(client_id, peer), base_seed)
        rng = np.random.default_rng(seed)
        sign = 1.0 if client_id < peer else -1.0
        for i, shape in enumerate(shapes):
            reveal[i] += sign * rng.standard_normal(size=shape, dtype=np.float32)
    return reveal


def weights_to_bytes(weights: Weights) -> bytes:
    flat = flatten_weights(weights).astype(np.float32)
    return flat.tobytes()


# -------------------- client implementation --------------------


class FederatedClient(fl.client.NumPyClient):
    def __init__(
        self,
        cid: str,
        train_loader,
        test_loader,
        local_epochs: int,
        lr: float,
        momentum: float,
        shapes: Sequence[Tuple[int, ...]],
        base_seed: int,
    ) -> None:
        self.cid = cid
        self.client_id_int = int(cid)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.local_epochs = local_epochs
        self.lr = lr
        self.momentum = momentum
        self.shapes = shapes
        self.base_seed = base_seed

    # Flower API
    def get_parameters(self, config: Dict) -> List[np.ndarray]:  # type: ignore[override]
        model = MnistCNN()
        return get_weights(model)

    def fit(self, parameters, config: Dict):  # type: ignore[override]
        protocol: str = config["protocol"]
        round_id: int = config["round"]
        active_ids: List[int] = json.loads(config["active_ids_json"])
        dropped_ids: List[int] = json.loads(config["dropped_ids_json"])
        base_seed: int = config["base_seed"]

        model = MnistCNN()
        # Flower may pass list-of-ndarrays (new) or Parameters (legacy).
        if isinstance(parameters, list):
            nds = parameters
        else:
            nds = parameters_to_ndarrays(parameters)
        set_weights(model, nds)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        optimizer = optim.SGD(model.parameters(), lr=self.lr, momentum=self.momentum)
        criterion = torch.nn.CrossEntropyLoss()
        model.train()
        for _ in range(self.local_epochs):
            for data, target in self.train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        updated_weights = get_weights(model)
        num_examples = len(self.train_loader.dataset)

        # FedAvg uses unweighted model weights; secure protocols scale by examples.
        if protocol == "fedavg":
            contribution = updated_weights
        else:
            contribution = [w * num_examples for w in updated_weights]
        mask_reveal = [np.zeros_like(w, dtype=np.float32) for w in updated_weights]

        if protocol == "masked":
            mask = build_pairwise_mask(self.client_id_int, active_ids, round_id, self.shapes, base_seed)
            masked_contribution = [c + m for c, m in zip(contribution, mask)]
        elif protocol == "dropout_resilient":
            all_peers = active_ids + dropped_ids
            mask = build_pairwise_mask(self.client_id_int, all_peers, round_id, self.shapes, base_seed)
            mask_reveal = extract_reveal(self.client_id_int, dropped_ids, round_id, self.shapes, base_seed)
            masked_contribution = [c + m for c, m in zip(contribution, mask)]
        else:
            masked_contribution = contribution

        reveal_bytes = weights_to_bytes(mask_reveal)
        metrics = {
            "bytes_sent": sum(w.nbytes for w in masked_contribution) + len(reveal_bytes),
            "mask_reveal": reveal_bytes,
        }
        # NumPyClient.fit expects (List[np.ndarray], int, Dict[str, Scalar])
        return masked_contribution, num_examples, metrics

    def evaluate(self, parameters, config):  # type: ignore[override]
        model = MnistCNN()
        # Flower may pass a list of ndarrays (new path) or Parameters (legacy)
        if isinstance(parameters, list):
            nds = parameters
        else:
            nds = parameters_to_ndarrays(parameters)
        set_weights(model, nds)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        correct = 0
        total = 0
        loss_total = 0.0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                loss = criterion(outputs, target)
                loss_total += loss.item() * data.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == target).sum().item()
                total += target.size(0)
        return loss_total / total, total, {"accuracy": correct / total}
