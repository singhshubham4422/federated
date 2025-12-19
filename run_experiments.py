from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List

import flwr as fl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from client import FederatedClient
from dataset import get_mnist_loaders
from model import MnistCNN
from server import SecureAggregationStrategy, get_shapes
from utils.config import DROPOUT_RATES, PROTOCOLS, ExperimentConfig
from utils.metrics import MetricsLogger, RoundLog


def make_client_fn(train_loaders, test_loader, cfg: ExperimentConfig, shapes):
    def client_fn(context: fl.common.Context):
        cid = str(context.node_id)
        idx = int(context.node_id) % len(train_loaders)
        client = FederatedClient(
            cid=cid,
            train_loader=train_loaders[idx],
            test_loader=test_loader,
            local_epochs=cfg.local_epochs,
            lr=cfg.lr,
            momentum=cfg.momentum,
            shapes=shapes,
            base_seed=cfg.base_seed,
        )
        return client.to_client()

    return client_fn


def run_single_experiment(protocol: str, dropout_rate: float, cfg: ExperimentConfig, logger: MetricsLogger) -> None:
    client_loaders, test_loader = get_mnist_loaders(
        num_clients=cfg.num_clients,
        batch_size=cfg.batch_size,
        alpha=cfg.dirichlet_alpha,
        seed=cfg.base_seed,
        data_dir=cfg.data_dir,
    )
    shapes = get_shapes()
    client_fn = make_client_fn(client_loaders, test_loader, cfg, shapes)

    eval_fn = None
    # Centralized evaluation uses the test loader for reproducible accuracy tracking.
    def centralized_eval(server_round: int, parameters, config):
        model = MnistCNN()
        # Flower may pass list-of-ndarrays or Parameters; normalize to ndarrays.
        if isinstance(parameters, list):
            weights = parameters
        else:
            weights = fl.common.parameters_to_ndarrays(parameters)
        state_dict = model.state_dict()
        for key, w in zip(state_dict.keys(), weights):
            state_dict[key] = torch.tensor(w)
        model.load_state_dict(state_dict)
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

    strategy = SecureAggregationStrategy(
        protocol=protocol,
        dropout_rate=dropout_rate,
        base_seed=cfg.base_seed,
        shapes=shapes,
        eval_fn=centralized_eval,
    )

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=cfg.num_clients,
        config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1},
    )

    # Extract metrics per round (support newer/older Flower History fields)
    fit_metrics = getattr(history, "metrics_distributed_fit", None) or getattr(history, "metrics_distributed", {})
    acc_series = dict(history.metrics_centralized.get("accuracy", []))
    agg_success = dict(fit_metrics.get("aggregation_success", []))
    bytes_pc = dict(fit_metrics.get("bytes_per_client", []))
    round_time = dict(fit_metrics.get("round_time", []))

    for rnd in range(1, cfg.num_rounds + 1):
        logger.log(
            RoundLog(
                round=rnd,
                protocol=protocol,
                dropout_rate=dropout_rate,
                accuracy=acc_series.get(rnd, 0.0),
                round_time=round_time.get(rnd, 0.0),
                bytes_per_client=bytes_pc.get(rnd, 0.0),
                aggregation_success=bool(agg_success.get(rnd, False)),
            )
        )


def plot_results(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    out_dir = csv_path.parent

    # Accuracy vs rounds for each protocol/dropout
    for protocol in PROTOCOLS:
        subset = df[df.protocol == protocol]
        plt.figure()
        for dr in subset.dropout_rate.unique():
            sub2 = subset[subset.dropout_rate == dr]
            plt.plot(sub2["round"], sub2["accuracy"], label=f"dropout={dr}")
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.title(f"Accuracy vs rounds ({protocol})")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / f"accuracy_rounds_{protocol}.png")
        plt.close()

    # Dropout vs accuracy (final round)
    plt.figure()
    finals = df.groupby(["protocol", "dropout_rate"]).tail(1)
    for protocol in PROTOCOLS:
        sub = finals[finals.protocol == protocol]
        plt.plot(sub["dropout_rate"], sub["accuracy"], marker="o", label=protocol)
    plt.xlabel("Dropout rate")
    plt.ylabel("Final accuracy")
    plt.title("Dropout vs accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "dropout_vs_accuracy.png")
    plt.close()

    # Protocol vs training time (mean)
    plt.figure()
    times = df.groupby("protocol")["round_time"].mean().reset_index()
    plt.bar(times["protocol"], times["round_time"])
    plt.ylabel("Mean round time (s)")
    plt.title("Protocol vs mean round time")
    plt.tight_layout()
    plt.savefig(out_dir / "protocol_vs_time.png")
    plt.close()


if __name__ == "__main__":
    cfg = ExperimentConfig()
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "metrics.csv"
    logger = MetricsLogger(csv_path)

    for protocol, dr in itertools.product(PROTOCOLS, DROPOUT_RATES):
        run_single_experiment(protocol, dr, cfg, logger)

    logger.flush()
    plot_results(csv_path)
    print(f"Experiments complete. Metrics saved to {csv_path}")
