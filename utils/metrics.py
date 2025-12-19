from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class RoundLog:
    round: int
    protocol: str
    dropout_rate: float
    accuracy: float
    round_time: float
    bytes_per_client: float
    aggregation_success: bool


@dataclass
class MetricsLogger:
    csv_path: Path
    rows: List[RoundLog] = field(default_factory=list)

    def log(self, row: RoundLog) -> None:
        self.rows.append(row)

    def flush(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "round",
                "protocol",
                "dropout_rate",
                "accuracy",
                "round_time",
                "bytes_per_client",
                "aggregation_success",
            ])
            for r in self.rows:
                writer.writerow([
                    r.round,
                    r.protocol,
                    r.dropout_rate,
                    r.accuracy,
                    r.round_time,
                    r.bytes_per_client,
                    int(r.aggregation_success),
                ])


def estimate_bytes(weights: List) -> int:
    total = 0
    for w in weights:
        total += w.size * w.itemsize  # numpy arrays
    return total


def now() -> float:
    return time.time()
