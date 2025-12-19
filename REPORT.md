# Federated Secure Aggregation Experiment (Progress Report)

This report captures the current state of the Flower-based federated learning study comparing three aggregation protocols on MNIST with controlled client dropout.

## Project Overview
- **Goal:** Compare baseline FedAvg, mask-based secure aggregation, and dropout-resilient secure aggregation under dropout rates {0%, 10%, 30%, 50%} on MNIST using Flower simulation.
- **Model:** Fixed CNN (3 conv layers, ReLU, max-pool, FC head) shared across all experiments.
- **Data:** torchvision MNIST, non-IID client splits via Dirichlet partitioning (alpha=0.5 by default).
- **Framework:** Flower simulation (requires `flwr[simulation]` to pull Ray).

## Implemented Components
- **Model:** `model.py` defines `MnistCNN`.
- **Data:** `dataset.py` downloads MNIST, applies Dirichlet partitioning, and builds per-client DataLoaders plus a test loader.
- **Aggregation protocols:**
  - `aggregation/fedavg.py`: standard FedAvg averaging.
  - `aggregation/masked_aggregation.py`: pairwise mask-based aggregation (assumes no dropout for correct mask cancellation).
  - `aggregation/dropout_resilient_aggregation.py`: pairwise masking plus mask reveal for dropped peers to enable recovery when some clients drop.
- **Client logic:** `client.py` (Flower NumPyClient)
  - Local SGD training with configurable epochs/lr/momentum.
  - Builds pairwise Gaussian masks seeded by round/client ids.
  - For dropout-resilient, computes mask reveals for dropped peers.
  - Returns masked contributions and metadata (bytes sent, mask reveal bytes).
- **Server strategy:** `server.py`
  - Custom `SecureAggregationStrategy` selecting protocol and applying the respective aggregation routine.
  - Dropout sampling per round using a seeded RNG.
  - Aggregation metrics: success flag, bytes per client, round time.
  - Centralized evaluation hook is provided in the runner (uses test set).
- **Experiment runner:** `run_experiments.py`
  - Sweeps protocols × dropout rates.
  - Starts Flower simulation with new `client_fn(Context)` signature and converts NumPyClient via `to_client()`.
  - Logs per-round metrics to CSV and plots accuracy vs rounds, dropout vs accuracy, and protocol vs mean round time.
- **Utilities:**
  - `utils/config.py`: experiment defaults and protocol/dropout lists.
  - `utils/dropout.py`: seeded active/dropped client selection.
  - `utils/metrics.py`: logging helper, byte estimation, timestamp helper.
- **Dependencies:** `requirements.txt` uses `flwr[simulation]>=1.8.0,<2.0.0` plus torch/torchvision, pandas, matplotlib, numpy, scipy.

## How to Run (current setup)
1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Run experiments from repo root:
   ```bash
   python run_experiments.py
   ```
   Outputs: `results/metrics.csv` plus PNG plots in `results/`.

## Known Issues / Notes
- Flower warns that `start_simulation` is deprecated; current code still uses it. Future fix: adopt `flwr run` CLI or new Simulation API.
- Pairwise masking scheme is illustrative and not cryptographically strong; documented as lightweight privacy.
- Aggregation success flag is heuristic for the dropout-resilient protocol (marks success when dropout < 50%).
- Simulation may be resource-intensive on Windows; adjust `client_resources` in `run_experiments.py` if Ray reports resource pressure.

## Next Steps
- Migrate to the new Flower simulation CLI/API to remove deprecation warnings.
- Tighten aggregation success criteria and logging (e.g., verify mask recovery numerically).
- Add unit tests for masking correctness and dropout handling.
- Extend plots with confidence intervals or multiple seeds for robustness analysis.
