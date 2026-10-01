"""
DEPRECATED — not used by the current pipeline.

Superseded by run_fl_simulation.py, which runs server+clients in one
process via Flower's simulation engine (fragile multi-terminal setup
was the reason for the switch — see that file's docstring). Kept only
for reference to the earlier distributed architecture. Config values
here do NOT reflect the current corrected hyperparameters — see
train_config.py for those.
"""

"""
fl_server.py

Flower FL server: FedAvg aggregation across K=5 simulated hospital clients
(Sec 3.2.2, FR5). Run this first, then start 5 fl_client.py processes
pointed at this server's address.

Run:
    python fl_server.py --rounds 20 --min_clients 5
"""

import argparse
from pathlib import Path

import flwr as fl
from flwr.common import ndarrays_to_parameters

from model import build_hybridneuro


def weighted_average(metrics):
    """Aggregate client accuracies weighted by number of local examples."""
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}


def get_initial_parameters():
    model = build_hybridneuro()
    return ndarrays_to_parameters(model.get_weights())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)          # T, Sec 3.2.2
    parser.add_argument("--min_clients", type=int, default=5)      # K, Sec 3.2.2
    parser.add_argument("--server_address", type=str, default="0.0.0.0:8080")
    args = parser.parse_args()

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
        fit_metrics_aggregation_fn=weighted_average,
        initial_parameters=get_initial_parameters(),
    )

    history = fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    print("\n=== FL Training Complete ===")
    print("Losses (distributed):", history.losses_distributed)
    print("Accuracy (distributed):", history.metrics_distributed)


if __name__ == "__main__":
    main()
