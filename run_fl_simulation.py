"""
run_fl_simulation.py

Runs the full FL+DP training loop (Sec 3.2.2, FR5) in ONE process, using
Flower's simulation engine instead of separate server/client terminals.

WHY THIS REPLACES fl_server.py + fl_client.py:
Running 5 clients + 1 server as 6 separate WSL terminals is fragile -
any accidental keypress, terminal focus change, or timing issue kills the
connection ("Connection refused" errors). Flower's simulation mode runs
everything inside a single Python process instead, which is also the
standard approach for FL *research* (as opposed to genuinely distributed
production deployments across real separate machines).

Run (single command, single terminal, GPU used automatically if available):
    python run_fl_simulation.py --rounds 20 --num_clients 5

You do NOT need fl_server.py or fl_client.py running separately anymore
(both deprecated - see their docstrings).

=============================================================================
CHANGELOG -- corrected configuration after Run 1 diverged (loss 2.1 -> 7.7):
=============================================================================
Run 1 (diverged): noise=0.8, LR=0.05, batch=8   -> loss rose every round
Run 0 (plateaued): noise=1.1, LR=0.01, batch=32 -> ~49.5% acc, near-random
                    per-class recall
Run 2 (this file): noise=0.8, LR=0.01, batch=32, microbatch=4, LR decay,
                    class-weighted loss -> see train_config.py for the
                    full reasoning behind each corrected value. All
                    hyperparameters now imported from train_config.py
                    (single source of truth for Chapter 4).
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import flwr as fl
from flwr.client import Client, ClientApp, NumPyClient
from flwr.server import ServerApp, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.simulation import run_simulation
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays

from model import build_hybridneuro, CLASS_NAMES
from augmentation import build_dataset
from dp_sgd import DPSGDTrainer, compute_epsilon, compute_class_weights_from_labels
from train_config import (
    DP_L2_NORM_CLIP as L2_NORM_CLIP,
    DP_NOISE_MULTIPLIER as NOISE_MULTIPLIER,
    LOCAL_EPOCHS,
    BATCH_SIZE as LOCAL_BATCH_SIZE,
    DP_TARGET_DELTA as TARGET_DELTA,
    LEARNING_RATE,
    MICROBATCH_SIZE,
    LR_DECAY_PER_ROUND,
)

CHECKPOINT_DIR = Path("checkpoints")
NUM_CLASSES = len(CLASS_NAMES)


def build_client_datasets(client_dir: Path, batch_size=LOCAL_BATCH_SIZE, val_split=0.15):
    paths, labels = [], []
    for cls_idx, cls in enumerate(CLASS_NAMES):
        cls_dir = client_dir / cls
        if not cls_dir.exists():
            continue
        for img_path in cls_dir.glob("*"):
            paths.append(str(img_path))
            labels.append(cls_idx)

    paths, labels = np.array(paths), np.array(labels)
    idx = np.random.RandomState(42).permutation(len(paths))
    paths, labels = paths[idx], labels[idx]

    n_val = int(len(paths) * val_split)
    val_paths, val_labels = paths[:n_val], labels[:n_val]
    train_paths, train_labels = paths[n_val:], labels[n_val:]

    train_ds = build_dataset(train_paths, train_labels, batch_size=batch_size, training=True)
    val_ds = build_dataset(val_paths, val_labels, batch_size=batch_size, training=False)
    return train_ds, val_ds, len(train_paths), len(val_paths), train_labels


class HybridNeuroClient(NumPyClient):
    def __init__(self, client_id: int, data_root: Path):
        self.client_id = client_id
        client_dir = data_root / f"fl_client_{client_id}"
        (self.train_ds, self.val_ds, self.n_train, self.n_val,
         train_labels) = build_client_datasets(client_dir)

        self.class_weights = compute_class_weights_from_labels(
            train_labels, num_classes=NUM_CLASSES
        )
        print(f"[Client {self.client_id}] class weights: "
              f"{ {CLASS_NAMES[c]: round(w, 3) for c, w in self.class_weights.items()} }")

        self.model = build_hybridneuro()
        self.trainer = DPSGDTrainer(
            self.model,
            l2_norm_clip=L2_NORM_CLIP,
            noise_multiplier=NOISE_MULTIPLIER,
            learning_rate=LEARNING_RATE,
            microbatch_size=MICROBATCH_SIZE,
            class_weights=self.class_weights,
        )
        self.model.compile(
            optimizer=tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )

    def get_parameters(self, config):
        return self.model.get_weights()

    def set_parameters(self, parameters):
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        server_round = int(config.get("server_round", 1))
        round_offset = int(config.get("round_offset", 0))
        effective_round = server_round + round_offset
        decayed_lr = LEARNING_RATE * (LR_DECAY_PER_ROUND ** (effective_round - 1))
        self.trainer.set_learning_rate(decayed_lr)

        loss_history = self.trainer.fit(self.train_ds, epochs=LOCAL_EPOCHS, verbose=True)

        epsilon, steps = compute_epsilon(
            num_examples=self.n_train, batch_size=LOCAL_BATCH_SIZE,
            noise_multiplier=NOISE_MULTIPLIER, epochs=LOCAL_EPOCHS, delta=TARGET_DELTA,
        )
        print(f"[Client {self.client_id}] round={effective_round} (session round={server_round}) "
              f"lr={decayed_lr:.5f} epsilon={epsilon:.4f} at delta={TARGET_DELTA} after {steps} steps, "
              f"final_loss={loss_history[-1]:.4f}")

        return (
            self.get_parameters(config={}), self.n_train,
            {"loss": float(loss_history[-1]), "epsilon": float(epsilon)},
        )

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, acc = self.model.evaluate(self.val_ds, verbose=0)
        return float(loss), self.n_val, {"accuracy": float(acc)}


def enable_tf_gpu_growth():
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"[warn] Could not set memory growth on {gpu}: {e}")


def make_client_fn(data_root: Path):
    def client_fn(context: Context) -> Client:
        enable_tf_gpu_growth()
        client_id = int(context.node_config["partition-id"])
        return HybridNeuroClient(client_id, data_root).to_client()
    return client_fn


def weighted_average(metrics):
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}


class CheckpointingFedAvg(FedAvg):
    def __init__(self, *args, checkpoint_dir: Path, template_model, round_offset: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.template_model = template_model
        self.round_offset = round_offset

    def configure_fit(self, server_round, parameters, client_manager):
        client_instructions = super().configure_fit(server_round, parameters, client_manager)
        for _, fit_ins in client_instructions:
            fit_ins.config["server_round"] = server_round
            fit_ins.config["round_offset"] = self.round_offset
        return client_instructions

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        effective_round = server_round + self.round_offset

        if aggregated_parameters is not None:
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            self.template_model.set_weights(ndarrays)

            round_path = self.checkpoint_dir / f"round_{effective_round:03d}.weights.h5"
            latest_path = self.checkpoint_dir / "latest.weights.h5"
            self.template_model.save_weights(round_path)
            self.template_model.save_weights(latest_path)

            print(f"[Checkpoint] Saved global model after round {effective_round} "
                  f"(session round {server_round}) -> {latest_path}")
        else:
            print(f"[Checkpoint] Round {effective_round} (session round {server_round}): "
                  f"no aggregated parameters (all clients may have failed) - nothing saved this round.")

        return aggregated_parameters, aggregated_metrics


def load_initial_parameters(checkpoint_path: Path):
    model = build_hybridneuro()
    model.load_weights(checkpoint_path)
    print(f"Resumed from checkpoint: {checkpoint_path}")
    return ndarrays_to_parameters(model.get_weights())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--data_root", type=str, default="data_prepared")
    parser.add_argument("--resume", action="store_true",
                         help="Resume from checkpoints/latest.weights.h5 if it exists, "
                              "instead of starting a fresh model.")
    parser.add_argument("--backup_dir", type=str, default="/mnt/e/result",
                         help="Folder to copy the final checkpoint into after training "
                              "completes (default: E:\\result via WSL mount).")
    parser.add_argument("--start_round", type=int, default=1,
                         help="The FL round number this session's round 1 actually "
                              "corresponds to, for LR-decay continuity across --resume "
                              "sessions. E.g. after a 20-round run, resume with "
                              "--start_round 21 so the LR schedule continues decaying "
                              "instead of restarting from round 1's full LR.")
    args = parser.parse_args()

    data_root = Path(args.data_root)

    enable_tf_gpu_growth()

    template_model = build_hybridneuro()

    latest_ckpt = CHECKPOINT_DIR / "latest.weights.h5"
    if args.resume and latest_ckpt.exists():
        initial_parameters = load_initial_parameters(latest_ckpt)
    else:
        if args.resume:
            print(f"--resume was set but no checkpoint found at {latest_ckpt} "
                  f"- starting fresh instead.")
        initial_parameters = ndarrays_to_parameters(template_model.get_weights())

    strategy = CheckpointingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.num_clients,
        min_evaluate_clients=args.num_clients,
        min_available_clients=args.num_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=initial_parameters,
        checkpoint_dir=CHECKPOINT_DIR,
        template_model=template_model,
        round_offset=args.start_round - 1,
    )

    client_app = ClientApp(client_fn=make_client_fn(data_root))

    def server_fn(context: Context):
        return fl.server.ServerAppComponents(
            strategy=strategy, config=ServerConfig(num_rounds=args.rounds)
        )

    server_app = ServerApp(server_fn=server_fn)

    gpus_available = len(tf.config.list_physical_devices("GPU")) > 0
    if gpus_available:
        backend_config = {
            "client_resources": {"num_cpus": 1, "num_gpus": 0.2},
            "actor": {"max_restarts": -1},
        }
        print("GPU detected - clients will share GPU memory (0.2 GPU each, up to 5 concurrent).")
        print("Actor auto-restart enabled (max_restarts=-1) in case a client actor crashes mid-run.")
    else:
        backend_config = {
            "client_resources": {"num_cpus": 1, "num_gpus": 0.0},
            "actor": {"max_restarts": -1},
        }
        print("No GPU detected - running on CPU (slower, but works).")

    print(f"Starting FL simulation: {args.num_clients} clients, {args.rounds} rounds, "
          f"LR={LEARNING_RATE} (decay {LR_DECAY_PER_ROUND}/round), "
          f"batch={LOCAL_BATCH_SIZE} (microbatch={MICROBATCH_SIZE}), "
          f"noise={NOISE_MULTIPLIER}, class-weighted loss enabled.")

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=args.num_clients,
        backend_config=backend_config,
    )

    print(f"\n=== Training complete. Final model saved at: "
          f"{CHECKPOINT_DIR / 'latest.weights.h5'} ===")
    print("Load it later with:")
    print("    from model import build_hybridneuro")
    print("    model = build_hybridneuro()")
    print(f"    model.load_weights('{CHECKPOINT_DIR / 'latest.weights.h5'}')")

    backup_dir = Path(args.backup_dir)
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"model_{timestamp}_rounds{args.rounds}_corrected.weights.h5"
        backup_path = backup_dir / backup_name
        shutil.copy2(CHECKPOINT_DIR / "latest.weights.h5", backup_path)
        shutil.copy2(CHECKPOINT_DIR / "latest.weights.h5", backup_dir / "latest.weights.h5")
        print(f"\n=== Backed up final model to: {backup_path} ===")
    except Exception as e:
        print(f"\n[warn] Could not back up checkpoint to {backup_dir}: {e}")
        print(f"[warn] The model is still safe at {CHECKPOINT_DIR / 'latest.weights.h5'} - "
              f"copy it manually if needed, e.g.:")
        print(f"    cp {CHECKPOINT_DIR / 'latest.weights.h5'} {args.backup_dir}/")


if __name__ == "__main__":
    main()
