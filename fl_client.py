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
fl_client.py

Flower FL client implementing local training with DP-SGD (Sec 3.2.2, 3.6.3).
Each simulated hospital site runs one instance of this client, pointed at
its own data_prepared/fl_client_{i}/ folder produced by prepare_datasets.py.

Run (example, 5 terminals / processes, one per client):
    python fl_client.py --client_id 0 --server_address 127.0.0.1:8080
"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import flwr as fl

from model import build_hybridneuro, CLASS_NAMES
from augmentation import build_dataset

# NOTE: tensorflow-privacy is unmaintained since Feb 2024 and does not
# support TensorFlow 2.16+ / Python 3.12+ (which Colab now ships by
# default), so it cannot be installed there. dp_sgd.py implements the same
# mechanism (per-example clipping + Gaussian noise + RDP privacy accounting)
# directly with no broken dependency chain.
from dp_sgd import DPSGDTrainer, compute_epsilon
from train_config import (
    LEARNING_RATE,
    BATCH_SIZE,
    LOCAL_EPOCHS,
    DP_L2_NORM_CLIP,
    DP_NOISE_MULTIPLIER,
    DP_TARGET_DELTA,
)



def build_client_datasets(client_dir: Path, batch_size=BATCH_SIZE, val_split=0.15):
    """Loads one FL client's local data and returns train/val tf.data datasets."""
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
    return train_ds, val_ds, len(train_paths), len(val_paths)


class HybridNeuroClient(fl.client.NumPyClient):
    def __init__(self, client_id: int, data_root: Path):
        self.client_id = client_id
        client_dir = data_root / f"fl_client_{client_id}"
        self.train_ds, self.val_ds, self.n_train, self.n_val = build_client_datasets(client_dir)

        self.model = build_hybridneuro()

        self.trainer = DPSGDTrainer(
    self.model,
    l2_norm_clip=DP_L2_NORM_CLIP,
    noise_multiplier=DP_NOISE_MULTIPLIER,
    learning_rate=LEARNING_RATE,
)
        # kept for model.evaluate() only; DPSGDTrainer handles training itself
        self.model.compile(
optimizer=tf.keras.optimizers.SGD(
    learning_rate=LEARNING_RATE,
    momentum=0.9,
),            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )

    def get_parameters(self, config):
        return self.model.get_weights()

    def set_parameters(self, parameters):
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        loss_history = self.trainer.fit(self.train_ds, epochs=LOCAL_EPOCHS, verbose=True)

        # Privacy accounting for this client's local training (Sec 3.6.3)
        epsilon, steps = compute_epsilon(
            num_examples=self.n_train,
            batch_size=BATCH_SIZE,
noise_multiplier=DP_NOISE_MULTIPLIER,
epochs=LOCAL_EPOCHS,
delta=DP_TARGET_DELTA,
        )
        print(f"[Client {self.client_id}] Privacy: epsilon={epsilon:.4f} at "
      f"delta={DP_TARGET_DELTA} after {steps} steps")

        return (
            self.get_parameters(config={}),
            self.n_train,
            {"loss": float(loss_history[-1]), "epsilon": float(epsilon)},
        )

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, acc = self.model.evaluate(self.val_ds, verbose=0)
        return float(loss), self.n_val, {"accuracy": float(acc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--client_id", type=int, required=True)
    parser.add_argument("--server_address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--data_root", type=str, default="data_prepared")
    args = parser.parse_args()

    client = HybridNeuroClient(args.client_id, Path(args.data_root))
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
