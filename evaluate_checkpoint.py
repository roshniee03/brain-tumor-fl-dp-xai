"""
evaluate_checkpoint.py

Loads the trained global model from checkpoints/latest.weights.h5 and runs
it against a real held-out set to get per-class accuracy, precision,
recall, F1, FDR, and a confusion matrix - the diagnostic step before
deciding whether/how to retrain.

Uses data_prepared/external_validation/ (the deduped SARTAJ set) as the
held-out test data, since it's genuinely unseen by every FL client during
training - a stronger diagnostic than re-using client validation splits.

Run:
    python evaluate_checkpoint.py
    python evaluate_checkpoint.py --data_dir data_prepared/fl_client_0  # e.g. to check one client's held-in data instead
"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from model import build_hybridneuro, CLASS_NAMES, IMG_SIZE
from evaluate import compute_metrics

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def load_and_preprocess(path):
    img = tf.io.read_file(str(path))
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method="bilinear")
    img = img.numpy() / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img.astype(np.float32)


def load_dataset(data_dir: Path):
    paths, labels = [], []
    for cls_idx, cls in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            print(f"[warn] missing class folder: {cls_dir}")
            continue
        for img_path in cls_dir.glob("*"):
            paths.append(img_path)
            labels.append(cls_idx)
    return paths, np.array(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.weights.h5")
    parser.add_argument("--data_dir", type=str, default="data_prepared/external_validation")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    print(f"Loading model and weights from {args.checkpoint} ...")
    model = build_hybridneuro()
    model.load_weights(args.checkpoint)

    data_dir = Path(args.data_dir)
    paths, y_true = load_dataset(data_dir)
    print(f"Loaded {len(paths)} images from {data_dir}")
    if len(paths) == 0:
        print("No images found - check --data_dir points to a folder with "
              "glioma/meningioma/pituitary/notumor subfolders.")
        return

    print("Running inference in batches...")
    y_pred = []
    y_conf = []
    for i in range(0, len(paths), args.batch_size):
        batch_paths = paths[i:i + args.batch_size]
        batch_imgs = np.stack([load_and_preprocess(p) for p in batch_paths])
        preds = model.predict(batch_imgs, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_conf.extend(np.max(preds, axis=1))
        if (i // args.batch_size) % 10 == 0:
            print(f"  {i + len(batch_paths)}/{len(paths)}")

    y_pred = np.array(y_pred)
    y_conf = np.array(y_conf)

    metrics = compute_metrics(y_true, y_pred)

    print("\n" + "=" * 60)
    print(f"Overall accuracy: {metrics['overall_accuracy']:.4f}")
    print(f"Mean prediction confidence: {y_conf.mean():.4f}")
    print("=" * 60)
    print("\nPer-class metrics:")
    print(metrics["per_class_df"].to_string(index=False))
    print("\nConfusion matrix (rows=true, cols=predicted):")
    print("Classes:", CLASS_NAMES)
    print(metrics["confusion_matrix"])
    print("\nsklearn classification report:")
    print(metrics["sklearn_report"])

    # Flag collapse: if the model is only predicting 1-2 classes,
    # that's a different problem than "noise is too strong everywhere"
    pred_class_counts = np.bincount(y_pred, minlength=len(CLASS_NAMES))
    print("\nPrediction distribution (how often each class was predicted):")
    for cls, count in zip(CLASS_NAMES, pred_class_counts):
        pct = 100 * count / len(y_pred)
        print(f"  {cls}: {count} ({pct:.1f}%)")
    if (pred_class_counts == 0).any():
        never_predicted = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES)) if pred_class_counts[i] == 0]
        print(f"\n[FLAG] Model NEVER predicts: {never_predicted} - "
              f"this points to class collapse, not just noise-limited accuracy.")


if __name__ == "__main__":
    main()