"""
evaluate.py

Evaluation metrics harness (Sec 3.9, FR9, NFR1). Computes accuracy,
precision, recall, F1-score, and False Discovery Rate (FDR) per class
and overall, for use in Chapter 5 Results.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report,
)

from model import CLASS_NAMES


def compute_metrics(y_true, y_pred, class_names=CLASS_NAMES):
    """
    y_true, y_pred: 1D arrays of integer class indices.
    Returns a per-class DataFrame (precision, recall, F1, FDR, support)
    plus overall accuracy.
    """
    overall_acc = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    # FDR_c = FP_c / (FP_c + TP_c) = 1 - precision_c
    fdr = 1.0 - precision

    df = pd.DataFrame({
        "class": class_names,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "fdr": fdr,
        "support": support,
    })

    macro_row = {
        "class": "MACRO_AVG",
        "precision": precision.mean(),
        "recall": recall.mean(),
        "f1_score": f1.mean(),
        "fdr": fdr.mean(),
        "support": support.sum(),
    }
    df = pd.concat([df, pd.DataFrame([macro_row])], ignore_index=True)

    return {
        "overall_accuracy": overall_acc,
        "per_class_df": df,
        "confusion_matrix": cm,
        "sklearn_report": classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        ),
    }


def compare_in_dist_vs_external(in_dist_metrics, external_metrics):
    """
    Side-by-side comparison table for the in-distribution held-out test set
    vs. the SARTAJ external validation set (Sec 1.5 addition / supervisor
    guidance on generalisation).
    """
    comparison = pd.DataFrame({
        "metric": ["overall_accuracy"],
        "in_distribution": [in_dist_metrics["overall_accuracy"]],
        "external_validation": [external_metrics["overall_accuracy"]],
        "gap": [in_dist_metrics["overall_accuracy"] - external_metrics["overall_accuracy"]],
    })
    per_class_compare = in_dist_metrics["per_class_df"][["class", "f1_score"]].merge(
        external_metrics["per_class_df"][["class", "f1_score"]],
        on="class", suffixes=("_in_dist", "_external"),
    )
    per_class_compare["f1_gap"] = (
        per_class_compare["f1_score_in_dist"] - per_class_compare["f1_score_external"]
    )
    return comparison, per_class_compare


def evaluate_dp_accuracy_tradeoff(model_builder_fn, test_ds, epsilon_values, train_fn):
    """
    Sec 1.5 / NFR4: privacy-accuracy tradeoff. Trains (or loads) a model at
    each epsilon budget and reports test accuracy, for the tradeoff curve
    figure in Chapter 5.

    train_fn(epsilon) -> trained tf.keras.Model, must be supplied by the
    caller. Use dp_sgd.find_noise_multiplier_for_target_epsilon() to convert
    each target epsilon into the noise_multiplier DPSGDTrainer needs, then
    train_fn should run DPSGDTrainer.fit() with that noise_multiplier.
    """
    results = []
    for eps in epsilon_values:
        model = train_fn(eps)
        y_true, y_pred = [], []
        for imgs, labels in test_ds:
            preds = model.predict(imgs, verbose=0)
            y_pred.extend(np.argmax(preds, axis=1))
            y_true.extend(labels.numpy())
        acc = accuracy_score(y_true, y_pred)
        results.append({"epsilon": eps, "test_accuracy": acc})
        print(f"epsilon={eps}: test_accuracy={acc:.4f}")
    return pd.DataFrame(results)


if __name__ == "__main__":
    # Sanity check on synthetic predictions
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 4, size=200)
    y_pred = y_true.copy()
    flip_idx = rng.choice(200, size=30, replace=False)
    y_pred[flip_idx] = rng.randint(0, 4, size=30)

    metrics = compute_metrics(y_true, y_pred)
    print("Overall accuracy:", metrics["overall_accuracy"])
    print("\nPer-class metrics:\n", metrics["per_class_df"])
    print("\nConfusion matrix:\n", metrics["confusion_matrix"])
    print("\nsklearn classification_report:\n", metrics["sklearn_report"])

    # simulate an external-val comparison too
    y_true2 = rng.randint(0, 4, size=150)
    y_pred2 = y_true2.copy()
    flip_idx2 = rng.choice(150, size=45, replace=False)
    y_pred2[flip_idx2] = rng.randint(0, 4, size=45)
    metrics2 = compute_metrics(y_true2, y_pred2)

    comp, per_class_comp = compare_in_dist_vs_external(metrics, metrics2)
    print("\nIn-dist vs external comparison:\n", comp)
    print("\nPer-class F1 comparison:\n", per_class_comp)

    print("\nOK - evaluation harness runs end to end.")
