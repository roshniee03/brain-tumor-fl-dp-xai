"""Centralized (non-FL, non-DP) training + evaluation for the paper revision.
Reads the deduplicated image lists (results_centralized/*_unique.csv).
Selection uses the validation split only; the external set is never used for selection."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, matthews_corrcoef, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from augmentation import AUTOTUNE, augment, load_and_preprocess
from model import CLASS_NAMES, build_hybridneuro
from model_baselines import build_resnet50_baseline, build_resnet50_cbam_baseline

NUM_CLASSES = len(CLASS_NAMES)
IM_MEAN = tf.constant([0.485, 0.456, 0.406])
IM_STD = tf.constant([0.229, 0.224, 0.225])
BGR_MEAN = tf.constant([103.939, 116.779, 123.68])
RESULTS = Path("results_centralized")
BUILDERS = {"hybridneuro": build_hybridneuro, "resnet50": build_resnet50_baseline,
            "resnet50_cbam": build_resnet50_cbam_baseline}


def load_unique(csv_path):
    paths, labels = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            paths.append(row["path"]); labels.append(CLASS_NAMES.index(row["label"]))
    return np.array(paths), np.array(labels, dtype=np.int32)


def split_pool(labels, seed, val_frac=0.15, test_frac=0.15):
    idx = np.arange(len(labels))
    trv, te = train_test_split(idx, test_size=test_frac, stratify=labels, random_state=seed)
    tr, va = train_test_split(trv, test_size=val_frac / (1 - test_frac),
                              stratify=labels[trv], random_state=seed)
    return tr, va, te


def to_model_space(x, mode):
    if mode == "keras":  # undo mean/std, then Keras ResNet50 (caffe) preprocessing
        x255 = (x * IM_STD + IM_MEAN) * 255.0
        return x255[..., ::-1] - BGR_MEAN
    return x


def make_ds(paths, labels, batch, training, mode, seed):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 2048), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch, drop_remainder=False)          # never drop images
    ds = ds.map(lambda x, y: (to_model_space(x, mode), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def compute_metrics(y_true, y_pred, probs=None):
    L = list(range(NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=L, zero_division=0)
    out = {
        "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=L)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "per_class": {CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                      "f1": float(f[i]), "fdr": float(1 - p[i]), "support": int(s[i])} for i in L},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=L).tolist(),
        "pred_distribution": {CLASS_NAMES[i]: int((y_pred == i).sum()) for i in L},
    }
    if probs is not None:
        out["mean_confidence"] = float(probs.max(axis=1).mean())
    return out


def evaluate(model, paths, labels, mode, batch, majority):
    probs = model.predict(make_ds(paths, labels, batch, False, mode, 0), verbose=0)
    y_pred = probs.argmax(axis=1)
    assert len(y_pred) == len(labels), "prediction count mismatch"
    return (compute_metrics(labels, y_pred, probs),
            compute_metrics(labels, np.full_like(labels, majority)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(BUILDERS))
    ap.add_argument("--preprocess", default="imagenet_std", choices=["imagenet_std", "keras"])
    ap.add_argument("--class_weights", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    run = (f"{a.model}_{a.preprocess}" + ("_cw" if a.class_weights else "")
           + (f"_s{a.seed}" if a.seed != 42 else ""))
    if a.smoke:
        run = "smoke_" + run
    RESULTS.mkdir(exist_ok=True)
    out_json = RESULTS / f"{run}.json"
    if out_json.exists() and not a.force:
        print(f"[skip] {out_json} exists (use --force)"); return

    tf.keras.utils.set_random_seed(a.seed)
    for g in tf.config.list_physical_devices("GPU"):
        try: tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError: pass

    paths, labels = load_unique(RESULTS / "pool_unique.csv")
    ext_paths, ext_labels = load_unique(RESULTS / "external_unique.csv")

    clustered_file = RESULTS / f"split_seed{a.seed}_clustered.json"
    if clustered_file.exists():
        print(f"[split] using leak-pruned split: {clustered_file}")
        sp = json.load(open(clustered_file))
        path_to_idx = {p: i for i, p in enumerate(paths)}
        tr = np.array([path_to_idx[p] for p in sp["train"]], dtype=int)
        va = np.array([path_to_idx[p] for p in sp["val"]], dtype=int)
        te = np.array([path_to_idx[p] for p in sp["test"]], dtype=int)
    else:
        tr, va, te = split_pool(labels, a.seed)
        split_file = RESULTS / f"split_seed{a.seed}.json"
        if not split_file.exists() and not a.smoke:
            json.dump({"train": paths[tr].tolist(), "val": paths[va].tolist(),
                       "test": paths[te].tolist(), "external": ext_paths.tolist()}, open(split_file, "w"))
    if a.smoke:
        rng = np.random.RandomState(0)
        tr, va, te = rng.permutation(tr)[:256], rng.permutation(va)[:64], rng.permutation(te)[:64]
        sel = rng.permutation(len(ext_paths))[:64]
        ext_paths, ext_labels = ext_paths[sel], ext_labels[sel]
        a.epochs = 1

    counts = np.bincount(labels[tr], minlength=NUM_CLASSES)
    majority = int(counts.argmax())
    print(f"pool={len(paths)} train={len(tr)} val={len(va)} test={len(te)} external={len(ext_paths)}")
    print("train class counts:", dict(zip(CLASS_NAMES, counts.tolist())))
    cw = ({c: float(len(tr) / (NUM_CLASSES * max(counts[c], 1))) for c in range(NUM_CLASSES)}
          if a.class_weights else None)
    print("class weights:", cw)

    model = BUILDERS[a.model]()
    model.compile(optimizer=tf.keras.optimizers.Adam(a.lr),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    n_tr_params = int(sum(np.prod(tuple(v.shape)) for v in model.trainable_variables))
    n_all_params = int(sum(np.prod(tuple(v.shape)) for v in model.variables))

    ckpt = RESULTS / f"{run}.weights.h5"
    cbs = [tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", mode="max",
                                              save_best_only=True, save_weights_only=True),
           tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                            patience=a.patience, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max",
                                                factor=0.5, patience=2)]
    t0 = time.time()
    hist = model.fit(make_ds(paths[tr], labels[tr], a.batch_size, True, a.preprocess, a.seed),
                     validation_data=make_ds(paths[va], labels[va], a.batch_size, False, a.preprocess, a.seed),
                     epochs=a.epochs, class_weight=cw, callbacks=cbs, verbose=2)
    secs = time.time() - t0
    model.load_weights(str(ckpt))                       # best-validation checkpoint

    test_m, base_test = evaluate(model, paths[te], labels[te], a.preprocess, 64, majority)
    ext_m, base_ext = evaluate(model, ext_paths, ext_labels, a.preprocess, 64, majority)

    cfg = dict(model=a.model, preprocess=a.preprocess, class_weights=a.class_weights,
               optimizer="Adam", learning_rate=a.lr,
               lr_schedule="ReduceLROnPlateau(monitor=val_accuracy, factor=0.5, patience=2)",
               batch_size=a.batch_size, max_epochs=a.epochs, early_stopping_patience=a.patience,
               epochs_run=len(hist.history["loss"]), seed=a.seed,
               split="stratified 70/15/15 image-level, content-deduplicated", n_train=int(len(tr)),
               n_val=int(len(va)), n_test=int(len(te)), n_external=int(len(ext_paths)),
               class_counts_train=dict(zip(CLASS_NAMES, counts.tolist())),
               trainable_params=n_tr_params, total_params=n_all_params,
               trainable_backbone="conv5_block1-3 (BatchNorm frozen)",
               best_val_accuracy=float(max(hist.history["val_accuracy"])),
               train_seconds=round(secs, 1), tensorflow=tf.__version__, smoke=a.smoke)
    json.dump({"config": cfg, "test": test_m, "external": ext_m,
               "baseline_test": base_test, "baseline_external": base_ext},
              open(out_json, "w"), indent=2)
    for name, m in (("TEST", test_m), ("EXTERNAL", ext_m)):
        print(f"[{name}] acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
              f"balAcc={m['balanced_accuracy']:.4f} kappa={m['kappa']:.4f} preds={m['pred_distribution']}")
    print("saved", out_json)


if __name__ == "__main__":
    main()
