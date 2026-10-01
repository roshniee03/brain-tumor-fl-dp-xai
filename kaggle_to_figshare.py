"""Train on Kaggle-sourced images only; test on Figshare-sourced images (3 tumor classes)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, load_unique, make_ds


def src(p):
    return p.split("data_raw/")[1].split("/")[0]


def metrics3(y, yp):
    L3, L4 = [0, 1, 2], [0, 1, 2, 3]
    p, r, f, s = precision_recall_fscore_support(y, yp, labels=L3, zero_division=0)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, yp)),
            "macro_f1_3class": float(f.mean()), "macro_recall_3class": float(r.mean()),
            "kappa": float(cohen_kappa_score(y, yp, labels=L4)),
            "n_pred_notumor": int((yp == 3).sum()),
            "per_class": {CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])} for i in L3},
            "confusion_matrix": confusion_matrix(y, yp, labels=L4).tolist()}


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(BUILDERS))
ap.add_argument("--preprocess", default="keras", choices=["imagenet_std", "keras"])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--patience", type=int, default=5)
a = ap.parse_args()

run = f"k2f_{a.model}_{a.preprocess}_s{a.seed}"
out_json = RESULTS / f"{run}.json"
if out_json.exists():
    print(f"[skip] {out_json}"); raise SystemExit

tf.keras.utils.set_random_seed(a.seed)
for g in tf.config.list_physical_devices("GPU"):
    try: tf.config.experimental.set_memory_growth(g, True)
    except RuntimeError: pass

paths, labels = load_unique(RESULTS / "pool_unique.csv")
is_fig = np.array([src(p) == "figshare" for p in paths])
kag, fig = np.where(~is_fig)[0], np.where(is_fig)[0]
tr, va = train_test_split(kag, test_size=0.15, stratify=labels[kag], random_state=a.seed)

flag_file = RESULTS / "figshare_neardup_flagged.txt"
flagged = set(flag_file.read_text().splitlines()) if flag_file.exists() else set()
clean = np.array([p not in flagged for p in paths[fig]])
print(f"train={len(tr)} val={len(va)} figshare_test={len(fig)} (not flagged: {int(clean.sum())})")

model = BUILDERS[a.model]()
model.compile(optimizer=tf.keras.optimizers.Adam(a.lr),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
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
                 epochs=a.epochs, callbacks=cbs, verbose=2)
model.load_weights(str(ckpt))

probs = model.predict(make_ds(paths[fig], labels[fig], 64, False, a.preprocess, 0), verbose=0)
yp = probs.argmax(axis=1)
assert len(yp) == len(fig)
res = {"config": dict(model=a.model, preprocess=a.preprocess, seed=a.seed, n_train=int(len(tr)),
                      n_val=int(len(va)), epochs_run=len(hist.history["loss"]),
                      best_val_accuracy=float(max(hist.history["val_accuracy"])),
                      train_seconds=round(time.time() - t0, 1)),
       "figshare_all": metrics3(labels[fig], yp),
       "figshare_not_flagged": metrics3(labels[fig][clean], yp[clean])}
json.dump(res, open(out_json, "w"), indent=2)
m = res["figshare_all"]
print(f"[FIGSHARE all] acc={m['accuracy']:.4f} kappa={m['kappa']:.4f} "
      f"macroF1(3cls)={m['macro_f1_3class']:.4f} predicted-notumor={m['n_pred_notumor']}")
print("saved", out_json)
