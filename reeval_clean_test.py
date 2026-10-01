"""Re-evaluate saved checkpoints on a leak-corrected test split, using NCC-confirmed
duplicates only (not the raw hash flag). No retraining -- loads saved weights."""
import csv, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from train_centralized import (BUILDERS, CLASS_NAMES, RESULTS, make_ds, compute_metrics)

def dhash(path):
    im = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def gray(path, size=128):
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)

def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float((a * b).sum() / denom) if denom > 0 else 0.0

def hamming(A, B): return 64 - (A @ B.T + (1 - A) @ (1 - B).T)

pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
pp = [r["path"] for r in pool]
ph = np.array([dhash(p) for p in pp], dtype=np.float32)
idx = {p: i for i, p in enumerate(pp)}

sp = json.load(open(RESULTS / "split_seed42.json"))
tr_paths, te_paths = sp["train"], sp["test"]
tr = [idx[p] for p in tr_paths]
te = [idx[p] for p in te_paths]

D = hamming(ph[te], ph[tr])
nn = D.argmin(axis=1)
m = D.min(axis=1)
close = np.where(m <= 4)[0]
scores = np.full(len(te), -1.0)
for i in close:
    scores[i] = ncc(gray(pp[te[i]]), gray(pp[tr[nn[i]]]))

leaked_97 = set(np.where(scores > 0.97)[0].tolist())
leaked_90 = set(np.where(scores > 0.90)[0].tolist())
print(f"test set: {len(te)} total")
print(f"  confirmed leaked (NCC>0.97): {len(leaked_97)}")
print(f"  leaked, wider cut (NCC>0.90): {len(leaked_90)}")

te_labels_all = np.array([CLASS_NAMES.index(label_of[p]) for p in te_paths])
te_paths_arr = np.array(te_paths)

variants = {
    "original_1441": np.arange(len(te)),
    "clean_97": np.array([i for i in range(len(te)) if i not in leaked_97]),
    "clean_90": np.array([i for i in range(len(te)) if i not in leaked_90]),
}
for name, sel in variants.items():
    counts = np.bincount(te_labels_all[sel], minlength=len(CLASS_NAMES))
    print(f"  {name}: n={len(sel)} class_counts={dict(zip(CLASS_NAMES, counts.tolist()))} "
          f"always-glioma-acc={counts[0]/len(sel)*100:.2f}%")

results = {}
for model_name in ("resnet50", "resnet50_cbam", "hybridneuro"):
    ckpt = RESULTS / f"{model_name}_keras.weights.h5"
    model = BUILDERS[model_name]()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
    model.load_weights(str(ckpt))
    probs_all = model.predict(make_ds(te_paths_arr, te_labels_all, 64, False, "keras", 0), verbose=0)
    yp_all = probs_all.argmax(axis=1)

    row = {}
    for name, sel in variants.items():
        met = compute_metrics(te_labels_all[sel], yp_all[sel])
        row[name] = {"n": met["n"], "accuracy": met["accuracy"], "macro_f1": met["macro_f1"]}
        # kappa needs sklearn directly since compute_metrics already includes it
        row[name]["kappa"] = met["kappa"]
    results[model_name] = row
    print(f"\n[{model_name}]")
    for name in variants:
        r = row[name]
        print(f"  {name:16s} n={r['n']:4d}  acc={r['accuracy']*100:.2f}%  "
              f"macroF1={r['macro_f1']:.3f}  kappa={r['kappa']:.3f}")

json.dump(results, open(RESULTS / "leak_reeval_seed42.json", "w"), indent=2)
print("\nsaved", RESULTS / "leak_reeval_seed42.json")
