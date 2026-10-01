import csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

R = Path("results_centralized")
THRESH = 4
SEED = 42

def dhash(path):
    im = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

pool = list(csv.DictReader(open(R / "pool_unique.csv")))
paths = np.array([r["path"] for r in pool])
labels = np.array([r["label"] for r in pool])
n = len(paths)

# Step 1: ordinary stratified 70/15/15 split by image (NOT by transitive cluster)
idx = np.arange(n)
trv, te = train_test_split(idx, test_size=0.15, stratify=labels, random_state=SEED)
tr, va = train_test_split(trv, test_size=0.15 / 0.85, stratify=labels[trv], random_state=SEED)

# Step 2: compute hashes once
H = np.array([dhash(p) for p in paths], dtype=np.float32)

def hamming(A, B):
    return 64 - (A @ B.T + (1 - A) @ (1 - B).T)

# Step 3: drop any VAL or TEST image that has a near-duplicate in TRAIN
# (train stays intact; we only prune val/test, so class balance in train is untouched)
Htr = H[tr]

def prune_against_train(split_idx):
    Hs = H[split_idx]
    keep = []
    block = 512
    for i0 in range(0, len(split_idx), block):
        i1 = min(i0 + block, len(split_idx))
        D = hamming(Hs[i0:i1], Htr)
        m = D.min(axis=1)
        for j, d in zip(range(i0, i1), m):
            if d > THRESH:
                keep.append(split_idx[j])
    return np.array(keep, dtype=int)

va_clean = prune_against_train(va)
te_clean = prune_against_train(te)

print(f"train (unchanged): {len(tr)}")
print(f"val:   {len(va)} -> {len(va_clean)} kept ({len(va) - len(va_clean)} dropped as train-duplicates)")
print(f"test:  {len(te)} -> {len(te_clean)} kept ({len(te) - len(te_clean)} dropped as train-duplicates)")

split = {"train": paths[tr].tolist(), "val": paths[va_clean].tolist(), "test": paths[te_clean].tolist()}
for k, v in split.items():
    print(k, len(v))
json.dump(split, open(R / "split_seed42_clustered.json", "w"))
print("saved", R / "split_seed42_clustered.json")
