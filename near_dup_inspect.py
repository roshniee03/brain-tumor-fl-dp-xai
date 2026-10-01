import csv, json, collections
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

R = Path("results_centralized")

def dhash(path):
    im = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def src(p): return p.split("data_raw/")[1].split("/")[0]
def hamming(A, B): return 64 - (A @ B.T + (1 - A) @ (1 - B).T)

pool = list(csv.DictReader(open(R / "pool_unique.csv")))
ext = list(csv.DictReader(open(R / "external_unique.csv")))
pp = [r["path"] for r in pool]; pl = [r["label"] for r in pool]
ep = [r["path"] for r in ext];  el = [r["label"] for r in ext]
ph = np.array([dhash(p) for p in pp], dtype=np.float32)
eh = np.array([dhash(p) for p in ep], dtype=np.float32)

# 1) external vs pool
D = hamming(eh, ph); nn = D.argmin(axis=1); m = D.min(axis=1)
close = np.where(m <= 4)[0]
print("external images with match <=4:", len(close), "of", len(m))
print("  by external class:", dict(collections.Counter(el[i] for i in close)),
      "of", dict(collections.Counter(el)))
print("  by source of nearest pool image:", dict(collections.Counter(src(pp[nn[i]]) for i in close)))
print("  nearest pool image has same class label:",
      f"{np.mean([el[i] == pl[nn[i]] for i in close]):.3f}")

# montage: closest pairs (left = external, right = nearest pool image)
order = np.argsort(m)
pick = [i for i in order if m[i] == 0][:6] + [i for i in order if m[i] in (3, 4)][:4]
S = 170
canvas = Image.new("RGB", (2 * S, len(pick) * S), "white")
d = ImageDraw.Draw(canvas)
for r, i in enumerate(pick):
    a = Image.open(ep[i]).convert("RGB").resize((S, S))
    b = Image.open(pp[nn[i]]).convert("RGB").resize((S, S))
    canvas.paste(a, (0, r * S)); canvas.paste(b, (S, r * S))
    d.text((4, r * S + 4), f"EXT {el[i]} dist={int(m[i])}", fill=(255, 255, 0))
    d.text((S + 4, r * S + 4), f"POOL {pl[nn[i]]} {src(pp[nn[i]])}", fill=(255, 255, 0))
canvas.save(R / "neardup_pairs.png")
print("saved", R / "neardup_pairs.png")

# 2) inside the pool: seed-42 test images vs train images
sp = json.load(open(R / "split_seed42.json"))
idx = {p: i for i, p in enumerate(pp)}
tr = [idx[p] for p in sp["train"]]; te = [idx[p] for p in sp["test"]]
mt = hamming(ph[te], ph[tr]).min(axis=1)
print("\nseed-42 test images with a TRAIN match at distance <=0/2/4:",
      [int((mt <= t).sum()) for t in (0, 2, 4)], "of", len(te))
