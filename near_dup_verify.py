import csv, json, collections
import numpy as np
from pathlib import Path
from PIL import Image

R = Path("results_centralized")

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

def src(p): return p.split("data_raw/")[1].split("/")[0]
def hamming(A, B): return 64 - (A @ B.T + (1 - A) @ (1 - B).T)

pool = list(csv.DictReader(open(R / "pool_unique.csv")))
ext = list(csv.DictReader(open(R / "external_unique.csv")))
pp = [r["path"] for r in pool]; pl = [r["label"] for r in pool]
ep = [r["path"] for r in ext];  el = [r["label"] for r in ext]
ph = np.array([dhash(p) for p in pp], dtype=np.float32)
eh = np.array([dhash(p) for p in ep], dtype=np.float32)
D = hamming(eh, ph); nn = D.argmin(axis=1); m = D.min(axis=1)

order = np.argsort(m)
print("Full-resolution correlation (NCC) for the 15 closest external<->pool pairs:")
print("(NCC > 0.97 with matching label = almost certainly the same scan)")
print(f"{'ext_class':<12}{'pool_class':<12}{'pool_src':<10}{'hash_dist':<10}{'NCC':<8}")
for i in order[:15]:
    a = gray(ep[i]); b = gray(pp[nn[i]])
    score = ncc(a, b)
    print(f"{el[i]:<12}{pl[nn[i]]:<12}{src(pp[nn[i]]):<10}{int(m[i]):<10}{score:<8.3f}")

# same check but restricted to the 248 flagged as close (<=4)
close = np.where(m <= 4)[0]
scores = np.array([ncc(gray(ep[i]), gray(pp[nn[i]])) for i in close])
print(f"\nAmong all {len(close)} flagged (<=4) pairs:")
print(f"  NCC > 0.97 (near-certain duplicate): {(scores > 0.97).sum()}")
print(f"  NCC 0.90-0.97 (likely same scan):     {((scores > 0.90) & (scores <= 0.97)).sum()}")
print(f"  NCC < 0.90 (probably different scan): {(scores <= 0.90).sum()}")
print(f"  NCC percentiles (5/25/50/75/95): {np.percentile(scores, [5,25,50,75,95]).tolist()}")
