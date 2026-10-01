import csv
import numpy as np
from pathlib import Path
from PIL import Image

R = Path("results_centralized")

def dhash(path):
    im = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def src(p):
    return p.split("data_raw/")[1].split("/")[0]

def hamming(A, B):
    return 64 - (A @ B.T + (1 - A) @ (1 - B).T)

pool = list(csv.DictReader(open(R / "pool_unique.csv")))
ext = list(csv.DictReader(open(R / "external_unique.csv")))
pp = [r["path"] for r in pool]
ep = [r["path"] for r in ext]
ph = np.array([dhash(p) for p in pp], dtype=np.float32)
eh = np.array([dhash(p) for p in ep], dtype=np.float32)
srcs = np.array([src(p) for p in pp])
fig_idx = np.where(srcs == "figshare")[0]
kag_idx = np.where(srcs == "kaggle")[0]

def report(name, D, ids, out_file=None, t_flag=4):
    m = D.min(axis=1)
    pct = np.percentile(m, [5, 25, 50, 75])
    print(f"\n[{name}] images={len(m)}  min-distance percentiles (5/25/50/75): {pct.tolist()}")
    for t in (0, 2, 4, 8):
        print(f"   with a match at distance <= {t}: {int((m <= t).sum())}")
    if out_file:
        flagged = [ids[i] for i in np.where(m <= t_flag)[0]]
        Path(out_file).write_text("\n".join(flagged))
        print(f"   flagged (<= {t_flag}) written to {out_file}: {len(flagged)}")

Dfk = hamming(ph[fig_idx], ph[kag_idx])
report("figshare vs kaggle (pool)", Dfk, [pp[i] for i in fig_idx],
       R / "figshare_neardup_flagged.txt")
report("external vs whole pool", hamming(eh, ph), ep, R / "external_neardup_flagged.txt")
