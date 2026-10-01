import argparse, json
from pathlib import Path
RES = Path("results_centralized")
NAME = {"hybridneuro": "HybridNeuro", "resnet50": "ResNet50", "resnet50_cbam": "ResNet50+CBAM"}
PRE = {"imagenet_std": "mean/std input", "keras": "Keras input"}
ORDER = ["resnet50", "resnet50_cbam", "hybridneuro"]
CLS = ["Glioma", "Meningioma", "Pituitary", "No tumor"]
KEYS = ["glioma", "meningioma", "pituitary", "notumor"]

def load():
    runs = {}
    for p in sorted(RES.glob("*.json")):
        d = json.load(open(p))
        if "config" in d and not d["config"].get("smoke"):
            runs[p.stem] = d
    return runs

def label(c):
    return f"{NAME[c['model']]} ({PRE[c['preprocess']]}" + (", class-weighted)" if c["class_weights"] else ")")

def row(n, m):
    return f"{n} & {m['accuracy']*100:.2f} & {m['macro_f1']:.3f} & {m['balanced_accuracy']*100:.2f} & {m['kappa']:.3f} \\\\"

ap = argparse.ArgumentParser()
ap.add_argument("--detail"); ap.add_argument("--config")
a = ap.parse_args()
runs = load()
items = sorted(runs.items(), key=lambda kv: (kv[1]["config"]["preprocess"] != "imagenet_std",
               kv[1]["config"]["class_weights"], ORDER.index(kv[1]["config"]["model"])))
if a.config:
    print(json.dumps(runs[a.config]["config"], indent=2))
elif a.detail:
    d = runs[a.detail]
    for split in ("external", "test"):
        m = d[split]; print(f"\n%% per-class, {split}, {a.detail}")
        for k, c in zip(KEYS, CLS):
            q = m["per_class"][k]
            print(f"{c} & {q['precision']:.3f} & {q['recall']:.3f} & {q['f1']:.3f} & {q['fdr']:.3f} & {q['support']} \\\\")
        print(f"Macro avg. & {m['macro_precision']:.3f} & {m['macro_recall']:.3f} & {m['macro_f1']:.3f} & {1-m['macro_precision']:.3f} & {m['n']} \\\\")
        print(f"%% confusion matrix, {split}  (mean confidence {m.get('mean_confidence', float('nan')):.3f})")
        for c, r in zip(CLS, m["confusion_matrix"]):
            print(f"{c} & " + " & ".join(str(v) for v in r) + " \\\\")
else:
    for split in ("external", "test"):
        print(f"\n%% ---- {split} (Method & Acc(%) & Macro-F1 & BalAcc(%) & Kappa) ----")
        if items:
            print(row("Always-glioma (constant)", items[0][1]["baseline_" + split]))
        for stem, d in items:
            print(row(label(d["config"]), d[split]) + f"   % {stem}")
