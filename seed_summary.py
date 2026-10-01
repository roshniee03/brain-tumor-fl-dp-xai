import json, numpy as np
from pathlib import Path
R = Path("results_centralized")
NAME = {"resnet50": "ResNet50", "resnet50_cbam": "ResNet50+CBAM", "hybridneuro": "HybridNeuro"}
for split in ("test", "external"):
    print(f"\n== {split}: mean +- sd over seeds (Keras input, unweighted) ==")
    for m in NAME:
        files = [R / f"{m}_keras.json"] + sorted(R.glob(f"{m}_keras_s[0-9]*.json"))
        ds = [json.load(open(f)) for f in files if f.exists()]
        def ms(key, scale=1.0):
            v = np.array([d[split][key] * scale for d in ds])
            return f"{v.mean():.2f} +- {v.std(ddof=1) if len(v) > 1 else 0:.2f}"
        print(f"{NAME[m]:15s} n={len(ds)}  acc {ms('accuracy',100)}  macroF1 {ms('macro_f1')}  kappa {ms('kappa')}")
