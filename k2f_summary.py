import json, numpy as np
from pathlib import Path
R = Path("results_centralized")
NAME = {"resnet50": "ResNet50", "resnet50_cbam": "ResNet50+CBAM", "hybridneuro": "HybridNeuro"}
for key in ("figshare_all", "figshare_not_flagged"):
    print(f"\n== Kaggle -> Figshare, {key}: mean +- sd over seeds (Keras input) ==")
    for m in NAME:
        ds = [json.load(open(f)) for f in sorted(R.glob(f"k2f_{m}_keras_s*.json"))]
        if not ds: continue
        def ms(k, sc=1.0):
            v = np.array([d[key][k] * sc for d in ds])
            return f"{v.mean():.2f} +- {v.std(ddof=1) if len(v) > 1 else 0:.2f}"
        print(f"{NAME[m]:15s} n={len(ds)} N_test={ds[0][key]['n']}  acc {ms('accuracy',100)}  "
              f"kappa {ms('kappa')}  macroF1(3cls) {ms('macro_f1_3class')}  pred-notumor {ms('n_pred_notumor')}")
