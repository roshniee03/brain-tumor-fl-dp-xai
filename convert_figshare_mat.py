"""
convert_figshare_mat.py
Converts the Cheng et al. Figshare brain tumor dataset (.mat files) into
JPG images sorted into class folders, ready for prepare_datasets.py.
"""
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image

LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}

def convert_one(mat_path: Path, out_root: Path):
    try:
        with h5py.File(mat_path, "r") as f:
            cjdata = f["cjdata"]
            label = int(np.array(cjdata["label"]).flatten()[0])
            image = np.array(cjdata["image"])
    except Exception as e:
        print(f"[skip] {mat_path.name}: could not read ({e})")
        return None

    class_name = LABEL_MAP.get(label)
    if class_name is None:
        print(f"[skip] {mat_path.name}: unknown label {label}")
        return None

    image = image.astype(np.float32)
    img_min, img_max = image.min(), image.max()
    if img_max - img_min > 1e-8:
        image = (image - img_min) / (img_max - img_min) * 255.0
    else:
        image = np.zeros_like(image)
    image = image.astype(np.uint8)

    out_dir = out_root / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{mat_path.stem}.jpg"
    Image.fromarray(image).convert("L").save(out_path, quality=95)
    return class_name

def main():
    if len(sys.argv) != 3:
        print("Usage: python convert_figshare_mat.py <input_mat_dir> <output_dir>")
        sys.exit(1)

    mat_dir = Path(sys.argv[1]).expanduser()
    out_root = Path(sys.argv[2]).expanduser()
    mat_files = sorted(mat_dir.glob("*.mat"))
    print(f"Found {len(mat_files)} .mat files in {mat_dir}")

    counts = {"meningioma": 0, "glioma": 0, "pituitary": 0}
    skipped = 0
    for i, mat_path in enumerate(mat_files, 1):
        cls = convert_one(mat_path, out_root)
        if cls:
            counts[cls] += 1
        else:
            skipped += 1
        if i % 500 == 0:
            print(f"  ...{i}/{len(mat_files)} processed")

    print("\nDone.")
    print(f"Converted: {sum(counts.values())}  Skipped: {skipped}")
    for cls, n in counts.items():
        print(f"  {cls}: {n}")

if __name__ == "__main__":
    main()
