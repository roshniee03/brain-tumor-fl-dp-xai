import h5py
import numpy as np
from pathlib import Path
from PIL import Image

LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}

INPUT_FOLDERS = [
    "figshare_raw/1512427/brainTumorDataPublic_1-766",
    "figshare_raw/1512427/brainTumorDataPublic_767-1532",
    "figshare_raw/1512427/brainTumorDataPublic_1533-2298",
    "figshare_raw/1512427/brainTumorDataPublic_2299-3064",
]
OUTPUT_ROOT = Path("data_raw/figshare")

def convert_mat_to_jpg(mat_path: Path, output_root: Path):
    with h5py.File(mat_path, "r") as f:
        cjdata = f["cjdata"]
        label = int(cjdata["label"][0, 0])
        image = np.array(cjdata["image"]).astype(np.float64)

        im_min, im_max = image.min(), image.max()
        image = (255.0 / (im_max - im_min)) * (image - im_min)
        image = image.astype(np.uint8)

        class_name = LABEL_MAP.get(label)
        if class_name is None:
            print(f"[warn] unknown label {label} in {mat_path.name}, skipping")
            return

        out_dir = output_root / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{mat_path.stem}.jpg"
        Image.fromarray(image).save(out_path)

def main():
    total = 0
    for folder in INPUT_FOLDERS:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"[warn] missing folder: {folder_path}")
            continue
        mat_files = list(folder_path.glob("*.mat"))
        print(f"{folder_path}: {len(mat_files)} .mat files")
        for mat_path in mat_files:
            convert_mat_to_jpg(mat_path, OUTPUT_ROOT)
            total += 1
    print(f"\nDone. Converted {total} images.")
    for cls in ["meningioma", "glioma", "pituitary"]:
        cls_dir = OUTPUT_ROOT / cls
        count = len(list(cls_dir.glob("*.jpg"))) if cls_dir.exists() else 0
        print(f"  {cls}: {count} images")

if __name__ == "__main__":
    main()
