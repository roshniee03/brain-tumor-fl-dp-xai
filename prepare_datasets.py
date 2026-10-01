"""
prepare_datasets.py

Updates the dataset pipeline described in Chapter 3 of the thesis:

  1. Figshare (Cheng, 3,064 imgs) + Kaggle (Nickparvar, 7,023 imgs) are
     combined, then DEDUPED using perceptual hashing (not filename matching,
     since Kaggle already contains most of Figshare's images under different
     filenames). This produces the actual "combined pool" used for FL training.

  2. SARTAJ original (Bhuvaji, ~3,264 imgs) is prepared as an EXTERNAL
     VALIDATION set. Any image that hash-matches something already in the
     combined training pool is dropped, so the external val set is
     genuinely unseen.

  3. The deduped combined pool is stratified-split into K=5 FL client
     subsets (simulated hospital sites), matching FR5 / Section 3.2.2.

Directory layout expected:

    data_raw/
      figshare/<class>/*.jpg
      kaggle/<class>/*.jpg          # Nickparvar, classes: glioma, meningioma,
                                     # pituitary, notumor
      sartaj/<class>/*.jpg          # Bhuvaji original, same 4 class folders

Install once:
    pip install imagehash pillow scikit-learn --break-system-packages
"""

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image
from sklearn.model_selection import StratifiedKFold

CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]
HASH_SIZE = 8          # phash bit size; 8 -> 64-bit hash, good default
HAMMING_THRESHOLD = 5  # <=5 bit difference treated as "same image"
K_CLIENTS = 5
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# 1. Perceptual hashing utilities
# ---------------------------------------------------------------------------

def compute_phash(image_path: Path) -> imagehash.ImageHash:
    """Perceptual hash robust to resave/resize/minor recompression,
    which filename or byte-level hashing would miss."""
    with Image.open(image_path) as img:
        img = img.convert("L")  # grayscale, matches MRI content anyway
        return imagehash.phash(img, hash_size=HASH_SIZE)


def build_hash_index(root_dir: Path) -> dict:
    """Returns {class_name: [(path, phash), ...]}"""
    index = defaultdict(list)
    for cls in CLASSES:
        cls_dir = root_dir / cls
        if not cls_dir.exists():
            print(f"[warn] missing class folder: {cls_dir}")
            continue
        for img_path in cls_dir.glob("*"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                h = compute_phash(img_path)
                index[cls].append((img_path, h))
            except Exception as e:
                print(f"[skip] unreadable image {img_path}: {e}")
    return index


def is_duplicate(h, existing_hashes, threshold=HAMMING_THRESHOLD) -> bool:
    return any((h - eh) <= threshold for eh in existing_hashes)


# ---------------------------------------------------------------------------
# 2. Dedup Figshare against Kaggle -> combined training pool
# ---------------------------------------------------------------------------

def dedupe_figshare_into_kaggle(figshare_dir: Path, kaggle_dir: Path) -> dict:
    """
    Kaggle (Nickparvar) already contains most of Figshare's images.
    Strategy: keep ALL Kaggle images as-is (already curated, includes
    the corrected glioma labels). Only ADD a Figshare image if its
    phash doesn't match anything already in Kaggle for that class.

    Returns combined pool: {class_name: [Path, ...]}
    """
    print("Hashing Kaggle (base pool)...")
    kaggle_index = build_hash_index(kaggle_dir)

    print("Hashing Figshare (checking against Kaggle)...")
    figshare_index = build_hash_index(figshare_dir)

    combined = defaultdict(list)
    dup_count, added_count = 0, 0

    for cls in CLASSES:
        kaggle_paths = [p for p, _ in kaggle_index.get(cls, [])]
        kaggle_hashes = [h for _, h in kaggle_index.get(cls, [])]
        combined[cls].extend(kaggle_paths)

        for fig_path, fig_hash in figshare_index.get(cls, []):
            if is_duplicate(fig_hash, kaggle_hashes):
                dup_count += 1
                continue
            combined[cls].append(fig_path)
            kaggle_hashes.append(fig_hash)  # avoid re-adding dupes within Figshare itself
            added_count += 1

    print(f"Dedup done. {dup_count} Figshare images were duplicates of Kaggle "
          f"(dropped). {added_count} unique Figshare images added.")
    for cls in CLASSES:
        print(f"  {cls}: {len(combined[cls])} images in combined pool")

    return combined


# ---------------------------------------------------------------------------
# 3. External validation prep: dedup SARTAJ against the combined training pool
# ---------------------------------------------------------------------------

def prepare_external_validation(sartaj_dir: Path, combined_pool: dict) -> dict:
    """
    Returns {class_name: [Path, ...]} containing only SARTAJ images that
    do NOT hash-match anything in the combined training pool.
    This is the genuinely-unseen external validation set.
    """
    print("Hashing combined training pool for overlap check...")
    pool_hashes_by_class = {}
    for cls in CLASSES:
        pool_hashes_by_class[cls] = [compute_phash(p) for p in combined_pool.get(cls, [])]

    print("Hashing SARTAJ and filtering against training pool...")
    sartaj_index = build_hash_index(sartaj_dir)

    ext_val = defaultdict(list)
    dropped = 0
    for cls in CLASSES:
        for path, h in sartaj_index.get(cls, []):
            if is_duplicate(h, pool_hashes_by_class.get(cls, [])):
                dropped += 1
                continue
            ext_val[cls].append(path)

    print(f"External validation (SARTAJ) prepared. {dropped} overlapping images "
          f"dropped as already seen in training.")
    for cls in CLASSES:
        print(f"  {cls}: {len(ext_val[cls])} unseen external-val images")

    # NOTE: SARTAJ glioma folder is the one Nickparvar deliberately replaced
    # due to known mislabeling. Expect lower accuracy here specifically —
    # report it as evidence supporting the labeling issue, not a model flaw.
    return ext_val


# ---------------------------------------------------------------------------
# 4. Stratified FL client partitioning (K=5, matches FR5 / Sec 3.2.2)
# ---------------------------------------------------------------------------

def partition_fl_clients(combined_pool: dict, k: int = K_CLIENTS) -> dict:
    """
    Returns {client_id: {class_name: [Path, ...]}} with each client holding
    a stratified, roughly-equal share of every class (simulated hospital
    sites with representative, not skewed, local distributions).
    """
    clients = {i: defaultdict(list) for i in range(k)}

    for cls in CLASSES:
        paths = combined_pool.get(cls, [])
        if len(paths) < k:
            print(f"[warn] class {cls} has fewer than {k} images, skipping stratified split")
            continue
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_SEED)
        dummy_labels = [0] * len(paths)  # single-class split per call, so labels are uniform
        for client_id, (_, fold_idx) in enumerate(skf.split(paths, dummy_labels)):
            for idx in fold_idx:
                clients[client_id][cls].append(paths[idx])

    for cid, cls_dict in clients.items():
        total = sum(len(v) for v in cls_dict.values())
        print(f"Client {cid}: {total} images "
              f"({', '.join(f'{c}={len(cls_dict[c])}' for c in CLASSES)})")

    return clients


# ---------------------------------------------------------------------------
# 5. Materialize splits to disk (symlinks, so no duplicate storage)
# ---------------------------------------------------------------------------

def write_split_to_disk(split_dict, out_root: Path, split_name: str):
    for cls, paths in split_dict.items():
        out_dir = out_root / split_name / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in paths:
            dest = out_dir / p.name
            if not dest.exists():
                try:
                    dest.symlink_to(p.resolve())
                except OSError:
                    shutil.copy2(p, dest)  # fallback on filesystems without symlink support


def write_fl_clients_to_disk(clients: dict, out_root: Path):
    for cid, cls_dict in clients.items():
        write_split_to_disk(cls_dict, out_root, f"fl_client_{cid}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data_root = Path("data_raw")
    out_root = Path("data_prepared")

    combined_pool = dedupe_figshare_into_kaggle(
        figshare_dir=data_root / "figshare",
        kaggle_dir=data_root / "kaggle",
    )

    ext_val = prepare_external_validation(
        sartaj_dir=data_root / "sartaj",
        combined_pool=combined_pool,
    )

    fl_clients = partition_fl_clients(combined_pool, k=K_CLIENTS)

    write_fl_clients_to_disk(fl_clients, out_root)
    write_split_to_disk(ext_val, out_root, "external_validation")

    # Save a manifest for reproducibility / Chapter 5 reporting
    manifest = {
        "combined_pool_counts": {c: len(v) for c, v in combined_pool.items()},
        "external_validation_counts": {c: len(v) for c, v in ext_val.items()},
        "fl_client_counts": {
            cid: {c: len(v) for c, v in cls_dict.items()}
            for cid, cls_dict in fl_clients.items()
        },
        "hash_size": HASH_SIZE,
        "hamming_threshold": HAMMING_THRESHOLD,
        "random_seed": RANDOM_SEED,
    }
    with open(out_root / "dataset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone. Manifest written to {out_root / 'dataset_manifest.json'}")
    print("Use this manifest's numbers directly in your Chapter 5 dataset table.")


if __name__ == "__main__":
    main()
