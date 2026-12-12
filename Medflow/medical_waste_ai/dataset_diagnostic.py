"""
dataset_diagnostic.py
======================
Standalone dataset inspection and quality check tool.
Run BEFORE training to verify the dataset is ready.

Usage:
    python dataset_diagnostic.py

This will inspect:
C:\\Users\\Abhiram\\Downloads\\Dataset
"""

import pathlib
import sys
from PIL import Image

DATASET_DIR = r"C:\Users\Abhiram\Downloads\Dataset"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}
MIN_IMAGES_WARNING = 50


def main():
    root = pathlib.Path(DATASET_DIR)
    if not root.exists():
        print(f"[ERROR] Dataset not found: {DATASET_DIR}")
        sys.exit(1)

    # Detect Raw subfolder
    subdirs = [d for d in root.iterdir() if d.is_dir()]
    if any(d.name.lower() == "raw" for d in subdirs):
        target_dir = root / "Raw"
        print(f"[INFO] Detected 'Raw' subfolder -> Using: {target_dir}")
    else:
        target_dir = root

    class_dirs = sorted([d for d in target_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        print(f"[ERROR] No class subdirectories found in: {target_dir}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("  DATASET DIAGNOSTIC REPORT")
    print(f"  Source: {target_dir}")
    print("=" * 70)

    all_counts = {}
    empty_classes = []
    classes_few = []
    total_corrupted = 0
    total_images = 0

    for cdir in class_dirs:
        cname = cdir.name
        all_files = list(cdir.iterdir())
        img_files = [f for f in all_files if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
        non_img = [f for f in all_files if f.is_file() and f.suffix.lower() not in VALID_EXTENSIONS]

        if len(img_files) == 0:
            empty_classes.append(cname)
            all_counts[cname] = 0
            print(f"  [EMPTY  ] {cname:<42}: {0:>5} images")
            continue

        # Corruption check (sample up to 10 images)
        corrupted = 0
        sample_count = min(10, len(img_files))
        for p in img_files[:sample_count]:
            try:
                img = Image.open(p)
                img.verify()
            except Exception:
                corrupted += 1
        total_corrupted += corrupted

        status_tag = ""
        if len(img_files) < MIN_IMAGES_WARNING:
            status_tag = "  [FEW IMAGES]"
            classes_few.append(cname)

        all_counts[cname] = len(img_files)
        total_images += len(img_files)
        non_img_note = f" (+{len(non_img)} non-img)" if non_img else ""
        print(f"  {cname:<42}: {len(img_files):>5} images{non_img_note}{status_tag}")

    print("-" * 70)
    print(f"  Total Classes           : {len(class_dirs)}")
    print(f"  Classes with images     : {len(all_counts) - len(empty_classes)}")
    print(f"  Total Images            : {total_images}")
    if all_counts:
        min_cls = min(all_counts, key=all_counts.get)
        max_cls = max(all_counts, key=all_counts.get)
        print(f"  Min images per class    : {all_counts[min_cls]:>5}  ({min_cls})")
        print(f"  Max images per class    : {all_counts[max_cls]:>5}  ({max_cls})")
    print(f"  Corrupted (sampled)     : {total_corrupted}")

    print()
    print("  Status:")
    if empty_classes:
        print(f"  [WARNING] Empty classes ({len(empty_classes)}): {empty_classes}")
    else:
        print("  [OK] No empty classes.")

    if classes_few:
        print(f"  [WARNING] Classes with < {MIN_IMAGES_WARNING} images: {classes_few}")
    else:
        print(f"  [OK] All classes have >= {MIN_IMAGES_WARNING} images.")

    if total_corrupted > 0:
        print(f"  [WARNING] {total_corrupted} corrupted images found (sampled). Consider removing them.")
    else:
        print("  [OK] No corrupted images found in sample.")

    print()
    print("  Class Mapping (as used in training — sorted alphabetically):")
    print()
    valid_classes = sorted([c for c in all_counts.keys() if all_counts[c] > 0])
    for i, cname in enumerate(valid_classes):
        print(f"    {i:>2} -> {cname}")

    print()
    print("  Dataset is READY for training." if not empty_classes else
          "  Dataset has issues. Check empty/corrupt classes before training.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
