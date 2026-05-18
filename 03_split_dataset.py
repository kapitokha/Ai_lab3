"""Split YOLO images and labels into train/val/test folders.

Use this AFTER Label Studio export.
Expected input:
- label_studio_export/images/*.jpg
- label_studio_export/labels/*.txt

If your Label Studio export has a different layout, copy the image files into
label_studio_export/images and label files into label_studio_export/labels first.

Example:
python scripts/03_split_dataset.py --images label_studio_export/images --labels label_studio_export/labels --output dataset
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def copy_pair(image_path: Path, label_path: Path, out_root: Path, split: str) -> None:
    image_out = out_root / split / "images" / image_path.name
    label_out = out_root / split / "labels" / f"{image_path.stem}.txt"
    image_out.parent.mkdir(parents=True, exist_ok=True)
    label_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, image_out)
    shutil.copy2(label_path, label_out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="label_studio_export/images")
    parser.add_argument("--labels", default="label_studio_export/labels")
    parser.add_argument("--output", default="dataset")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    out_root = Path(args.output)

    images = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    pairs: list[tuple[Path, Path]] = []
    missing_labels = []

    for img in images:
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            missing_labels.append(img.name)

    if not pairs:
        raise SystemExit("No image/label pairs found. Check your export folders.")

    random.seed(args.seed)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * args.train)
    n_val = int(n * args.val)

    split_map = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            folder = out_root / split / sub
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("*"):
                old.unlink()

    for split, split_pairs in split_map.items():
        for img, lbl in split_pairs:
            copy_pair(img, lbl, out_root, split)

    print("Dataset split complete:")
    for split, split_pairs in split_map.items():
        print(f"  {split}: {len(split_pairs)} images")
    if missing_labels:
        print(f"Warning: {len(missing_labels)} images had no matching label file.")


if __name__ == "__main__":
    main()
