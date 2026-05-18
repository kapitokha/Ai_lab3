from pathlib import Path
import argparse
import random
import cv2
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=20)
parser.add_argument("--data", type=str, default="data.yaml")
args = parser.parse_args()

with open(args.data, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names_raw = data["names"]

if isinstance(names_raw, dict):
    names = {int(k): v for k, v in names_raw.items()}
else:
    names = {i: name for i, name in enumerate(names_raw)}

dataset_dir = Path(data.get("path", "dataset"))
out_dir = Path("docs/annotation_check")
out_dir.mkdir(parents=True, exist_ok=True)

pairs = []

for split in ["train", "val", "test"]:
    img_dir = dataset_dir / split / "images"
    lbl_dir = dataset_dir / split / "labels"

    if not img_dir.exists():
        continue

    for img_path in img_dir.glob("*"):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label_path = lbl_dir / f"{img_path.stem}.txt"

        if label_path.exists() and label_path.stat().st_size > 0:
            pairs.append((img_path, label_path, split))

random.seed(42)
random.shuffle(pairs)

for index, (img_path, label_path, split) in enumerate(pairs[:args.limit]):
    image = cv2.imread(str(img_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) < 5:
            continue

        cls_id = int(float(parts[0]))
        x_center, y_center, bw, bh = map(float, parts[1:5])

        x1 = int((x_center - bw / 2) * w)
        y1 = int((y_center - bh / 2) * h)
        x2 = int((x_center + bw / 2) * w)
        y2 = int((y_center + bh / 2) * h)

        label = names.get(cls_id, f"unknown_{cls_id}")

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"{label} ID:{cls_id}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    out_path = out_dir / f"{index:03d}_{split}_{img_path.name}"
    cv2.imwrite(str(out_path), image)

print(f"Saved {min(args.limit, len(pairs))} checked images to {out_dir}")
print("Names used from data.yaml:")
for k, v in names.items():
    print(f"{k}: {v}")
