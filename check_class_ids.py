from pathlib import Path
import random
import cv2

DATASET_DIR = Path("dataset")
OUT_DIR = Path("docs/class_id_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

image_dirs = [
    DATASET_DIR / "train" / "images",
    DATASET_DIR / "val" / "images",
    DATASET_DIR / "test" / "images",
]

label_dirs = [
    DATASET_DIR / "train" / "labels",
    DATASET_DIR / "val" / "labels",
    DATASET_DIR / "test" / "labels",
]

pairs = []

for img_dir, lbl_dir in zip(image_dirs, label_dirs):
    if not img_dir.exists():
        continue

    for img_path in img_dir.glob("*"):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label_path = lbl_dir / f"{img_path.stem}.txt"

        if label_path.exists() and label_path.stat().st_size > 0:
            pairs.append((img_path, label_path))

random.seed(42)
random.shuffle(pairs)

for index, (img_path, label_path) in enumerate(pairs[:30]):
    img = cv2.imread(str(img_path))

    if img is None:
        continue

    h, w = img.shape[:2]

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        cls_id = int(float(parts[0]))
        x_center, y_center, bw, bh = map(float, parts[1:])

        x1 = int((x_center - bw / 2) * w)
        y1 = int((y_center - bh / 2) * h)
        x2 = int((x_center + bw / 2) * w)
        y2 = int((y_center + bh / 2) * h)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"ID {cls_id}",
            (x1, max(y1 - 5, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    out_path = OUT_DIR / f"check_{index:03d}_{img_path.name}"
    cv2.imwrite(str(out_path), img)

print(f"Saved {min(30, len(pairs))} checked images to {OUT_DIR}")
