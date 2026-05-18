"""Count object instances in YOLO label files.

Example:
python scripts/count_labels.py --labels dataset/train/labels dataset/val/labels dataset/test/labels
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

CLASS_NAMES = ["bottle", "can", "box", "jar"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", nargs="+", default=["dataset/train/labels", "dataset/val/labels", "dataset/test/labels"])
    args = parser.parse_args()

    counts: Counter[int] = Counter()
    total_files = 0

    for label_folder in args.labels:
        for txt in Path(label_folder).glob("*.txt"):
            total_files += 1
            for line in txt.read_text().splitlines():
                if not line.strip():
                    continue
                class_id = int(line.split()[0])
                counts[class_id] += 1

    print(f"Label files checked: {total_files}")
    print("Object instances:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i} {name}: {counts[i]}")


if __name__ == "__main__":
    main()
