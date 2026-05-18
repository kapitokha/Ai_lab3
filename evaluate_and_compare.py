"""Evaluate trained YOLO models and create a comparison table.

Example:
python scripts/evaluate_and_compare.py --data data.yaml --device 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

MODEL_PATHS = {
    "YOLOv8n_auto": "runs/detect/y8n_auto/weights/best.pt",
    "YOLOv8n_AdamW": "runs/detect/y8n_adamw/weights/best.pt",
    "YOLOv8n_SGD": "runs/detect/y8n_sgd/weights/best.pt",
    "YOLOv8s_best": "runs/detect/y8s_best_adamw/weights/best.pt",
}

OPTIMIZERS = {
    "YOLOv8n_auto": "auto",
    "YOLOv8n_AdamW": "AdamW",
    "YOLOv8n_SGD": "SGD",
    "YOLOv8s_best": "AdamW/change if needed",
}

RUN_DIRS = {
    "YOLOv8n_auto": "runs/detect/y8n_auto",
    "YOLOv8n_AdamW": "runs/detect/y8n_adamw",
    "YOLOv8n_SGD": "runs/detect/y8n_sgd",
    "YOLOv8s_best": "runs/detect/y8s_best_adamw",
}


def get_convergence_epoch(run_dir: str) -> int | str:
    """Return first epoch reaching 95% of best mAP50-95, or '-' if unavailable."""
    csv_path = Path(run_dir) / "results.csv"
    if not csv_path.exists():
        return "-"

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    map_col = "metrics/mAP50-95(B)"
    epoch_col = "epoch"
    if map_col not in df.columns or epoch_col not in df.columns:
        return "-"

    best = df[map_col].max()
    if pd.isna(best) or best <= 0:
        return "-"
    reached = df[df[map_col] >= 0.95 * best]
    if reached.empty:
        return "-"
    return int(reached.iloc[0][epoch_col])


def get_training_time(run_dir: str) -> str:
    """Return training time if Ultralytics saved a time column in results.csv."""
    csv_path = Path(run_dir) / "results.csv"
    if not csv_path.exists():
        return "-"
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if "time" in df.columns:
        seconds = float(df["time"].max())
        return f"{seconds / 60:.1f} min"
    return "check train log"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default="docs/model_comparison.csv")
    args = parser.parse_args()

    rows = []
    for model_name, weights in MODEL_PATHS.items():
        weights_path = Path(weights)
        if not weights_path.exists():
            print(f"Skipping {model_name}: missing {weights}")
            continue

        print(f"Evaluating {model_name}...")
        model = YOLO(str(weights_path))
        metrics = model.val(data=args.data, device=args.device, split="val", plots=True)

        rows.append({
            "model": model_name,
            "optimizer": OPTIMIZERS[model_name],
            "convergence_epoch": get_convergence_epoch(RUN_DIRS[model_name]),
            "training_time": get_training_time(RUN_DIRS[model_name]),
            "inference_time_ms_per_image": round(float(metrics.speed.get("inference", 0.0)), 2),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
        })

    if not rows:
        raise SystemExit("No trained weights found. Train models first.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print("\nModel comparison:")
    print(df.to_string(index=False))
    print(f"\nSaved to {output_path.resolve()}")


if __name__ == "__main__":
    main()
