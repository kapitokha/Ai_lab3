"""Train YOLOv8 models for Lab Work 3.

Recommended commands:

# Train all four required runs
python scripts/train_yolo.py --device 0 --run all

# For Apple Silicon Mac local training, use MPS
python scripts/train_yolo.py --device mps --run y8n_auto

# For Intel Mac / CPU only, use CPU, but expect slow training
python scripts/train_yolo.py --device cpu --run y8n_auto
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO

# Four runs for the assignment:
# 1-3: YOLOv8 Nano with different optimizers
# 4: YOLOv8 Small using the optimizer that performed best for Nano.
# If your results show that SGD or auto was best, change the optimizer in y8s_best below.
RUNS = {
    "y8n_auto": {"model": "yolov8n.pt", "optimizer": "auto", "name": "y8n_auto"},
    "y8n_adamw": {"model": "yolov8n.pt", "optimizer": "AdamW", "name": "y8n_adamw"},
    "y8n_sgd": {"model": "yolov8n.pt", "optimizer": "SGD", "name": "y8n_sgd"},
    "y8s_best": {"model": "yolov8s.pt", "optimizer": "AdamW", "name": "y8s_best_adamw"},
}


def train_one(run_key: str, device: str, epochs: int, batch: int, imgsz: int, data: str) -> None:
    cfg = RUNS[run_key]
    print(f"\n=== Training {run_key}: model={cfg['model']}, optimizer={cfg['optimizer']} ===")

    model = YOLO(cfg["model"])
    model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=30,  # early stopping is required in the lab task
        optimizer=cfg["optimizer"],
        device=device,
        project="runs/detect",
        name=cfg["name"],
        exist_ok=True,
        pretrained=True,
        seed=42,
        deterministic=True,
        workers=2,
        cos_lr=True,
        close_mosaic=10,
        # Augmentation values are kept identical across runs.
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.10,
        scale=0.50,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.10,
        copy_paste=0.0,
        plots=True,
        save=True,
    )

    print(f"Finished {run_key}. Results are in runs/detect/{cfg['name']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="all", choices=["all", *RUNS.keys()])
    parser.add_argument("--device", default="0", help="0 for Colab GPU, mps for Apple Silicon, cpu for CPU")
    parser.add_argument("--epochs", type=int, default=150, help="Lab requires 100-500 epochs")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", default="data.yaml")
    args = parser.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"Could not find {args.data}. Run from project root.")

    run_keys = list(RUNS.keys()) if args.run == "all" else [args.run]
    for run_key in run_keys:
        train_one(run_key, args.device, args.epochs, args.batch, args.imgsz, args.data)


if __name__ == "__main__":
    main()
