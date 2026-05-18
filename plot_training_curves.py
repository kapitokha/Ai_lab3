"""Create clean training plots from Ultralytics results.csv files.

Example:
python scripts/plot_training_curves.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RUNS = {
    "YOLOv8n auto": "runs/detect/y8n_auto/results.csv",
    "YOLOv8n AdamW": "runs/detect/y8n_adamw/results.csv",
    "YOLOv8n SGD": "runs/detect/y8n_sgd/results.csv",
    "YOLOv8s best": "runs/detect/y8s_best_adamw/results.csv",
}

PLOTS = {
    "box_loss": ["train/box_loss", "val/box_loss"],
    "cls_loss": ["train/cls_loss", "val/cls_loss"],
    "mAP50": ["metrics/mAP50(B)"],
    "mAP50_95": ["metrics/mAP50-95(B)"],
    "precision_recall": ["metrics/precision(B)", "metrics/recall(B)"],
}


def main() -> None:
    out_dir = Path("docs/training_curves")
    out_dir.mkdir(parents=True, exist_ok=True)

    for run_name, csv_file in RUNS.items():
        path = Path(csv_file)
        if not path.exists():
            print(f"Skipping missing file: {path}")
            continue

        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]

        for plot_name, columns in PLOTS.items():
            available = [c for c in columns if c in df.columns]
            if not available:
                continue

            plt.figure(figsize=(9, 5))
            for col in available:
                plt.plot(df["epoch"], df[col], label=col)

            # Mark the best mAP50-95 point when possible.
            if "metrics/mAP50-95(B)" in df.columns:
                best_idx = df["metrics/mAP50-95(B)"].idxmax()
                best_epoch = df.loc[best_idx, "epoch"]
                plt.axvline(best_epoch, linestyle="--", label=f"best epoch {int(best_epoch)}")

            plt.title(f"{run_name}: {plot_name}")
            plt.xlabel("Epoch")
            plt.ylabel("Metric value")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            safe_name = run_name.lower().replace(" ", "_")
            output = out_dir / f"{safe_name}_{plot_name}.png"
            plt.savefig(output, dpi=180)
            plt.close()
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
