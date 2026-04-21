"""Fine-tune YOLOv8 for better person detection accuracy.

This script is optional. It helps you train (fine-tune) a YOLOv8 model on
YOUR camera views (your labeled dataset), which is the main way to improve
accuracy for your environment.

Prereqs:
  pip install -r requirements.txt

Dataset:
  Provide a YOLO-format dataset + a `data.yaml` file.
  Example `data.yaml` for a single class (person):

    path: C:/datasets/crowd
    train: images/train
    val: images/val
    names:
      0: person

Run:
  python train_yolo.py --data C:/datasets/crowd/data.yaml --epochs 50

Outputs:
  Ultralytics will write runs/ directories with best.pt weights.
"""

from __future__ import annotations

import argparse
import sys

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on a custom dataset")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model (name or .pt path)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device",
        default=None,
        help='Device: None=auto, "cpu", or GPU index like 0'
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if YOLO is None:
        print("[ERROR] ultralytics is not installed. Install with: pip install ultralytics")
        return 2

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs",
        name="crowd_yolo_finetune",
        exist_ok=True,
    )

    print("\n[INFO] Training finished.")
    print("[INFO] Look for weights in: runs/crowd_yolo_finetune/weights/best.pt")
    print("[INFO] Then set Config.YOLO_MODEL to that path in crowd_monitor.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
