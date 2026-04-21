"""Convert ShanghaiTech (point-annotated) dataset to YOLO box labels.

Why:
- ShanghaiTech provides head/person locations as points in GT_IMG_*.mat
- Person detectors (full-body) undercount badly in dense crowds
- Converting points -> small head boxes lets you fine-tune YOLO for head detection
  and then count detections more accurately.

This script creates YOLO-format labels by placing a box around each GT point.
Box size is estimated per-point from k-nearest-neighbor distances (a common
heuristic in crowd datasets), with min/max clamps.

Input structure (ShanghaiTech official):
  ShanghaiTech/
    part_A/
      train_data/images/IMG_*.jpg
      train_data/ground-truth/GT_IMG_*.mat
      test_data/images/IMG_*.jpg
      test_data/ground-truth/GT_IMG_*.mat
    part_B/...

Output structure (YOLO):
  <out_dir>/
    images/train/*.jpg
    labels/train/*.txt
    images/val/*.jpg
    labels/val/*.txt
    data.yaml

Run (example):
  python convert_shanghaitech_to_yolo.py \
    --input-root "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech" \
    --part A \
    --out-dir "datasets/shanghaitech_head_yolo_A" \
    --k 3 --scale 0.8 --min-box 8 --max-box 80

Notes:
- These are pseudo-boxes; they won’t match a true detection benchmark perfectly,
  but they are good enough to train a head detector and improve counting.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert ShanghaiTech point GT to YOLO box labels")
    p.add_argument("--input-root", required=True, help="Path to ShanghaiTech root folder")
    p.add_argument("--part", choices=["A", "B"], default="A", help="Dataset part (A or B)")
    p.add_argument("--out-dir", required=True, help="Output directory for YOLO dataset")
    p.add_argument("--k", type=int, default=3, help="KNN neighbors for local scale estimate (default: 3)")
    p.add_argument("--scale", type=float, default=0.8, help="Scale factor applied to neighbor distance (default: 0.8)")
    p.add_argument("--min-box", type=int, default=8, help="Minimum box size in pixels (default: 8)")
    p.add_argument("--max-box", type=int, default=80, help="Maximum box size in pixels (default: 80)")
    p.add_argument("--copy-images", action="store_true", help="Copy images into output dataset (default: hardlink if possible)")
    return p.parse_args()


def load_points(mat_path: Path) -> np.ndarray:
    try:
        from scipy.io import loadmat  # type: ignore
    except Exception as e:
        raise RuntimeError("SciPy is required. Install with: pip install scipy") from e

    if not mat_path.exists():
        return np.zeros((0, 2), dtype=np.float64)

    d = loadmat(str(mat_path))
    info = d.get("image_info")
    if info is None:
        return np.zeros((0, 2), dtype=np.float64)

    try:
        entry = info[0, 0][0, 0]
        loc = entry["location"]
        loc = np.array(loc, dtype=np.float64)
        if loc.ndim == 2 and loc.shape[1] == 2:
            return loc
    except Exception:
        pass

    return np.zeros((0, 2), dtype=np.float64)


def knn_box_size(points: np.ndarray, idx: int, k: int, scale: float, min_box: int, max_box: int) -> int:
    if points.shape[0] <= 1:
        return int(max(min_box, min(max_box, 16)))

    p = points[idx]
    d = np.sqrt(np.sum((points - p) ** 2, axis=1))
    d = np.sort(d)

    # d[0] is distance to itself (0). Use next k distances if available.
    start = 1
    end = min(points.shape[0], 1 + max(1, k))
    neigh = d[start:end]
    if neigh.size == 0:
        base = 16.0
    else:
        base = float(np.mean(neigh))

    size = int(round(base * float(scale)))
    size = int(max(min_box, min(max_box, size)))
    return size


def point_to_yolo_box(x: float, y: float, box_size: int, w: int, h: int) -> Tuple[float, float, float, float]:
    half = box_size / 2.0
    x1 = max(0.0, x - half)
    y1 = max(0.0, y - half)
    x2 = min(float(w - 1), x + half)
    y2 = min(float(h - 1), y + half)

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0

    return xc / w, yc / h, bw / w, bh / h


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path, force_copy: bool) -> None:
    ensure_dir(dst.parent)
    if dst.exists():
        return

    if force_copy:
        shutil.copy2(src, dst)
        return

    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def convert_split(split_name: str, images_dir: Path, gt_dir: Path, out_images: Path, out_labels: Path, args: argparse.Namespace) -> int:
    ensure_dir(out_images)
    ensure_dir(out_labels)

    images = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not images:
        print(f"[WARNING] No images found for split {split_name}: {images_dir}")
        return 0

    converted = 0
    for img_path in images:
        # ShanghaiTech naming: IMG_123.jpg -> GT_IMG_123.mat
        stem = img_path.stem
        if stem.startswith("IMG_"):
            idx = stem[len("IMG_"):]
            mat_path = gt_dir / f"GT_IMG_{idx}.mat"
        else:
            mat_path = gt_dir / f"GT_{stem}.mat"

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        pts = load_points(mat_path)

        lines = []
        for i in range(pts.shape[0]):
            x, y = float(pts[i, 0]), float(pts[i, 1])
            size = knn_box_size(pts, i, k=int(args.k), scale=float(args.scale), min_box=int(args.min_box), max_box=int(args.max_box))
            xc, yc, bw, bh = point_to_yolo_box(x, y, size, w, h)
            # class 0: head/person
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        # Write label
        label_out = out_labels / f"{img_path.stem}.txt"
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        # Copy/link image
        img_out = out_images / img_path.name
        link_or_copy(img_path, img_out, force_copy=bool(args.copy_images))

        converted += 1

    print(f"[INFO] Converted {converted} images for split '{split_name}'")
    return converted


def write_data_yaml(out_dir: Path) -> None:
    content = """path: .
train: images/train
val: images/val
names:
  0: head
"""
    (out_dir / "data.yaml").write_text(content, encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_root = Path(args.input_root)
    out_dir = Path(args.out_dir)

    part_dir = input_root / f"part_{args.part}"
    train_images = part_dir / "train_data" / "images"
    train_gt = part_dir / "train_data" / "ground-truth"
    val_images = part_dir / "test_data" / "images"
    val_gt = part_dir / "test_data" / "ground-truth"

    if not train_images.exists() or not train_gt.exists():
        print(f"[ERROR] Missing train split under: {part_dir}")
        return 2
    if not val_images.exists() or not val_gt.exists():
        print(f"[ERROR] Missing test/val split under: {part_dir}")
        return 2

    out_images_train = out_dir / "images" / "train"
    out_labels_train = out_dir / "labels" / "train"
    out_images_val = out_dir / "images" / "val"
    out_labels_val = out_dir / "labels" / "val"

    convert_split("train", train_images, train_gt, out_images_train, out_labels_train, args)
    convert_split("val", val_images, val_gt, out_images_val, out_labels_val, args)

    write_data_yaml(out_dir)
    print(f"[INFO] Wrote dataset yaml: {out_dir / 'data.yaml'}")
    print("[INFO] Next: fine-tune YOLOv8 on this dataset using train_yolo.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
