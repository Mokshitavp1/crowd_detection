"""Scientific evaluation for crowd_detection.

Computes:
- Detection metrics: Precision, Recall, F1, mAP@0.5 (single class: person)
- Counting metrics: MAE, RMSE (predicted count vs GT count)
- System metrics: FPS and latency (ms)

Ground truth formats:

1) YOLO (bounding boxes)
    - Label files: one per image, same basename, .txt extension
    - Each line: <class> <x_center> <y_center> <w> <h> (normalized 0..1)
    - Only class 0 (person) is used for evaluation

2) ShanghaiTech crowd counting (point annotations)
    - Images + ground-truth MAT files: GT_IMG_*.mat
    - Provides head/person locations (points) + total count
    - True mAP cannot be computed without GT bounding boxes; we compute a
      point-based proxy AP using "point-in-predicted-box" matching.

Example folder layout:
  dataset/
    images/
      frame_0001.jpg
      frame_0002.jpg
    labels/
      frame_0001.txt
      frame_0002.txt

Run:
    YOLO:
        python evaluate_metrics.py --dataset yolo --images dataset/images --labels dataset/labels --methods hog yolo proposed

    ShanghaiTech (Part A example):
        python evaluate_metrics.py --dataset shanghaitech --images <...>/images --labels <...>/ground-truth --methods hog yolo proposed

Notes:
- "proposed" runs YOLO detection + the TemporalCrowdPredictor update/forecast each frame to include its overhead,
  and uses the same count smoothing window as the live app.
- For meaningful temporal results (smoothing/prediction), use sequential frames (e.g., extracted from a video).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

import crowd_monitor as cm


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class EvalResult:
    method: str
    precision: float
    recall: float
    f1: float
    map50: float
    mae: float
    rmse: float
    fps: float
    latency_ms: float
    images: int
    gt_boxes: int
    pred_boxes: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate crowd detection metrics")
    p.add_argument(
        "--dataset",
        choices=["yolo", "shanghaitech"],
        default="yolo",
        help="Ground-truth dataset format (default: yolo)",
    )
    p.add_argument("--images", required=True, help="Directory containing images")
    p.add_argument(
        "--labels",
        required=True,
        help="Directory containing labels (YOLO .txt) OR ShanghaiTech ground-truth .mat files",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=["hog", "yolov5", "yolov8", "ssd", "proposed"],
        help=(
            'Methods to evaluate: "hog", "yolov5", "yolov8" (or "yolo"), "ssd", "proposed" '
            '(default: hog yolov5 yolov8 ssd proposed)'
        ),
    )
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold for TP matching (default: 0.5)")
    p.add_argument("--limit", type=int, default=0, help="Limit number of images (0 = all)")
    p.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of initial images used for timing warmup only (default: 2)",
    )
    p.add_argument(
        "--count-calib-images",
        default=None,
        help="Optional calibration images directory for count calibration (affine fit)",
    )
    p.add_argument(
        "--count-calib-labels",
        default=None,
        help="Optional calibration labels directory for count calibration (same format as --dataset)",
    )
    p.add_argument(
        "--count-calib-limit",
        type=int,
        default=0,
        help="Optional limit for calibration set size (0 = all)",
    )
    p.add_argument("--markdown-out", default=None, help="Optional output markdown file for the summary table")
    return p.parse_args()


def fit_affine(x: List[float], y: List[float]) -> Tuple[float, float]:
    """Fit y ~= a*x + b using least squares. Returns (a, b)."""
    if not x:
        return 1.0, 0.0
    X = np.vstack([np.array(x, dtype=np.float64), np.ones((len(x),), dtype=np.float64)]).T
    Y = np.array(y, dtype=np.float64)
    try:
        sol, *_ = np.linalg.lstsq(X, Y, rcond=None)
        a = float(sol[0])
        b = float(sol[1])
        if not np.isfinite(a) or not np.isfinite(b):
            return 1.0, 0.0
        return a, b
    except Exception:
        return 1.0, 0.0


def list_images(images_dir: Path, limit: int = 0) -> List[Path]:
    files = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort(key=lambda p: p.name)
    if limit and limit > 0:
        files = files[:limit]
    return files


def yolo_label_path(labels_dir: Path, image_path: Path) -> Path:
    return labels_dir / f"{image_path.stem}.txt"


def shanghaitech_gt_path(gt_dir: Path, image_path: Path) -> Path:
    """Map IMG_123.jpg -> GT_IMG_123.mat (ShanghaiTech convention)."""
    stem = image_path.stem
    if stem.startswith("IMG_"):
        suffix = stem[len("IMG_"):]
        return gt_dir / f"GT_IMG_{suffix}.mat"
    # fallback: try direct mapping
    return gt_dir / f"GT_{stem}.mat"


def load_shanghaitech_points(gt_mat_file: Path) -> np.ndarray:
    """Load point locations (N x 2) from ShanghaiTech GT mat."""
    try:
        from scipy.io import loadmat  # type: ignore
    except Exception as e:
        raise RuntimeError("SciPy is required for ShanghaiTech .mat files. Install with: pip install scipy") from e

    if not gt_mat_file.exists():
        return np.zeros((0, 2), dtype=np.float64)

    d = loadmat(str(gt_mat_file))
    if "image_info" not in d:
        return np.zeros((0, 2), dtype=np.float64)

    info = d["image_info"]
    try:
        entry = info[0, 0][0, 0]
        loc = entry["location"]
        loc = np.array(loc, dtype=np.float64)
        if loc.ndim == 2 and loc.shape[1] == 2:
            return loc
    except Exception:
        pass

    return np.zeros((0, 2), dtype=np.float64)


def load_yolo_boxes(label_file: Path, img_w: int, img_h: int, class_id: int = 0) -> List[Tuple[float, float, float, float]]:
    """Return GT boxes as xyxy (float pixel coords)."""
    if not label_file.exists():
        return []

    boxes: List[Tuple[float, float, float, float]] = []
    text = label_file.read_text(encoding="utf-8").strip()
    if not text:
        return []

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
        except ValueError:
            continue
        if cls != class_id:
            continue
        try:
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            continue

        x1 = (xc - w / 2.0) * img_w
        y1 = (yc - h / 2.0) * img_h
        x2 = (xc + w / 2.0) * img_w
        y2 = (yc + h / 2.0) * img_h

        x1 = float(max(0.0, min(img_w - 1.0, x1)))
        y1 = float(max(0.0, min(img_h - 1.0, y1)))
        x2 = float(max(0.0, min(img_w - 1.0, x2)))
        y2 = float(max(0.0, min(img_h - 1.0, y2)))

        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

    return boxes


def xywh_to_xyxy(box: Tuple[int, int, int, int]) -> Tuple[float, float, float, float]:
    x, y, w, h = box
    return float(x), float(y), float(x + w), float(y + h)


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_predictions(
    preds_xyxy: List[Tuple[float, float, float, float]],
    scores: List[float],
    gts_xyxy: List[Tuple[float, float, float, float]],
    iou_threshold: float,
) -> List[Tuple[float, bool]]:
    """Greedy per-image matching. Returns list of (score, is_tp) for each prediction."""
    if not preds_xyxy:
        return []

    order = sorted(range(len(preds_xyxy)), key=lambda i: scores[i], reverse=True)
    gt_used = [False] * len(gts_xyxy)
    scored_flags: List[Tuple[float, bool]] = []

    for i in order:
        p = preds_xyxy[i]
        best_j = -1
        best_iou = 0.0
        for j, gt in enumerate(gts_xyxy):
            if gt_used[j]:
                continue
            v = iou_xyxy(p, gt)
            if v > best_iou:
                best_iou = v
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            gt_used[best_j] = True
            scored_flags.append((float(scores[i]), True))
        else:
            scored_flags.append((float(scores[i]), False))

    return scored_flags


def match_predictions_to_points(
    preds_xyxy: List[Tuple[float, float, float, float]],
    scores: List[float],
    gt_points_xy: np.ndarray,
) -> List[Tuple[float, bool]]:
    """Point-based matching for datasets without GT boxes.

    A prediction is a TP if it contains at least one unmatched GT point.
    This is a proxy for detection quality on point-annotated crowd datasets.
    """
    if len(preds_xyxy) == 0:
        return []

    points = gt_points_xy
    used = np.zeros((points.shape[0],), dtype=bool)

    order = sorted(range(len(preds_xyxy)), key=lambda i: scores[i], reverse=True)
    scored_flags: List[Tuple[float, bool]] = []

    for i in order:
        x1, y1, x2, y2 = preds_xyxy[i]
        matched_idx = -1
        if points.shape[0] > 0:
            # Find first unmatched point within the box
            inside = (
                (points[:, 0] >= x1)
                & (points[:, 0] <= x2)
                & (points[:, 1] >= y1)
                & (points[:, 1] <= y2)
                & (~used)
            )
            idxs = np.where(inside)[0]
            if idxs.size > 0:
                matched_idx = int(idxs[0])

        if matched_idx >= 0:
            used[matched_idx] = True
            scored_flags.append((float(scores[i]), True))
        else:
            scored_flags.append((float(scores[i]), False))

    return scored_flags


def compute_prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_ap(scored_flags: List[Tuple[float, bool]], num_gt: int) -> float:
    """Compute AP (area under precision-recall curve) for a single class at a fixed IoU."""
    if num_gt <= 0:
        return 0.0
    if not scored_flags:
        return 0.0

    scored_flags = sorted(scored_flags, key=lambda x: x[0], reverse=True)
    tps = np.array([1.0 if is_tp else 0.0 for _, is_tp in scored_flags], dtype=np.float64)
    fps = 1.0 - tps

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)

    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    recall = cum_tp / float(num_gt)

    # Precision envelope + integration (VOC-style continuous)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def compute_mae_rmse(pred_counts: List[int], gt_counts: List[int]) -> Tuple[float, float]:
    if not gt_counts:
        return 0.0, 0.0
    diffs = np.array(pred_counts, dtype=np.float64) - np.array(gt_counts, dtype=np.float64)
    mae = float(np.mean(np.abs(diffs)))
    rmse = float(math.sqrt(float(np.mean(diffs * diffs))))
    return mae, rmse


def format_table(results: List[EvalResult], dataset: str) -> str:
    headers = [
        "Method",
        "Precision",
        "Recall",
        "F1",
        ("mAP@0.5" if dataset == "yolo" else "AP(point)"),
        "MAE",
        "RMSE",
        "FPS",
        "Latency(ms)",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]

    for r in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    r.method,
                    f"{r.precision:.3f}",
                    f"{r.recall:.3f}",
                    f"{r.f1:.3f}",
                    f"{r.map50:.3f}",
                    f"{r.mae:.3f}",
                    f"{r.rmse:.3f}",
                    f"{r.fps:.1f}",
                    f"{r.latency_ms:.1f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def evaluate_method(
    method: str,
    images: List[Path],
    labels_dir: Path,
    iou_threshold: float,
    dataset: str,
    warmup: int,
    count_calib: Optional[Tuple[List[Path], Path, str]],
) -> EvalResult:
    # Configure backend and whether to include the temporal predictor overhead
    method_lower = method.lower()
    if method_lower not in {"hog", "yolo", "yolov8", "yolov5", "ssd", "proposed"}:
        raise ValueError(f"Unknown method: {method}")

    if method_lower == "hog":
        cm.Config.DETECTOR_BACKEND = "hog"
        use_temporal = False
        use_smoothing = False
        method_name = "HOG+SVM"
    elif method_lower in {"yolo", "yolov8"}:
        cm.Config.DETECTOR_BACKEND = "yolo"
        use_temporal = False
        use_smoothing = False
        method_name = "YOLOv8"
    elif method_lower == "yolov5":
        cm.Config.DETECTOR_BACKEND = "yolov5"
        use_temporal = False
        use_smoothing = False
        method_name = "YOLOv5"
    elif method_lower == "ssd":
        cm.Config.DETECTOR_BACKEND = "ssd"
        use_temporal = False
        use_smoothing = False
        method_name = "SSD"
    else:
        cm.Config.DETECTOR_BACKEND = "yolo"
        use_temporal = True
        use_smoothing = True
        method_name = "Proposed (YOLOv8 + Temporal)"

    detector = cm.PeopleDetector(strict_backend=True)

    predictor: Optional[cm.TemporalCrowdPredictor] = None
    if use_temporal:
        predictor = cm.TemporalCrowdPredictor(
            window_seconds=cm.Config.PREDICTION_WINDOW_SECONDS,
            horizon_seconds=cm.Config.PREDICTION_HORIZON_SECONDS,
            min_points=cm.Config.PREDICTION_MIN_POINTS,
            sample_interval_seconds=cm.Config.PREDICTION_SAMPLE_INTERVAL_SECONDS,
            clip_slope_abs=cm.Config.PREDICTION_CLIP_SLOPE_ABS,
        )

    smoothing_window = cm.deque(maxlen=5) if use_smoothing else None

    all_scored_flags: List[Tuple[float, bool]] = []
    pred_counts_raw: List[float] = []
    gt_counts: List[float] = []

    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0

    latencies: List[float] = []

    # Optional count calibration: fit a,b on a separate set (does not change detection metrics)
    a_cal, b_cal = 1.0, 0.0
    if count_calib is not None:
        calib_images, calib_labels_dir, calib_dataset = count_calib
        x_pred: List[float] = []
        y_gt: List[float] = []

        smoothing_window_cal = cm.deque(maxlen=5) if use_smoothing else None
        predictor_cal: Optional[cm.TemporalCrowdPredictor] = None
        if use_temporal:
            predictor_cal = cm.TemporalCrowdPredictor(
                window_seconds=cm.Config.PREDICTION_WINDOW_SECONDS,
                horizon_seconds=cm.Config.PREDICTION_HORIZON_SECONDS,
                min_points=cm.Config.PREDICTION_MIN_POINTS,
                sample_interval_seconds=cm.Config.PREDICTION_SAMPLE_INTERVAL_SECONDS,
                clip_slope_abs=cm.Config.PREDICTION_CLIP_SLOPE_ABS,
            )

        for img_path in calib_images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            if calib_dataset == "yolo":
                gt = load_yolo_boxes(yolo_label_path(calib_labels_dir, img_path), w, h, class_id=0)
                gt_count = float(len(gt))
            else:
                pts = load_shanghaitech_points(shanghaitech_gt_path(calib_labels_dir, img_path))
                gt_count = float(pts.shape[0])

            boxes, _scores = detector.detect_with_scores(img)
            pred_count = float(len(boxes))
            if smoothing_window_cal is not None:
                smoothing_window_cal.append(pred_count)
                pred_count = float(round(sum(smoothing_window_cal) / len(smoothing_window_cal)))
            if predictor_cal is not None:
                predictor_cal.update(int(pred_count))
                _ = predictor_cal.forecast()

            x_pred.append(float(pred_count))
            y_gt.append(float(gt_count))

        a_cal, b_cal = fit_affine(x_pred, y_gt)

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        gt_boxes: List[Tuple[float, float, float, float]] = []
        gt_points = np.zeros((0, 2), dtype=np.float64)
        if dataset == "yolo":
            gt_boxes = load_yolo_boxes(yolo_label_path(labels_dir, img_path), w, h, class_id=0)
        else:
            gt_points = load_shanghaitech_points(shanghaitech_gt_path(labels_dir, img_path))

        # Warmup for timing stability (still compute metrics for all images).
        do_time = idx >= max(0, int(warmup))

        start = time.perf_counter() if do_time else None
        pred_boxes_xywh, scores = detector.detect_with_scores(img)

        # Optional smoothing/prediction overhead for the "proposed" method
        if smoothing_window is not None:
            smoothing_window.append(len(pred_boxes_xywh))
            smoothed = int(round(sum(smoothing_window) / len(smoothing_window)))
        else:
            smoothed = len(pred_boxes_xywh)

        if predictor is not None:
            predictor.update(smoothed)
            _ = predictor.forecast()

        if do_time and start is not None:
            latencies.append(time.perf_counter() - start)

        pred_boxes = [xywh_to_xyxy(b) for b in pred_boxes_xywh]
        if len(scores) != len(pred_boxes):
            scores = [1.0] * len(pred_boxes)

        if dataset == "yolo":
            scored_flags = match_predictions(pred_boxes, scores, gt_boxes, iou_threshold=iou_threshold)
        else:
            scored_flags = match_predictions_to_points(pred_boxes, scores, gt_points)
        all_scored_flags.extend(scored_flags)

        tp = sum(1 for _, is_tp in scored_flags if is_tp)
        fp = sum(1 for _, is_tp in scored_flags if not is_tp)

        total_tp += tp
        total_fp += fp
        total_gt += (len(gt_boxes) if dataset == "yolo" else int(gt_points.shape[0]))
        total_pred += len(pred_boxes)

        # Counting metrics: compare smoothed (if enabled) vs GT count
        pred_counts_raw.append(float(smoothed))
        gt_counts.append(float(len(gt_boxes) if dataset == "yolo" else int(gt_points.shape[0])))

    fn = max(0, total_gt - total_tp)
    precision, recall, f1 = compute_prf(total_tp, total_fp, fn)
    ap50 = compute_ap(all_scored_flags, num_gt=total_gt)

    # Apply count calibration if configured
    pred_counts = [max(0.0, a_cal * x + b_cal) for x in pred_counts_raw]
    mae, rmse = compute_mae_rmse([int(round(x)) for x in pred_counts], [int(round(y)) for y in gt_counts])

    if latencies:
        mean_latency = float(np.mean(np.array(latencies, dtype=np.float64)))
    else:
        mean_latency = 0.0

    fps = (1.0 / mean_latency) if mean_latency > 0 else 0.0

    return EvalResult(
        method=method_name,
        precision=precision,
        recall=recall,
        f1=f1,
        map50=ap50,
        mae=mae,
        rmse=rmse,
        fps=fps,
        latency_ms=mean_latency * 1000.0,
        images=len(images),
        gt_boxes=total_gt,
        pred_boxes=total_pred,
    )


def main() -> int:
    args = parse_args()

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)

    if not images_dir.exists() or not images_dir.is_dir():
        print(f"[ERROR] images dir not found: {images_dir}")
        return 2
    if not labels_dir.exists() or not labels_dir.is_dir():
        print(f"[ERROR] labels dir not found: {labels_dir}")
        return 2

    images = list_images(images_dir, limit=args.limit)
    if not images:
        print(f"[ERROR] no images found in: {images_dir}")
        return 2

    count_calib = None
    if args.count_calib_images and args.count_calib_labels:
        calib_images_dir = Path(args.count_calib_images)
        calib_labels_dir = Path(args.count_calib_labels)
        if not calib_images_dir.exists() or not calib_images_dir.is_dir():
            print(f"[ERROR] calibration images dir not found: {calib_images_dir}")
            return 2
        if not calib_labels_dir.exists() or not calib_labels_dir.is_dir():
            print(f"[ERROR] calibration labels dir not found: {calib_labels_dir}")
            return 2
        calib_images = list_images(calib_images_dir, limit=int(args.count_calib_limit))
        if not calib_images:
            print(f"[ERROR] no calibration images found in: {calib_images_dir}")
            return 2
        count_calib = (calib_images, calib_labels_dir, str(args.dataset).lower())

    results: List[EvalResult] = []
    for m in args.methods:
        try:
            r = evaluate_method(
                m,
                images,
                labels_dir,
                iou_threshold=float(args.iou),
                dataset=str(args.dataset).lower(),
                warmup=int(args.warmup),
                count_calib=count_calib,
            )
        except Exception as e:
            print(f"[ERROR] failed to evaluate method '{m}': {e}")
            continue
        results.append(r)

    if not results:
        print("[ERROR] no results")
        return 2

    dataset = str(args.dataset).lower()
    table = format_table(results, dataset=dataset)
    print("\n=== Evaluation Summary ===")
    if dataset == "yolo":
        print(f"Dataset: yolo | Images: {len(images)} | IoU: {args.iou}")
    else:
        print(f"Dataset: shanghaitech | Images: {len(images)} | Matching: point-in-box (proxy AP)")
    print(table)

    if args.markdown_out:
        out_path = Path(args.markdown_out)
        out_path.write_text(table, encoding="utf-8")
        print(f"[INFO] wrote markdown table: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
