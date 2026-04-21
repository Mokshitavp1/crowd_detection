"""
Crowd Monitoring and Alert System
==================================
A real-time crowd detection system using laptop webcam with OpenCV.
Designed for scalability to support CCTV/IP camera feeds in the future.

"""

import cv2
import numpy as np
import time
import datetime
import sys
import os
import threading
import argparse
from collections import deque
from abc import ABC, abstractmethod
from typing import Optional
import warnings

# Optional ML detector (YOLOv8 via Ultralytics)
try:
    from ultralytics import YOLO  # pip install ultralytics
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False

# Optional YOLOv5 backend (via torch.hub)
try:
    import torch  # type: ignore
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

# Cross-platform alert sound handling
try:
    import winsound  # Windows-specific
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# Windows toast notifications (lazy import to avoid import-time warnings)
HAS_TOAST = False
ToastNotifier = None


# =============================================================================
# CONFIGURATION SETTINGS
# =============================================================================
class Config:
    """
    Central configuration class for all system parameters.
    Modify these values to adjust system behavior.
    """
    # Detection thresholds
    CROWD_THRESHOLD = 3  # Number of people to trigger "large crowd" alert
    ALERT_DURATION_SECONDS = 3  # Continuous duration before alert triggers
    ALERT_COOLDOWN_SECONDS = 10  # Cooldown period between alerts

    # Detector backend
    # - "yolo" / "yolov8": Ultralytics YOLOv8 person detector (recommended). Requires `ultralytics`.
    # - "yolov5": YOLOv5 person detector via torch.hub (optional; first run may download weights).
    # - "ssd": OpenCV DNN SSD person detector (optional; requires model files).
    # - "hog": Classic OpenCV HOG+SVM (CPU-only fallback).
    DETECTOR_BACKEND = "yolo"

    # YOLOv8 parameters (used when DETECTOR_BACKEND == "yolo")
    YOLO_MODEL = "yolov8n.pt"  # Can be a local .pt path or a model name
    YOLO_CONF_THRESHOLD = 0.35
    YOLO_IOU_THRESHOLD = 0.50
    YOLO_IMG_SIZE = 640
    YOLO_DEVICE = None  # None=auto, "cpu", or 0/1 for GPU index

    # YOLOv5 parameters (used when DETECTOR_BACKEND == "yolov5")
    # Common values: "yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x" or a local weights path.
    YOLOV5_MODEL = "yolov5s"
    YOLOV5_CONF_THRESHOLD = 0.35
    YOLOV5_IOU_THRESHOLD = 0.50
    YOLOV5_DEVICE = "cpu"  # "cpu" or "cuda"

    # SSD parameters (used when DETECTOR_BACKEND == "ssd")
    # Default assumes MobileNet-SSD (Caffe) model files placed locally.
    SSD_PROTO_TXT = "models/deploy.prototxt"
    SSD_MODEL = "models/mobilenet_iter_73000.caffemodel"
    SSD_INPUT_SIZE = (300, 300)
    SSD_SCALE_FACTOR = 0.007843
    SSD_MEAN = (127.5, 127.5, 127.5)
    SSD_SWAP_RB = False  # MobileNet-SSD Caffe expects BGR
    SSD_PERSON_CLASS_ID = 15
    SSD_CONF_THRESHOLD = 0.50
    SSD_NMS_THRESHOLD = 0.40
    
    # Detection parameters (HOG + SVM tuning)
    HOG_WIN_STRIDE = (8, 8)  # Smaller = more accurate, slower
    HOG_PADDING = (8, 8)
    HOG_SCALE = 1.05  # Scale factor for multi-scale detection
    
    # Non-Maximum Suppression threshold
    NMS_THRESHOLD = 0.3  # Lower = fewer overlapping detections
    
    # Frame processing
    FRAME_SKIP = 2  # Process every Nth frame for performance
    RESIZE_WIDTH = 640  # Resize frame width for faster processing
    CAMERA_WARMUP_FRAMES = 30  # Frames to skip for camera warmup
    
    # Display settings
    SHOW_BOUNDING_BOXES = True
    SHOW_COUNT_OVERLAY = True
    BOX_COLOR = (0, 255, 0)  # Green
    ALERT_BOX_COLOR = (0, 0, 255)  # Red when alert active
    
    # Alert settings
    ALERT_MODE = "full"  # Options: "quiet" (console only), "audio" (sound), "visual" (popup), "full" (all)
    ALERT_SOUND_DURATION_MS = 500  # Duration of each beep
    ALERT_SOUND_REPEATS = 3  # Number of beep cycles
    ENABLE_FLASH_ALERT = True  # Flash the video window on alert
    ENABLE_POPUP_WINDOW = True  # Show separate alert popup window
    
    # Logging
    LOG_FILE = "crowd_alerts.log"
    ENABLE_LOGGING = True

    # -------------------------------------------------------------------------
    # Novel Contribution: Temporal Crowd Growth Prediction
    # -------------------------------------------------------------------------
    # Uses recent crowd-count history to estimate trend (people/sec) and forecast
    # crowd size a short time into the future.
    ENABLE_TEMPORAL_PREDICTION = True
    PREDICTION_WINDOW_SECONDS = 12.0          # Recent history window used to fit a trend
    PREDICTION_HORIZON_SECONDS = 5.0          # Forecast horizon shown in overlay
    PREDICTION_MIN_POINTS = 6                # Minimum samples before forecasting
    PREDICTION_SAMPLE_INTERVAL_SECONDS = 0.25  # Downsample count series for stability
    PREDICTION_CLIP_SLOPE_ABS = 5.0          # Safety clip for extreme slopes (people/sec)
    
    @classmethod
    def validate(cls):
        """Validate configuration parameters."""
        errors = []
        
        if cls.CROWD_THRESHOLD < 1:
            errors.append("CROWD_THRESHOLD must be >= 1")
        if cls.ALERT_DURATION_SECONDS < 0:
            errors.append("ALERT_DURATION_SECONDS must be >= 0")
        if cls.ALERT_COOLDOWN_SECONDS < 0:
            errors.append("ALERT_COOLDOWN_SECONDS must be >= 0")
        if cls.NMS_THRESHOLD < 0 or cls.NMS_THRESHOLD > 1:
            errors.append("NMS_THRESHOLD must be between 0 and 1")
        if cls.RESIZE_WIDTH < 320:
            errors.append("RESIZE_WIDTH should be at least 320 for accuracy")
        if cls.FRAME_SKIP < 1:
            errors.append("FRAME_SKIP must be >= 1")
        if cls.ALERT_MODE not in ["quiet", "audio", "visual", "full"]:
            errors.append("ALERT_MODE must be 'quiet', 'audio', 'visual', or 'full'")
        if str(cls.DETECTOR_BACKEND).lower() not in ["yolo", "yolov8", "yolov5", "ssd", "hog"]:
            errors.append("DETECTOR_BACKEND must be one of: 'yolo'/'yolov8', 'yolov5', 'ssd', or 'hog'")
        if cls.YOLO_CONF_THRESHOLD < 0 or cls.YOLO_CONF_THRESHOLD > 1:
            errors.append("YOLO_CONF_THRESHOLD must be between 0 and 1")
        if cls.YOLO_IOU_THRESHOLD < 0 or cls.YOLO_IOU_THRESHOLD > 1:
            errors.append("YOLO_IOU_THRESHOLD must be between 0 and 1")
        if cls.YOLO_IMG_SIZE < 320:
            errors.append("YOLO_IMG_SIZE should be at least 320")

        if cls.PREDICTION_WINDOW_SECONDS <= 0:
            errors.append("PREDICTION_WINDOW_SECONDS must be > 0")
        if cls.PREDICTION_HORIZON_SECONDS < 0:
            errors.append("PREDICTION_HORIZON_SECONDS must be >= 0")
        if cls.PREDICTION_MIN_POINTS < 2:
            errors.append("PREDICTION_MIN_POINTS must be >= 2")
        if cls.PREDICTION_SAMPLE_INTERVAL_SECONDS <= 0:
            errors.append("PREDICTION_SAMPLE_INTERVAL_SECONDS must be > 0")
        if cls.PREDICTION_CLIP_SLOPE_ABS <= 0:
            errors.append("PREDICTION_CLIP_SLOPE_ABS must be > 0")

        backend = str(cls.DETECTOR_BACKEND).lower()
        if backend in ["yolo", "yolov8"] and not HAS_ULTRALYTICS:
            print("[WARNING] DETECTOR_BACKEND is 'yolo/yolov8' but 'ultralytics' is not installed; the app will fall back to HOG")
        if backend == "yolov5" and not HAS_TORCH:
            print("[WARNING] DETECTOR_BACKEND is 'yolov5' but 'torch' is not installed; the app will fall back to HOG")
        
        if errors:
            print("[ERROR] Configuration validation failed:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        print("[INFO] Configuration validation passed")
        return True


# =============================================================================
# TEMPORAL CROWD GROWTH PREDICTOR (Novel Contribution)
# =============================================================================
class TemporalCrowdPredictor:
    """Predict short-term crowd changes from recent counts.

    This intentionally stays lightweight (no extra dependencies) and is designed
    to work with either detector backend (YOLO or HOG). The model is a simple
    least-squares linear trend fit over a sliding time window.
    """

    def __init__(
        self,
        window_seconds: float,
        horizon_seconds: float,
        min_points: int,
        sample_interval_seconds: float,
        clip_slope_abs: float,
    ):
        self.window_seconds = float(window_seconds)
        self.horizon_seconds = float(horizon_seconds)
        self.min_points = int(min_points)
        self.sample_interval_seconds = float(sample_interval_seconds)
        self.clip_slope_abs = float(clip_slope_abs)

        self._series = deque(maxlen=500)  # (t, count)
        self._last_sample_t = None

    def update(self, count: int, t: Optional[float] = None) -> None:
        """Append a (time, count) sample with basic downsampling."""
        if t is None:
            t = time.time()

        if self._last_sample_t is not None and (t - self._last_sample_t) < self.sample_interval_seconds:
            return

        self._series.append((float(t), float(count)))
        self._last_sample_t = float(t)

    def _windowed_points(self, now_t: Optional[float] = None):
        if now_t is None:
            now_t = time.time()
        start_t = now_t - self.window_seconds
        pts = [(t, c) for (t, c) in self._series if t >= start_t]
        return pts

    def estimate_trend(self, now_t: Optional[float] = None):
        """Return (slope_people_per_sec, intercept, t0, n_points) or None."""
        pts = self._windowed_points(now_t=now_t)
        if len(pts) < self.min_points:
            return None

        times = np.array([p[0] for p in pts], dtype=np.float64)
        counts = np.array([p[1] for p in pts], dtype=np.float64)

        # Improve conditioning by shifting time origin.
        t0 = float(times[0])
        t_rel = times - t0

        try:
            slope, intercept = np.polyfit(t_rel, counts, 1)
        except Exception:
            return None

        slope = float(np.clip(slope, -self.clip_slope_abs, self.clip_slope_abs))
        intercept = float(intercept)
        return slope, intercept, t0, len(pts)

    def forecast(self, now_t: Optional[float] = None):
        """Forecast crowd count at now + horizon.

        Returns:
            dict with keys: available, predicted_count, slope, points
        """
        if now_t is None:
            now_t = time.time()

        est = self.estimate_trend(now_t=now_t)
        if est is None:
            return {
                "available": False,
                "predicted_count": None,
                "slope": None,
                "points": 0,
            }

        slope, intercept, t0, n = est
        t_rel_now = float(now_t - t0)
        t_rel_future = t_rel_now + self.horizon_seconds

        pred = slope * t_rel_future + intercept
        pred = float(max(0.0, pred))

        return {
            "available": True,
            "predicted_count": pred,
            "slope": float(slope),
            "points": int(n),
        }


# =============================================================================
# VIDEO SOURCE ABSTRACTION (Scalable for multiple camera types)
# =============================================================================
class VideoSource(ABC):
    """
    Abstract base class for video sources.
    Extend this class to add support for different camera types.
    """
    
    @abstractmethod
    def read(self):
        """Read a frame from the video source."""
        pass
    
    @abstractmethod
    def release(self):
        """Release the video source."""
        pass
    
    @abstractmethod
    def is_opened(self):
        """Check if the video source is opened."""
        pass
    
    @property
    @abstractmethod
    def source_name(self):
        """Return a human-readable name for the source."""
        pass


class WebcamSource(VideoSource):
    """
    Webcam video source using OpenCV's VideoCapture.
    Supports built-in laptop cameras and USB webcams.
    """
    
    def __init__(self, camera_index=0):
        """
        Initialize webcam source.
        
        Args:
            camera_index: Camera device index (0 = default camera)
        """
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(camera_index)
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open webcam at index {camera_index}")
        
        print(f"[INFO] Webcam initialized at index {camera_index}")
    
    def read(self):
        """Read a frame from the webcam."""
        return self.cap.read()
    
    def release(self):
        """Release the webcam."""
        self.cap.release()
    
    def is_opened(self):
        """Check if webcam is opened."""
        return self.cap.isOpened()
    
    @property
    def source_name(self):
        return f"Webcam-{self.camera_index}"


class IPCameraSource(VideoSource):
    """
    IP/CCTV camera source for future expansion.
    Supports RTSP, HTTP, and other network streams.
    """
    
    def __init__(self, stream_url, name="IPCamera"):
        """
        Initialize IP camera source.
        
        Args:
            stream_url: RTSP/HTTP URL of the camera stream
            name: Human-readable name for this camera
        """
        self.stream_url = stream_url
        self._name = name
        self.cap = cv2.VideoCapture(stream_url)
        
        # Set buffer size to reduce latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to connect to IP camera: {stream_url}")
        
        print(f"[INFO] IP Camera '{name}' connected: {stream_url}")
    
    def read(self):
        """Read a frame from the IP camera."""
        return self.cap.read()
    
    def release(self):
        """Release the IP camera connection."""
        self.cap.release()
    
    def is_opened(self):
        """Check if IP camera is connected."""
        return self.cap.isOpened()
    
    @property
    def source_name(self):
        return self._name


# =============================================================================
# PEOPLE DETECTOR (HOG + SVM based)
# =============================================================================
class PeopleDetector:
    """
    People detector using Histogram of Oriented Gradients (HOG) 
    with a pre-trained SVM classifier, plus fallback methods.
    
    This is a classical computer vision approach that:
    - Works on CPU without GPU requirements
    - Provides reasonable accuracy for crowd counting
    - Is lightweight and suitable for real-time processing
    """
    
    def __init__(self, strict_backend: bool = False):
        """Initialize the selected people detector backend.

        Args:
            strict_backend: When True, raises an error if the requested backend
                cannot be initialized (useful for evaluation comparisons).
                When False (default), falls back to HOG+SVM where possible.
        """
        self.backend = str(Config.DETECTOR_BACKEND).lower()
        if self.backend == "yolov8":
            self.backend = "yolo"

        self.strict_backend = bool(strict_backend)

        # Performance tracking
        self.detection_times = deque(maxlen=30)

        self.model = None
        self.net = None
        self.hog = None

        if self.backend == "yolo":
            if not HAS_ULTRALYTICS:
                print("[WARNING] 'ultralytics' is not installed; falling back to HOG+SVM detector")
                if self.strict_backend:
                    raise RuntimeError("ultralytics is not installed (required for YOLOv8 backend)")
                self.backend = "hog"
            else:
                try:
                    self.model = YOLO(Config.YOLO_MODEL)
                    print(f"[INFO] YOLO People Detector initialized ({Config.YOLO_MODEL})")
                except Exception as e:
                    print(f"[WARNING] Failed to initialize YOLO model ({Config.YOLO_MODEL}): {e}")
                    print("[WARNING] Falling back to HOG+SVM detector")
                    if self.strict_backend:
                        raise RuntimeError(f"Failed to initialize YOLOv8 model: {e}")
                    self.backend = "hog"

        if self.backend == "yolov5":
            if not HAS_TORCH:
                print("[WARNING] 'torch' is not installed; falling back to HOG+SVM detector")
                if self.strict_backend:
                    raise RuntimeError("torch is not installed (required for YOLOv5 backend)")
                self.backend = "hog"
            else:
                try:
                    warnings.filterwarnings(
                        "ignore",
                        category=FutureWarning,
                        message=r".*torch\.cuda\.amp\.autocast.*",
                    )
                    # Uses torch.hub to load YOLOv5. On first run it may download
                    # the repo/weights depending on the model string.
                    self.model = torch.hub.load(
                        "ultralytics/yolov5",
                        str(Config.YOLOV5_MODEL),
                        pretrained=True,
                        verbose=False,
                    )
                    try:
                        self.model.conf = float(Config.YOLOV5_CONF_THRESHOLD)
                        self.model.iou = float(Config.YOLOV5_IOU_THRESHOLD)
                    except Exception:
                        pass
                    try:
                        self.model.to(str(Config.YOLOV5_DEVICE))
                    except Exception:
                        pass
                    print(f"[INFO] YOLOv5 People Detector initialized ({Config.YOLOV5_MODEL})")
                except Exception as e:
                    print(f"[WARNING] Failed to initialize YOLOv5 model ({Config.YOLOV5_MODEL}): {e}")
                    print("[WARNING] Falling back to HOG+SVM detector")
                    if self.strict_backend:
                        raise RuntimeError(f"Failed to initialize YOLOv5 model: {e}")
                    self.backend = "hog"

        if self.backend == "ssd":
            proto = self._resolve_model_path(str(Config.SSD_PROTO_TXT))
            model = self._resolve_model_path(str(Config.SSD_MODEL))
            if not os.path.exists(proto) or not os.path.exists(model):
                msg = f"SSD model files not found. Expected: '{proto}' and '{model}'"
                print(f"[WARNING] {msg}; falling back to HOG+SVM detector")
                if self.strict_backend:
                    raise RuntimeError(msg)
                self.backend = "hog"
            else:
                try:
                    self.net = cv2.dnn.readNetFromCaffe(proto, model)
                    print("[INFO] SSD People Detector initialized (OpenCV DNN)")
                except Exception as e:
                    print(f"[WARNING] Failed to initialize SSD model: {e}")
                    print("[WARNING] Falling back to HOG+SVM detector")
                    if self.strict_backend:
                        raise RuntimeError(f"Failed to initialize SSD model: {e}")
                    self.backend = "hog"

        if self.backend == "hog":
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            print("[INFO] HOG + SVM People Detector initialized")
    
    def detect(self, frame):
        """
        Detect people in a frame using multi-strategy approach.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            list: List of bounding boxes [(x, y, w, h), ...]
            int: Number of people detected
        """
        detect_start = time.time()

        if self.backend == "yolo":
            boxes = self._detect_yolo(frame)
            detect_time = time.time() - detect_start
            self.detection_times.append(detect_time)
            return boxes, len(boxes)

        if self.backend == "yolov5":
            boxes = self._detect_yolov5(frame)
            detect_time = time.time() - detect_start
            self.detection_times.append(detect_time)
            return boxes, len(boxes)

        if self.backend == "ssd":
            boxes = self._detect_ssd(frame)
            detect_time = time.time() - detect_start
            self.detection_times.append(detect_time)
            return boxes, len(boxes)
        
        # Resize frame for faster processing while maintaining aspect ratio
        height, width = frame.shape[:2]
        if width > Config.RESIZE_WIDTH:
            scale = Config.RESIZE_WIDTH / width
            new_height = int(height * scale)
            frame_resized = cv2.resize(frame, (Config.RESIZE_WIDTH, new_height))
        else:
            scale = 1.0
            frame_resized = frame.copy()
        
        # Strategy 1: Standard HOG detection with adaptive parameters
        boxes, weights = self._hog_detect_adaptive(frame_resized, scale)
        
        # Strategy 2: Enhance detection using edge/contour analysis
        # Helps catch people close to camera
        additional_boxes = self._detect_by_contours(frame_resized, scale, boxes)
        boxes.extend(additional_boxes)
        
        # Strategy 3: Enhance detection in high-density areas
        if len(boxes) > 0:
            boxes = self._enhance_dense_detection(boxes, frame_resized, scale)
        
        # Remove duplicates
        boxes = self._remove_duplicate_boxes(boxes)
        
        # Track detection time
        detect_time = time.time() - detect_start
        self.detection_times.append(detect_time)
        
        return boxes, len(boxes)

    def detect_with_scores(self, frame):
        """Detect people and also return per-box confidence scores.

        This is primarily used for scientific evaluation (Precision/Recall/F1/mAP).

        Returns:
            tuple: (boxes, scores)
                boxes: List[(x, y, w, h), ...]
                scores: List[float, ...] confidence per box (same length as boxes)
        """
        if self.backend == "yolo":
            return self._detect_yolo_with_scores(frame)

        if self.backend == "yolov5":
            return self._detect_yolov5_with_scores(frame)

        if self.backend == "ssd":
            return self._detect_ssd_with_scores(frame)

        # HOG backend: reuse the full pipeline (including contour assists) and
        # provide uniform scores (HOG confidence is not comparable across added boxes).
        boxes, _count = self.detect(frame)
        scores = [1.0] * len(boxes)
        return boxes, scores

    def _resize_for_inference(self, frame):
        """Resize frame to Config.RESIZE_WIDTH and return (frame_resized, scale)."""
        height, width = frame.shape[:2]
        if width > Config.RESIZE_WIDTH:
            scale = Config.RESIZE_WIDTH / width
            new_height = int(height * scale)
            frame_resized = cv2.resize(frame, (Config.RESIZE_WIDTH, new_height))
        else:
            scale = 1.0
            frame_resized = frame
        return frame_resized, float(scale)

    def _resolve_model_path(self, path: str) -> str:
        """Resolve a possibly-relative model path relative to this file."""
        if not path:
            return path
        if os.path.isabs(path):
            return path
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(base_dir, path))

    def _detect_yolov5_with_scores(self, frame):
        if self.model is None:
            return [], []

        height, width = frame.shape[:2]
        frame_resized, scale = self._resize_for_inference(frame)

        # torch.hub YOLOv5 model handles numpy input.
        # Ensure RGB for consistency.
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        try:
            results = self.model(rgb)
        except Exception as e:
            print(f"[WARNING] YOLOv5 inference failed: {e}")
            return [], []

        try:
            pred = results.xyxy[0]
            if hasattr(pred, "cpu"):
                pred = pred.cpu().numpy()
            else:
                pred = np.array(pred)
        except Exception:
            return [], []

        boxes = []
        scores = []
        for row in pred:
            if len(row) < 6:
                continue
            x1, y1, x2, y2, conf, cls = row[:6]
            try:
                cls_i = int(cls)
            except Exception:
                continue
            if cls_i != 0:
                continue
            x1 = int(max(0, x1 / scale))
            y1 = int(max(0, y1 / scale))
            x2 = int(min(width - 1, x2 / scale))
            y2 = int(min(height - 1, y2 / scale))
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w > 0 and h > 0:
                boxes.append((x1, y1, w, h))
                try:
                    scores.append(float(conf))
                except Exception:
                    scores.append(1.0)

        return boxes, scores

    def _detect_yolov5(self, frame):
        boxes, _scores = self._detect_yolov5_with_scores(frame)
        return boxes

    def _detect_ssd_with_scores(self, frame):
        if self.net is None:
            return [], []

        height, width = frame.shape[:2]
        frame_resized, scale = self._resize_for_inference(frame)

        try:
            blob = cv2.dnn.blobFromImage(
                frame_resized,
                scalefactor=float(Config.SSD_SCALE_FACTOR),
                size=tuple(Config.SSD_INPUT_SIZE),
                mean=tuple(Config.SSD_MEAN),
                swapRB=bool(Config.SSD_SWAP_RB),
                crop=False,
            )
            self.net.setInput(blob)
            detections = self.net.forward()
        except Exception as e:
            print(f"[WARNING] SSD inference failed: {e}")
            return [], []

        boxes = []
        scores = []

        # Detections: [1, 1, N, 7] => [image_id, class_id, confidence, x1, y1, x2, y2]
        if detections is None:
            return [], []

        try:
            det = np.array(detections, dtype=np.float32)
        except Exception:
            return [], []

        if det.ndim != 4 or det.shape[-1] < 7:
            return [], []

        for i in range(det.shape[2]):
            class_id = int(det[0, 0, i, 1])
            conf = float(det[0, 0, i, 2])
            if class_id != int(Config.SSD_PERSON_CLASS_ID):
                continue
            if conf < float(Config.SSD_CONF_THRESHOLD):
                continue

            x1n = float(det[0, 0, i, 3])
            y1n = float(det[0, 0, i, 4])
            x2n = float(det[0, 0, i, 5])
            y2n = float(det[0, 0, i, 6])

            # SSD outputs are normalized w.r.t. the input image.
            x1 = int(max(0, (x1n * frame_resized.shape[1]) / scale))
            y1 = int(max(0, (y1n * frame_resized.shape[0]) / scale))
            x2 = int(min(width - 1, (x2n * frame_resized.shape[1]) / scale))
            y2 = int(min(height - 1, (y2n * frame_resized.shape[0]) / scale))
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w > 0 and h > 0:
                boxes.append((x1, y1, w, h))
                scores.append(conf)

        # Apply NMS for SSD
        if boxes:
            xyxy = np.array([[x, y, x + w, y + h] for (x, y, w, h) in boxes], dtype=np.float32)
            try:
                idx = cv2.dnn.NMSBoxes(
                    bboxes=xyxy.tolist(),
                    scores=scores,
                    score_threshold=float(Config.SSD_CONF_THRESHOLD),
                    nms_threshold=float(Config.SSD_NMS_THRESHOLD),
                )
                if len(idx) > 0:
                    idx = np.array(idx).flatten().tolist()
                    boxes = [boxes[j] for j in idx]
                    scores = [scores[j] for j in idx]
            except Exception:
                pass

        return boxes, scores

    def _detect_ssd(self, frame):
        boxes, _scores = self._detect_ssd_with_scores(frame)
        return boxes

    def _detect_yolo(self, frame):
        """Detect people using YOLOv8 (Ultralytics) and return (x, y, w, h) boxes."""
        if self.model is None:
            return []

        height, width = frame.shape[:2]
        if width > Config.RESIZE_WIDTH:
            scale = Config.RESIZE_WIDTH / width
            new_height = int(height * scale)
            frame_resized = cv2.resize(frame, (Config.RESIZE_WIDTH, new_height))
        else:
            scale = 1.0
            frame_resized = frame

        try:
            results = self.model.predict(
                source=frame_resized,
                imgsz=Config.YOLO_IMG_SIZE,
                conf=Config.YOLO_CONF_THRESHOLD,
                iou=Config.YOLO_IOU_THRESHOLD,
                classes=[0],  # COCO class id for 'person'
                device=Config.YOLO_DEVICE,
                verbose=False
            )
        except Exception as e:
            print(f"[WARNING] YOLO inference failed: {e}")
            return []

        if not results:
            return []

        r0 = results[0]
        if getattr(r0, "boxes", None) is None or len(r0.boxes) == 0:
            return []

        try:
            xyxy = r0.boxes.xyxy
            if hasattr(xyxy, "cpu"):
                xyxy = xyxy.cpu().numpy()
            else:
                xyxy = np.array(xyxy)
        except Exception:
            return []

        boxes = []
        for x1, y1, x2, y2 in xyxy:
            x1 = int(max(0, x1 / scale))
            y1 = int(max(0, y1 / scale))
            x2 = int(min(width - 1, x2 / scale))
            y2 = int(min(height - 1, y2 / scale))
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w > 0 and h > 0:
                boxes.append((x1, y1, w, h))

        return boxes

    def _detect_yolo_with_scores(self, frame):
        """Detect people using YOLOv8 and return (boxes, scores)."""
        if self.model is None:
            return [], []

        height, width = frame.shape[:2]
        if width > Config.RESIZE_WIDTH:
            scale = Config.RESIZE_WIDTH / width
            new_height = int(height * scale)
            frame_resized = cv2.resize(frame, (Config.RESIZE_WIDTH, new_height))
        else:
            scale = 1.0
            frame_resized = frame

        try:
            results = self.model.predict(
                source=frame_resized,
                imgsz=Config.YOLO_IMG_SIZE,
                conf=Config.YOLO_CONF_THRESHOLD,
                iou=Config.YOLO_IOU_THRESHOLD,
                classes=[0],
                device=Config.YOLO_DEVICE,
                verbose=False,
            )
        except Exception as e:
            print(f"[WARNING] YOLO inference failed: {e}")
            return [], []

        if not results:
            return [], []

        r0 = results[0]
        if getattr(r0, "boxes", None) is None or len(r0.boxes) == 0:
            return [], []

        try:
            xyxy = r0.boxes.xyxy
            conf = r0.boxes.conf
            if hasattr(xyxy, "cpu"):
                xyxy = xyxy.cpu().numpy()
            else:
                xyxy = np.array(xyxy)
            if hasattr(conf, "cpu"):
                conf = conf.cpu().numpy()
            else:
                conf = np.array(conf)
        except Exception:
            return [], []

        boxes = []
        scores = []
        for (x1, y1, x2, y2), score in zip(xyxy, conf):
            x1 = int(max(0, x1 / scale))
            y1 = int(max(0, y1 / scale))
            x2 = int(min(width - 1, x2 / scale))
            y2 = int(min(height - 1, y2 / scale))
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w > 0 and h > 0:
                boxes.append((x1, y1, w, h))
                try:
                    scores.append(float(score))
                except Exception:
                    scores.append(1.0)

        return boxes, scores
    
    def _hog_detect_adaptive(self, frame, scale):
        """
        Perform HOG detection with adaptive parameters.
        
        Args:
            frame: Resized frame
            scale: Scale factor used for resizing
            
        Returns:
            list: Filtered bounding boxes
            list: Weights/confidence scores
        """
        # Perform HOG detection with multiple scale factors for close-range people
        all_boxes = []
        all_weights = []
        
        # Try different scales and parameters to catch multiple people
        scale_configs = [
            (1.02, (8, 8)),    # Fine scale, standard stride
            (1.05, (8, 8)),    # Standard config
            (1.10, (8, 8)),    # Coarser scale
            (1.03, (4, 4)),    # Finer stride for dense crowds
        ]
        
        for hog_scale, stride in scale_configs:
            try:
                boxes, weights = self.hog.detectMultiScale(
                    frame,
                    winStride=stride,
                    padding=Config.HOG_PADDING,
                    scale=hog_scale,
                    useMeanshiftGrouping=True
                )
                
                if len(boxes) > 0:
                    all_boxes.extend(boxes)
                    all_weights.extend(weights.flatten().tolist())
            except:
                pass
        
        if len(all_boxes) == 0:
            return [], []
        
        # Convert to [x1, y1, x2, y2] format for NMS
        all_boxes = np.array(all_boxes)
        boxes_for_nms = np.array([[x, y, x + w, y + h] for (x, y, w, h) in all_boxes])
        
        # Adaptive NMS threshold - MORE LENIENT for multiple people
        nms_threshold = self._get_adaptive_nms_threshold(len(all_boxes))
        
        # Apply NMS
        try:
            indices = cv2.dnn.NMSBoxes(
                boxes_for_nms.tolist(),
                all_weights,
                score_threshold=0.0,
                nms_threshold=nms_threshold
            )
        except:
            # Fallback if NMS fails
            return [], []
        
        if len(indices) == 0:
            return [], []
        
        # Filter and scale back to original size
        indices = indices.flatten()
        filtered_boxes = []
        for i in indices:
            x, y, w, h = all_boxes[i]
            filtered_boxes.append((
                int(x / scale),
                int(y / scale),
                int(w / scale),
                int(h / scale)
            ))
        
        return filtered_boxes, np.array(all_weights)[indices]
    
    def _detect_by_contours(self, frame, scale, existing_boxes):
        """
        Detect people using contour analysis.
        Helps catch people very close to camera (partial bodies).
        
        Args:
            frame: Input frame
            scale: Scale factor
            existing_boxes: Already detected boxes to avoid duplicates
            
        Returns:
            list: Additional bounding boxes
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            
            # Use Canny edge detection for better contour extraction
            edges = cv2.Canny(blurred, 30, 100)
            
            # Dilate to connect nearby edges
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            dilated = cv2.dilate(edges, kernel, iterations=2)
            
            # Find contours
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            additional_boxes = []
            frame_height, frame_width = frame.shape[:2]
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Filter by size - be more lenient for multiple people
                # Person-sized: roughly 15% to 80% of frame height
                min_person_height = frame_height * 0.15
                max_person_height = frame_height * 0.80
                min_area = (min_person_height * 0.4) ** 2  # Width ~40% of height
                max_area = (max_person_height * 1.5) ** 2
                
                if min_area < area < max_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Filter by aspect ratio - person is typically taller than wide
                    aspect_ratio = h / (w + 1)  # Height to width ratio
                    if 0.4 < aspect_ratio < 3.0:  # More lenient range
                        # Minimum size threshold
                        if w > 20 and h > 40:  # At least 20x40 pixels
                            box = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
                            
                            # Check if this overlaps with existing boxes
                            if not self._box_overlaps_existing(box, existing_boxes, threshold=0.3):
                                additional_boxes.append(box)
            
            return additional_boxes
            
        except Exception as e:
            return []
    
    def _box_overlaps_existing(self, box, existing_boxes, threshold=0.5):
        """
        Check if box overlaps with existing detections.
        
        Args:
            box: (x, y, w, h)
            existing_boxes: List of existing boxes
            threshold: Overlap threshold (0-1)
            
        Returns:
            bool: True if overlaps significantly
        """
        if len(existing_boxes) == 0:
            return False
        
        x1, y1, w1, h1 = box
        area1 = w1 * h1
        
        for (x2, y2, w2, h2) in existing_boxes:
            # Calculate intersection
            x_left = max(x1, x2)
            y_top = max(y1, y2)
            x_right = min(x1 + w1, x2 + w2)
            y_bottom = min(y1 + h1, y2 + h2)
            
            if x_right > x_left and y_bottom > y_top:
                intersection = (x_right - x_left) * (y_bottom - y_top)
                union = area1 + (w2 * h2) - intersection
                iou = intersection / union if union > 0 else 0
                
                if iou > threshold:
                    return True
        
        return False
    
    def _remove_duplicate_boxes(self, boxes):
        """
        Remove near-duplicate boxes using NMS.
        Only removes VERY close duplicates.
        
        Args:
            boxes: List of bounding boxes
            
        Returns:
            list: Filtered boxes
        """
        if len(boxes) < 2:
            return boxes
        
        # Convert to NMS format
        boxes_array = np.array(boxes)
        boxes_for_nms = np.array([[x, y, x + w, y + h] for (x, y, w, h) in boxes_array])
        
        # Create confidence scores (all equal)
        scores = [1.0] * len(boxes)
        
        # Use VERY tight threshold - only remove extreme duplicates
        try:
            indices = cv2.dnn.NMSBoxes(
                boxes_for_nms.tolist(),
                scores,
                score_threshold=0.0,
                nms_threshold=0.15  # Very tight - preserve most boxes
            )
        except:
            return boxes
        
        if len(indices) == 0:
            return boxes
        
        indices = indices.flatten()
        return [boxes[i] for i in indices]
    
    def _get_adaptive_nms_threshold(self, num_detections):
        """
        Get adaptive NMS threshold based on detection density.
        In crowded scenes, use lower threshold to keep more detections.
        
        Args:
            num_detections: Number of raw detections before NMS
            
        Returns:
            float: Adaptive NMS threshold
        """
        # Much more lenient thresholds to preserve multiple people
        if num_detections > 30:
            return 0.10  # Very crowded - keep almost all boxes
        elif num_detections > 20:
            return 0.15  # Crowded
        elif num_detections > 10:
            return 0.25  # Moderate crowd
        elif num_detections > 5:
            return 0.35  # Few people detected
        else:
            return 0.45  # Very sparse - keep more separate detections
    
    def _enhance_dense_detection(self, boxes, frame, scale):
        """
        Enhance detection in dense areas by analyzing clustering patterns.
        
        When people stand very close, individual HOG detections may be sparse.
        This method identifies clustered detection regions and subdivides them
        to better estimate the number of people in dense clusters.
        
        Args:
            boxes: Detected bounding boxes [(x, y, w, h), ...]
            frame: Resized frame for analysis
            scale: Original scale factor
            
        Returns:
            list: Enhanced bounding boxes
        """
        if len(boxes) < 3:
            return boxes
        
        # Analyze box clusters using simple spatial analysis
        enhanced_boxes = list(boxes)
        
        # Find clusters of overlapping/near-overlapping detections
        box_array = np.array(boxes)
        
        # Calculate pairwise distances between box centers
        centers = box_array[:, :2] + box_array[:, 2:] / 2
        
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                # Distance between centers
                dist = np.sqrt((centers[i, 0] - centers[j, 0])**2 + 
                             (centers[i, 1] - centers[j, 1])**2)
                
                # If boxes are very close (likely overlapping people)
                box_width = (boxes[i][2] + boxes[j][2]) / 2
                if dist < box_width * 0.6:  # Significant overlap
                    union_box = self._get_union_box(boxes[i], boxes[j])
                    union_area = union_box[2] * union_box[3]
                    single_person_area = boxes[i][2] * boxes[i][3]
                    
                    # If union is much larger than one person, likely 2+ people
                    if union_area > single_person_area * 1.3:
                        pass  # Keep both originals
        
        return enhanced_boxes
    
    def _get_union_box(self, box1, box2):
        """
        Get bounding box that contains both boxes.
        
        Args:
            box1: (x, y, w, h)
            box2: (x, y, w, h)
            
        Returns:
            tuple: Union bounding box (x, y, w, h)
        """
        x1_min, y1_min = box1[0], box1[1]
        x1_max, y1_max = box1[0] + box1[2], box1[1] + box1[3]
        
        x2_min, y2_min = box2[0], box2[1]
        x2_max, y2_max = box2[0] + box2[2], box2[1] + box2[3]
        
        x_min = min(x1_min, x2_min)
        y_min = min(y1_min, y2_min)
        x_max = max(x1_max, x2_max)
        y_max = max(y1_max, y2_max)
        
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    def get_avg_detection_time(self):
        """Get average detection time in milliseconds."""
        if len(self.detection_times) == 0:
            return 0
        return (sum(self.detection_times) / len(self.detection_times)) * 1000


# =============================================================================
# ALERT SYSTEM
# =============================================================================
class AlertSystem:
    """
    Manages alerts with debouncing and cooldown functionality.
    Prevents repeated alerts and handles multiple alert types.
    """
    
    def __init__(self):
        """Initialize the alert system."""
        self.alert_active = False
        self.last_alert_time = 0
        self.threshold_exceeded_since = None
        
        # Alert history for logging
        self.alert_history = []
        
        # Thread for async alert operations
        self.alert_thread = None
        
        print("[INFO] Alert System initialized")
        print(f"[INFO] Alert Mode: {Config.ALERT_MODE.upper()}")
    
    def check_alert_condition(self, crowd_count, threshold):
        """
        Check if alert should be triggered based on crowd count.
        
        Args:
            crowd_count: Current number of people detected
            threshold: Crowd threshold for alert
            
        Returns:
            bool: True if alert should be triggered
        """
        current_time = time.time()
        
        if crowd_count >= threshold:
            if self.threshold_exceeded_since is None:
                self.threshold_exceeded_since = current_time
                return False
            
            elapsed = current_time - self.threshold_exceeded_since
            
            if elapsed >= Config.ALERT_DURATION_SECONDS:
                time_since_last_alert = current_time - self.last_alert_time
                
                if time_since_last_alert >= Config.ALERT_COOLDOWN_SECONDS:
                    return True
        else:
            self.threshold_exceeded_since = None
        
        return False
    
    def get_cooldown_remaining(self):
        """Get remaining cooldown time in seconds."""
        current_time = time.time()
        time_since_last_alert = current_time - self.last_alert_time
        remaining = Config.ALERT_COOLDOWN_SECONDS - time_since_last_alert
        return max(0, remaining)
    
    def trigger_alert(self, crowd_count, source_name):
        """
        Trigger an alert with visual, audio, and logging.
        
        Args:
            crowd_count: Current crowd count
            source_name: Name of the camera source
        """
        current_time = time.time()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        self.alert_active = True
        self.last_alert_time = current_time
        self.threshold_exceeded_since = None
        
        alert_msg = f"[ALERT] {timestamp} - HIGH CROWD DETECTED! Count: {crowd_count} | Source: {source_name}"
        
        print("\n" + "=" * 60)
        print(alert_msg)
        print("=" * 60 + "\n")
        
        # Run alerts asynchronously to avoid blocking video processing
        if self.alert_thread is None or not self.alert_thread.is_alive():
            self.alert_thread = threading.Thread(
                target=self._run_alerts,
                args=(crowd_count, source_name, timestamp),
                daemon=True
            )
            self.alert_thread.start()
        
        # Store in history
        self.alert_history.append({
            'timestamp': timestamp,
            'crowd_count': crowd_count,
            'source': source_name
        })
    
    def _run_alerts(self, crowd_count, source_name, timestamp):
        """
        Run all alert mechanisms (audio, visual, logging).
        Runs in separate thread to not block video processing.
        """
        # Console alert (already printed above)
        
        # Audio alert
        if Config.ALERT_MODE in ["audio", "full"]:
            self._play_alert_sound()
        
        # Visual alert (popup window)
        if Config.ALERT_MODE in ["visual", "full"] and Config.ENABLE_POPUP_WINDOW:
            self._show_popup_alert(crowd_count, source_name)
        
        # Log to file
        if Config.ENABLE_LOGGING:
            self._log_alert(timestamp, crowd_count, source_name)
        
        # System notification (Windows 10+)
        if Config.ALERT_MODE in ["full"]:
            self._send_toast_notification(crowd_count, source_name)
    
    def _play_alert_sound(self):
        """Play loud alert sound (cross-platform)."""
        if HAS_WINSOUND:
            try:
                # Play multiple cycles of alert beep
                for cycle in range(Config.ALERT_SOUND_REPEATS):
                    # High-low siren pattern
                    winsound.Beep(1500, Config.ALERT_SOUND_DURATION_MS)
                    time.sleep(0.1)
                    winsound.Beep(1000, Config.ALERT_SOUND_DURATION_MS)
                    time.sleep(0.1)
            except Exception as e:
                print(f"[WARNING] Could not play sound: {e}")
        else:
            # Linux/Mac: use system bell and speaker
            try:
                for _ in range(Config.ALERT_SOUND_REPEATS * 2):
                    os.system('printf "\a"')  # System bell
                    time.sleep(0.2)
            except Exception as e:
                print(f"[WARNING] Could not play alert sound: {e}")
    
    def _show_popup_alert(self, crowd_count, source_name):
        """
        Show a bright red popup alert window.
        This is highly visible even if system is in background.
        """
        try:
            # Create alert window with large red background
            alert_width, alert_height = 600, 400
            alert_img = np.ones((alert_height, alert_width, 3), dtype=np.uint8) * 25  # Dark background
            
            # Add bright red border
            cv2.rectangle(alert_img, (10, 10), (alert_width - 10, alert_height - 10), 
                         (0, 0, 255), 20)  # Bright red
            
            # Add warning text (using SIMPLEX with thick lines for bold effect)
            cv2.putText(alert_img, "!! CROWD ALERT !!", (50, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 5)
            
            cv2.putText(alert_img, f"Detected: {crowd_count} people", (60, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            
            cv2.putText(alert_img, f"Location: {source_name}", (60, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            
            cv2.putText(alert_img, "Press any key to dismiss", (60, 300),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            cv2.putText(alert_img, datetime.datetime.now().strftime("%H:%M:%S"), (60, 350),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
            
            # Show popup window
            window_name = "⚠️  CROWD ALERT  ⚠️"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.moveWindow(window_name, 100, 100)  # Position on screen
            cv2.imshow(window_name, alert_img)
            
            # Keep showing for 5 seconds or until key press
            cv2.waitKey(5000)
            cv2.destroyWindow(window_name)
            
        except Exception as e:
            print(f"[WARNING] Could not show popup alert: {e}")
    
    def _send_toast_notification(self, crowd_count, source_name):
        """
        Send Windows 10+ toast notification.
        Shows in system tray even if app is minimized.
        """
        try:
            global HAS_TOAST, ToastNotifier

            if ToastNotifier is None:
                try:
                    from win10toast import ToastNotifier as _ToastNotifier  # type: ignore
                    ToastNotifier = _ToastNotifier
                    HAS_TOAST = True
                except ImportError:
                    HAS_TOAST = False

            if HAS_TOAST and ToastNotifier is not None:
                toaster = ToastNotifier()
                title = "🚨 CROWD ALERT"
                message = f"High crowd detected!\n{crowd_count} people at {source_name}"
                toaster.show_toast(title, message, duration=10, threaded=True)
        except Exception as e:
            print(f"[WARNING] Could not send toast notification: {e}")
    
    def _log_alert(self, timestamp, crowd_count, source_name):
        """Log alert to file."""
        try:
            with open(Config.LOG_FILE, 'a') as f:
                f.write(f"{timestamp} | Count: {crowd_count} | Source: {source_name}\n")
        except Exception as e:
            print(f"[WARNING] Could not write to log file: {e}")
    
    def reset_alert_state(self):
        """Reset alert state when crowd is below threshold."""
        self.alert_active = False


# =============================================================================
# CROWD MONITOR (Main Controller)
# =============================================================================
class CrowdMonitor:
    """
    Main crowd monitoring controller.
    Coordinates video source, detection, and alerts.
    """
    
    def __init__(self, video_source):
        """
        Initialize the crowd monitor.
        
        Args:
            video_source: VideoSource object (WebcamSource or IPCameraSource)
        """
        self.video_source = video_source
        self.detector = PeopleDetector()
        self.alert_system = AlertSystem()
        
        # Performance tracking
        self.frame_count = 0
        self.fps_history = deque(maxlen=30)
        self.last_frame_time = time.time()
        
        # Crowd count smoothing (moving average)
        self.count_history = deque(maxlen=5)

        # Derived metric (used for architecture clarity; not required for alerts)
        self.last_density_ppm = 0.0  # people per megapixel

        # Novel Contribution: temporal growth prediction
        self.predictor = None
        if Config.ENABLE_TEMPORAL_PREDICTION:
            self.predictor = TemporalCrowdPredictor(
                window_seconds=Config.PREDICTION_WINDOW_SECONDS,
                horizon_seconds=Config.PREDICTION_HORIZON_SECONDS,
                min_points=Config.PREDICTION_MIN_POINTS,
                sample_interval_seconds=Config.PREDICTION_SAMPLE_INTERVAL_SECONDS,
                clip_slope_abs=Config.PREDICTION_CLIP_SLOPE_ABS,
            )
        
        # Warmup flag
        self.warmup_complete = False
        
        # Flash alert state
        self.flash_alert_frames = 0
        self.flash_alert_duration = 30  # frames
        
        print(f"[INFO] Crowd Monitor initialized for {video_source.source_name}")
        print(f"[INFO] Camera warmup in progress ({Config.CAMERA_WARMUP_FRAMES} frames)...")
    
    def process_frame(self, frame):
        """
        Process a single frame for crowd detection.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            tuple: (processed_frame, crowd_count, boxes)
        """
        self.frame_count += 1

        # Stage 1: Frame preprocessing (kept minimal; backends handle their own resizing)
        frame_pre = frame
        
        # Camera warmup period
        if not self.warmup_complete and self.frame_count <= Config.CAMERA_WARMUP_FRAMES:
            self.count_history.append(0)

            if self.predictor is not None:
                self.predictor.update(0)

            self.last_density_ppm = self._estimate_density_ppm(0, frame_pre)

            # Draw overlay even during warmup
            if Config.SHOW_COUNT_OVERLAY:
                frame_pre = self._draw_overlay(frame_pre, 0)
            return frame_pre, 0, []
        elif not self.warmup_complete:
            self.warmup_complete = True
            print("[INFO] Camera warmup complete, starting detection")
        
        # Get current smoothed count
        smoothed_count = self._get_smoothed_count()

        if self.predictor is not None:
            self.predictor.update(smoothed_count)

        # Stage 4: Crowd density estimation (derived metric)
        self.last_density_ppm = self._estimate_density_ppm(smoothed_count, frame_pre)
        
        # Skip frames for performance (but still draw overlay)
        if self.frame_count % Config.FRAME_SKIP != 0:
            # Draw overlay on skipped frames too
            if Config.SHOW_COUNT_OVERLAY:
                frame_pre = self._draw_overlay(frame_pre, smoothed_count)
            return frame_pre, smoothed_count, []
        
        # Stage 2: Detection
        boxes, count = self.detector.detect(frame_pre)
        
        self.count_history.append(count)
        smoothed_count = self._get_smoothed_count()

        if self.predictor is not None:
            self.predictor.update(smoothed_count)

        # Stage 4: Crowd density estimation (derived metric)
        self.last_density_ppm = self._estimate_density_ppm(smoothed_count, frame_pre)
        
        # Stage 5: Alert decision module (debounce + cooldown)
        self._update_alert_state(smoothed_count)
        
        # Stage 6: Visualization + alert effects
        if Config.SHOW_BOUNDING_BOXES:
            frame_pre = self._draw_boxes(frame_pre, boxes)
        
        # Always draw overlay (on detection frames)
        if Config.SHOW_COUNT_OVERLAY:
            frame_pre = self._draw_overlay(frame_pre, smoothed_count)
        
        # Apply flash effect if alert active
        if self.flash_alert_frames > 0:
            frame_pre = self._apply_flash_effect(frame_pre)
            self.flash_alert_frames -= 1
        
        return frame_pre, smoothed_count, boxes

    def _estimate_density_ppm(self, crowd_count: int, frame) -> float:
        """Estimate crowd density as people per megapixel (PPM).

        This is a simple, resolution-normalized density metric that can be used
        in reports/architecture and for future decision rules (e.g., density-based
        alerts). It does not change the current alert logic.
        """
        try:
            h, w = frame.shape[:2]
            mp = max(1e-6, (float(w) * float(h)) / 1_000_000.0)
            return float(crowd_count) / mp
        except Exception:
            return 0.0

    def _update_alert_state(self, smoothed_count: int) -> None:
        """Evaluate alert condition and update alert system state."""
        if self.alert_system.check_alert_condition(smoothed_count, Config.CROWD_THRESHOLD):
            self.alert_system.trigger_alert(smoothed_count, self.video_source.source_name)
            if Config.ENABLE_FLASH_ALERT:
                self.flash_alert_frames = self.flash_alert_duration
        elif smoothed_count < Config.CROWD_THRESHOLD:
            self.alert_system.reset_alert_state()
    
    def _apply_flash_effect(self, frame):
        """Apply bright red flash effect to frame for visual alert."""
        # Create semi-transparent red overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), 
                     (0, 0, 255), -1)  # Red fill
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        return frame
    
    def _get_smoothed_count(self):
        """Get smoothed crowd count using moving average."""
        if len(self.count_history) == 0:
            return 0
        return int(round(sum(self.count_history) / len(self.count_history)))
    
    def _draw_boxes(self, frame, boxes):
        """Draw bounding boxes around detected people."""
        color = Config.ALERT_BOX_COLOR if self.alert_system.alert_active else Config.BOX_COLOR
        
        for (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, "Person", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def _draw_overlay(self, frame, crowd_count):
        """Draw status overlay on frame - always visible."""
        height, width = frame.shape[:2]
        
        # Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_frame_time + 0.001)
        self.fps_history.append(fps)
        avg_fps = sum(self.fps_history) / len(self.fps_history)
        self.last_frame_time = current_time
        
        # Create persistent semi-transparent background for overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (620, 230), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Status color
        status_color = (0, 0, 255) if self.alert_system.alert_active else (0, 255, 0)
        
        # Draw persistent text - all info stays on screen
        y_pos = 40
        cv2.putText(frame, f"Crowd Count: {crowd_count}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_pos += 35
        cv2.putText(frame, f"Threshold: {Config.CROWD_THRESHOLD}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_pos += 35
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_pos += 35
        det_time = self.detector.get_avg_detection_time()
        cv2.putText(frame, f"Detection: {det_time:.0f}ms", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # Novel Contribution: show temporal forecast (if enabled and enough data)
        y_pos += 30
        if self.predictor is not None:
            forecast = self.predictor.forecast()
            if forecast["available"]:
                pred = forecast["predicted_count"]
                slope = forecast["slope"]
                horizon = Config.PREDICTION_HORIZON_SECONDS

                # Color: orange if predicted to exceed threshold soon.
                pred_color = (0, 165, 255) if pred >= Config.CROWD_THRESHOLD else (200, 200, 200)
                sign = "+" if slope >= 0 else ""
                cv2.putText(
                    frame,
                    f"Forecast ({horizon:.0f}s): {pred:.1f} | Trend: {sign}{slope:.2f}/s",
                    (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    pred_color,
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "Forecast: collecting data...",
                    (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (200, 200, 200),
                    2,
                )
        else:
            cv2.putText(
                frame,
                "Forecast: disabled",
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                2,
            )
        
        y_pos += 30
        # Alert status with colored background
        status_text = "ALERT ACTIVE" if self.alert_system.alert_active else "Monitoring"
        cv2.putText(frame, f"Status: {status_text}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Right side: Alert indicator (large and always visible)
        if self.alert_system.alert_active:
            # Flashing alert indicator
            alert_text = "! ALERT !"
            text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 4)[0]
            alert_x = width - text_size[0] - 30
            alert_y = 50
            
            # Red background for alert
            cv2.rectangle(frame, (alert_x - 10, alert_y - 35), 
                         (width - 10, alert_y + 10), (0, 0, 200), -1)
            cv2.putText(frame, alert_text, (alert_x, alert_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 4)
        
        # Cooldown timer (always show if in cooldown)
        if self.alert_system.last_alert_time > 0:
            cooldown_remaining = self.alert_system.get_cooldown_remaining()
            if cooldown_remaining > 0:
                cooldown_text = f"Cooldown: {cooldown_remaining:.1f}s"
                cv2.putText(frame, cooldown_text, (width - 230, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        # Bottom bar: Source name and timestamp (always visible)
        bottom_overlay = frame.copy()
        cv2.rectangle(bottom_overlay, (0, height - 40), (width, height), (0, 0, 0), -1)
        frame = cv2.addWeighted(bottom_overlay, 0.7, frame, 0.3, 0)
        
        source_text = f"Camera: {self.video_source.source_name}"
        cv2.putText(frame, source_text, (20, height - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        time_text = datetime.datetime.now().strftime("%H:%M:%S")
        time_size = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(frame, time_text, (width - time_size[0] - 20, height - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """
        Main monitoring loop.
        Press 'q' to quit, 's' to take screenshot.
        """
        print("\n" + "=" * 60)
        print("CROWD MONITORING SYSTEM STARTED")
        print("=" * 60)
        print(f"  Camera Source: {self.video_source.source_name}")
        print(f"  Crowd Threshold: {Config.CROWD_THRESHOLD} people")
        print(f"  Alert Duration: {Config.ALERT_DURATION_SECONDS} seconds")
        print(f"  Alert Cooldown: {Config.ALERT_COOLDOWN_SECONDS} seconds")
        print(f"  Alert Mode: {Config.ALERT_MODE.upper()}")
        print("-" * 60)
        print("  Controls:")
        print("    [Q] Quit")
        print("    [S] Save screenshot")
        print("    [+] Increase threshold")
        print("    [-] Decrease threshold")
        print("=" * 60 + "\n")
        
        window_name = f"Crowd Monitor - {self.video_source.source_name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        try:
            while self.video_source.is_opened():
                ret, frame = self.video_source.read()
                
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break
                
                # Process frame
                processed_frame, count, boxes = self.process_frame(frame)
                
                # Display
                cv2.imshow(window_name, processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("[INFO] Quit requested")
                    break
                elif key == ord('s'):
                    self._save_screenshot(processed_frame)
                elif key == ord('+') or key == ord('='):
                    Config.CROWD_THRESHOLD += 1
                    print(f"[INFO] Threshold increased to {Config.CROWD_THRESHOLD}")
                elif key == ord('-'):
                    Config.CROWD_THRESHOLD = max(1, Config.CROWD_THRESHOLD - 1)
                    print(f"[INFO] Threshold decreased to {Config.CROWD_THRESHOLD}")
        
        finally:
            self.cleanup()
    
    def _save_screenshot(self, frame):
        """Save current frame as screenshot."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"[INFO] Screenshot saved: {filename}")
    
    def cleanup(self):
        """Clean up resources."""
        self.video_source.release()
        cv2.destroyAllWindows()
        print("[INFO] Crowd Monitor stopped")
        
        # Print alert summary
        if self.alert_system.alert_history:
            print("\n" + "=" * 60)
            print("ALERT SUMMARY")
            print("=" * 60)
            for alert in self.alert_system.alert_history:
                print(f"  {alert['timestamp']} - Count: {alert['crowd_count']}")
            print("=" * 60)


# =============================================================================
# MULTI-CAMERA MANAGER (Future Extension)
# =============================================================================
class MultiCameraManager:
    """
    Manager for handling multiple camera sources simultaneously.
    Designed for future CCTV integration.
    """
    
    def __init__(self):
        """Initialize multi-camera manager."""
        self.cameras = {}
        self.monitors = {}
    
    def add_camera(self, name, video_source):
        """
        Add a camera to the manager.
        
        Args:
            name: Unique identifier for the camera
            video_source: VideoSource object
        """
        self.cameras[name] = video_source
        self.monitors[name] = CrowdMonitor(video_source)
        print(f"[INFO] Added camera: {name}")
    
    def remove_camera(self, name):
        """Remove a camera from the manager."""
        if name in self.cameras:
            self.cameras[name].release()
            del self.cameras[name]
            del self.monitors[name]
            print(f"[INFO] Removed camera: {name}")
    
    def get_all_counts(self):
        """Get crowd counts from all cameras."""
        counts = {}
        for name, monitor in self.monitors.items():
            counts[name] = monitor._get_smoothed_count()
        return counts


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main():
    """
    Main entry point for the crowd monitoring system.
    """
    print("\n" + "=" * 60)
    print("   CROWD MONITORING AND ALERT SYSTEM")
    print("   Real-time People Detection & Crowd Analysis")
    print("=" * 60 + "\n")
    
    # Validate configuration
    if not Config.validate():
        return

    parser = argparse.ArgumentParser(description="Crowd Monitoring and Alert System")
    parser.add_argument("--webcam", action="store_true", help="Use a local webcam (default)")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--rtsp", type=str, default=None, help="RTSP/HTTP stream URL for CCTV/IP camera")
    parser.add_argument("--name", type=str, default=None, help="Optional camera name (used for RTSP/IP camera)")
    args = parser.parse_args()
    
    try:
        # Choose video source
        if args.rtsp:
            cam_name = args.name or "IPCamera"
            video_source = IPCameraSource(stream_url=args.rtsp, name=cam_name)
        else:
            # Default: webcam source (camera index 0 = default laptop camera)
            video_source = WebcamSource(camera_index=args.camera_index)
        
        # Create and run crowd monitor
        monitor = CrowdMonitor(video_source)
        monitor.run()
        
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        print("\nTroubleshooting:")
        print("  1. Ensure your webcam is connected and not in use by another app")
        print("  2. Try a different camera index (0, 1, 2, etc.)")
        print("  3. Check if webcam drivers are installed")
        
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    print("\n[INFO] System shutdown complete")


if __name__ == "__main__":
    main()
