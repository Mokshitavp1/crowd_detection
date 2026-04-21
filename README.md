# Crowd Monitoring and Alert System

A real-time crowd detection and alert system using computer vision to help prevent crowd-related incidents such as stampedes.

## Overview

This system uses a laptop's built-in webcam to monitor crowd density in real-time. When the number of detected people exceeds a configurable threshold for a sustained duration, the system triggers visual, audio, and logged alerts.

## Features

- **Real-time People Detection (ML)**: Uses YOLOv8 person detection (pretrained), with HOG+SVM fallback
- **Configurable Thresholds**: Set crowd limits and alert durations
- **Smart Alert System**: Debouncing and cooldown to prevent alert fatigue
- **Visual Feedback**: Live bounding boxes and crowd count overlay
- **Alert Logging**: Timestamps and counts saved to log file
- **Scalable Architecture**: Designed for easy extension to CCTV/IP cameras
- **Novel Contribution – Temporal Crowd Growth Prediction**: Estimates short-term trend (people/sec) and forecasts crowd count a few seconds ahead

## Requirements

### System Requirements
- Python 3.7 or higher (for the YOLO/ML backend, a commonly-supported Python like 3.10–3.12 is recommended)
- Webcam (built-in or USB)
- Windows OS (for sound alerts; can be modified for other OS)

### Python Dependencies
```
opencv-python
numpy
ultralytics
```

## Installation

1. **Install Python dependencies** (no virtual environment needed):

```powershell
pip install -r requirements.txt
```

2. **Clone or copy the files** to your project directory.

## Usage

### Basic Usage

Run the main script:

```powershell
python crowd_monitor.py
```

### CCTV / IP Camera (RTSP/HTTP)

Run with an RTSP stream URL:

```powershell
python crowd_monitor.py --rtsp "rtsp://username:password@192.168.1.100:554/stream" --name "Entrance-Cam-1"
```

Webcam still works (default), or specify an index:

```powershell
python crowd_monitor.py --camera-index 0
```

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `S` | Save screenshot |
| `+` | Increase crowd threshold |
| `-` | Decrease crowd threshold |

### Configuration

Edit the `Config` class in `crowd_monitor.py` to customize:

```python
class Config:
    CROWD_THRESHOLD = 5           # People count to trigger alert
    ALERT_DURATION_SECONDS = 3    # How long threshold must be exceeded
    ALERT_COOLDOWN_SECONDS = 10   # Minimum time between alerts
    FRAME_SKIP = 2                # Process every Nth frame
    RESIZE_WIDTH = 640            # Frame resize for performance

    # Novel contribution: temporal crowd growth prediction
    ENABLE_TEMPORAL_PREDICTION = True
    PREDICTION_WINDOW_SECONDS = 12.0   # history window for trend fitting
    PREDICTION_HORIZON_SECONDS = 5.0   # forecast horizon shown on overlay
```

## Novel Contribution: Adaptive Monitoring with Temporal Crowd Growth Prediction

Beyond “detect & count”, the app now performs a lightweight **temporal trend fit** over recent crowd counts to estimate:

- **Trend**: crowd growth rate in people/second
- **Forecast**: expected crowd count at `now + PREDICTION_HORIZON_SECONDS`

This is intentionally simple (no extra ML dependencies) so it works with either backend (YOLO or HOG). The forecast is displayed in the live overlay as:

- `Forecast (5s): X.Y` (predicted crowd size)
- `Trend: +0.12/s` (positive means growing)

If the forecast is predicted to exceed the configured threshold soon, the overlay line is highlighted (orange).

### Why this helps

- Adds **early warning** for fast-growing crowds even before the static threshold condition is met.
- Helps operators distinguish between a stable crowd vs. a rapidly increasing one.

### Other “novel contribution” options (future work)

- **YOLO + density estimation** (e.g., crowd density heatmap / head-density regression)
- **Hybrid approach** (detections + density model for extreme occlusion)

## How It Works

## System Architecture

### High-level pipeline

Example pipeline (end-to-end):

```
Video Stream
    ↓
Frame Preprocessing
    ↓
YOLOv8 Detection
    ↓
Person Counting
    ↓
Crowd Density Estimation
    ↓
Alert Decision Module
    ↓
Alert System
```

In this repo, the pipeline is implemented in a backend-agnostic way (YOLOv8 is one option; you can also switch to HOG/YOLOv5/SSD), but the stage ordering remains the same.

### Architecture diagram

```mermaid
flowchart TD
  VS[Video Stream\nWebcam / RTSP / IP Camera] --> FP[Frame Preprocessing\n(minimal; per-backend resizing)]
  FP --> DET[Detection Backend\nHOG+SVM | YOLOv5 | YOLOv8 | SSD]
  DET --> PC[Person Counting\ncount = #boxes]
  PC --> SM[Count Smoothing\nMoving Average]
  SM --> DEN[Crowd Density Estimation\npeople per megapixel]
  DEN --> ADM[Alert Decision Module\nthreshold + debounce + cooldown]
  ADM --> AS[Alert System\nconsole + audio + popup + logging]
  SM --> TP[Temporal Predictor (optional)\ntrend + short-horizon forecast]
  DET --> UI[Overlay / Visualization]
  TP --> UI
  ADM --> UI
```

### Code mapping (modules)

- **Video Stream**: `VideoSource` (`WebcamSource`, `IPCameraSource`)
- **Frame processing pipeline**: `CrowdMonitor.process_frame()`
- **Detection**: `PeopleDetector` (backend selected by `Config.DETECTOR_BACKEND`)
- **Person Counting + Smoothing**: `count_history` moving average in `CrowdMonitor`
- **Crowd Density Estimation**: `CrowdMonitor._estimate_density_ppm()`
- **Alert Decision + Cooldown**: `AlertSystem.check_alert_condition()`
- **Alert System outputs**: `AlertSystem.trigger_alert()` (audio/visual/log)
- **Temporal prediction (novel contribution)**: `TemporalCrowdPredictor`

## Real-world Scenario Testing

Test the system in real-world environments such as:

- railway stations
- events
- classrooms
- campus

### Example experiment

Run the monitor for a fixed duration per location (e.g., 10–15 minutes), keeping the same configuration (threshold, cooldown, detector backend). Record:

- **Avg Crowd**: average of the displayed crowd count over the run
- **Alerts Triggered**: number of alerts fired during the run

Example results table:

| Location | Avg Crowd | Alerts Triggered |
|---|---:|---:|
| Mall Entrance | 8 | 2 |
| Campus Gate | 5 | 1 |
| Bus Station | 15 | 5 |

## Performance Metrics (Scientific Evaluation)

This repo includes a repeatable evaluation script that computes standard metrics for:

**Detection metrics**
- Precision, Recall, F1-score
- mAP@0.5 (Mean Average Precision at IoU=0.5; single class: `person`, requires GT bounding boxes)

**Counting metrics**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)

**System metrics**
- FPS (frames per second, based on average per-frame runtime)
- Latency (ms per frame, averaged)

### 1) Prepare a labeled evaluation set

Create a dataset with images + YOLO-format labels:

```
dataset/
    images/
        frame_0001.jpg
        frame_0002.jpg
    labels/
        frame_0001.txt
        frame_0002.txt
```

Each label file uses YOLO format (one box per line):

```
<class> <x_center> <y_center> <w> <h>
```

All coordinates are normalized to 0..1. This evaluation script uses **class 0** as `person`.

If you are using a **crowd counting** dataset with **point annotations** (e.g., ShanghaiTech), true mAP cannot be computed (no GT boxes). The evaluator still computes:
- MAE/RMSE (counting)
- FPS/latency (system)
- A clearly-labeled proxy AP using **point-in-predicted-box** matching

## Improving Accuracy on Dense Crowds (ShanghaiTech)

If your goal is **accurate counting in dense crowds**, full-body person detection (YOLO person class) will undercount heavily. Two practical paths:

### Option 1 (Recommended): Fine-tune YOLO for head detection

Convert ShanghaiTech point annotations into YOLO head boxes (pseudo-labels), then fine-tune YOLO:

```powershell
python convert_shanghaitech_to_yolo.py --input-root "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech" --part A --out-dir datasets/shanghaitech_head_yolo_A
python train_yolo.py --data datasets/shanghaitech_head_yolo_A/data.yaml --epochs 50
```

Then set `Config.YOLO_MODEL` to your trained weights (e.g., `runs/crowd_yolo_finetune/weights/best.pt`) and re-run evaluation.

### Option 2 (Quick win): Count calibration (affine fit)

If the detector systematically undercounts, you can fit a simple mapping `count' = a*count + b` on a calibration split and evaluate on a test split:

```powershell
python evaluate_metrics.py --dataset shanghaitech \
    --images ".../part_A/test_data/images" --labels ".../part_A/test_data/ground-truth" \
    --count-calib-images ".../part_A/train_data/images" --count-calib-labels ".../part_A/train_data/ground-truth" \
    --methods yolo proposed --limit 50
```

This does **not** change detection metrics; it only improves MAE/RMSE by correcting systematic bias.

### 2) Run evaluation

Run the evaluator to compare methods:

```powershell
python evaluate_metrics.py --images dataset/images --labels dataset/labels --methods hog yolo proposed
```

ShanghaiTech example (point annotations; uses AP(point) proxy):

```powershell
python evaluate_metrics.py --dataset shanghaitech --images "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech/part_A/test_data/images" --labels "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech/part_A/test_data/ground-truth" --methods hog yolo proposed --limit 50 --markdown-out metrics_table.md
```

Optional:

```powershell
python evaluate_metrics.py --images dataset/images --labels dataset/labels --methods hog yolo proposed --iou 0.5 --limit 200 --markdown-out metrics_table.md
```

### 3) Example output table

The script prints a markdown table like:

| Method | Precision | Recall | F1 | mAP@0.5 | MAE | RMSE | FPS | Latency(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG+SVM | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) |
| YOLOv8 | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) |
| Proposed (YOLOv8 + Temporal) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) | (computed) |

This avoids hard-coding results; you can paste the actual numbers from your environment/dataset into reports.

## Comparative analysis of crowd detection algorithms

This project supports (or can optionally support) multiple detection backends so you can compare them using the **same evaluation script** and metrics (Precision/Recall/F1, MAE/RMSE, FPS/latency).

### Algorithms compared

| Algorithm | How it works (short) | Strengths | Limitations in dense crowds |
|---|---|---|---|
| **HOG + SVM** | Hand-crafted HOG features + linear SVM sliding window | CPU-only, no ML setup, predictable runtime | Struggles with occlusion + scale variation; tends to miss small/overlapped people |
| **YOLOv5** | One-stage CNN detector (anchor-based) | Good speed/accuracy tradeoff; widely used baseline | Still undercounts heavily on head-point datasets unless fine-tuned for heads |
| **YOLOv8** | One-stage CNN detector (anchor-free in Ultralytics) | Strong default accuracy; easy to run with `ultralytics` | Full-body person class undercounts in dense head-occluded scenes |
| **SSD (MobileNet-SSD)** | Lightweight single-shot detector (OpenCV DNN) | Fast on CPU; simple deployment with model files | Lower accuracy than modern YOLO variants; more sensitive to scale/occlusion |

### How to run a fair comparison (same dataset, same metrics)

Use `evaluate_metrics.py` and include the methods you want:

```powershell
python evaluate_metrics.py --dataset shanghaitech \
    --images "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech/part_A/test_data/images" \
    --labels "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech/part_A/test_data/ground-truth" \
    --count-calib-images "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech/part_A/train_data/images" \
    --count-calib-labels "C:/Users/vpmok/Downloads/archive (1)/ShanghaiTech/part_A/train_data/ground-truth" \
    --methods hog yolov5 yolov8 ssd proposed \
    --warmup 2 \
    --markdown-out metrics_table_comparison_partA.md
```

Notes:
- On ShanghaiTech, the evaluator prints **AP(point)** (a proxy) instead of true mAP, because the ground truth is **points** rather than boxes.
- If a backend can’t be initialized (missing dependency or missing model files), that method will be skipped with an error message.

### Backend setup notes

**YOLOv8**
- Works out-of-the-box if `ultralytics` is installed and `yolov8n.pt` is present.

**YOLOv5**
- Implemented via `torch.hub.load('ultralytics/yolov5', ...)`.
- First use may download code/weights depending on your environment.

**SSD (MobileNet-SSD via OpenCV DNN)**
- Requires local model files:
    - `models/deploy.prototxt`
    - `models/mobilenet_iter_73000.caffemodel`
- If you don’t have these files, download them into `models/`:

```powershell
python download_ssd_models.py
```
- Configure paths in the `Config` section of `crowd_monitor.py`:
    - `SSD_PROTO_TXT`, `SSD_MODEL`

### Detection Logic (YOLOv8 backend)

1. **Frame Capture**: Video frames are captured from the webcam at 30 FPS
2. **Preprocessing**: Frames are resized for faster processing
3. **YOLO Inference**: A pretrained YOLOv8 model detects people in the frame
4. **Postprocessing**: Built-in NMS filters overlapping boxes
6. **Count Smoothing**: Moving average reduces flickering in count
7. **Alert Logic**: Sustained threshold violation triggers alerts

### Switching detector backends

In `crowd_monitor.py`, set:

```python
class Config:
    DETECTOR_BACKEND = "yolo"  # or "hog"
```

YOLO is recommended for accuracy. HOG is a CPU-only fallback if you can’t install ML deps.

### HOG + SVM (fallback) explained

The HOG detector works by:
- Dividing the image into small cells
- Computing gradient orientations in each cell
- Creating a histogram of gradients
- The SVM classifier was trained on thousands of human images

This approach is lightweight, runs on CPU, and doesn't require GPU or complex setup.

## Stampede Prevention

### How This System Helps

1. **Early Warning**: Detects crowd buildup before dangerous densities
2. **Continuous Monitoring**: 24/7 automated surveillance
3. **Quick Response**: Immediate alerts allow for proactive crowd management
4. **Data Logging**: Historical data helps identify patterns and high-risk times

### Best Practices

- Set appropriate thresholds based on venue capacity
- Position cameras at entry points, exits, and congregation areas
- Integrate with existing PA systems for crowd dispersal announcements
- Use multiple cameras for comprehensive coverage

## Extending to CCTV/IP Cameras

The system is designed for easy extension. To add an IP camera:

```python
# Instead of WebcamSource, use:
video_source = IPCameraSource(
    stream_url="rtsp://username:password@192.168.1.100:554/stream",
    name="Entrance-Camera-1"
)

monitor = CrowdMonitor(video_source)
monitor.run()
```

### RTSP Stream Examples

```python
# Generic RTSP
"rtsp://192.168.1.100:554/stream"

# With authentication
"rtsp://admin:password@192.168.1.100:554/h264"

# Hikvision cameras
"rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101"

# Dahua cameras
"rtsp://admin:password@192.168.1.100:554/cam/realmonitor?channel=1&subtype=0"
```

### Multi-Camera Setup

```python
from crowd_monitor import MultiCameraManager, WebcamSource, IPCameraSource

manager = MultiCameraManager()

# Add multiple cameras
manager.add_camera("entrance", WebcamSource(0))
manager.add_camera("exit", IPCameraSource("rtsp://...", "Exit-Cam"))
manager.add_camera("lobby", IPCameraSource("rtsp://...", "Lobby-Cam"))

# Get counts from all cameras
counts = manager.get_all_counts()
```

## Troubleshooting

### Camera Not Opening
- Check if webcam is in use by another application
- Try different camera index (0, 1, 2)
- Update webcam drivers

### Poor Detection Accuracy
- Ensure good lighting conditions
- Adjust `HOG_SCALE` for different distances
- Lower `NMS_THRESHOLD` if people overlap

### Low Frame Rate
- Increase `FRAME_SKIP` value
- Reduce `RESIZE_WIDTH`
- Close other resource-intensive applications

### No Sound on Alert
- Windows: Ensure speakers are enabled
- Linux/Mac: Modify alert code to use appropriate sound library

## Performance Tuning

| Parameter | Effect |
|-----------|--------|
| `FRAME_SKIP` | Higher = faster but less responsive |
| `RESIZE_WIDTH` | Lower = faster but less accurate |
| `HOG_SCALE` | Higher = faster but may miss detections |
| `HOG_WIN_STRIDE` | Larger = faster but less precise |

## File Structure

```
crowd_detection/
├── crowd_monitor.py    # Main application code
├── README.md           # This documentation
└── crowd_alerts.log    # Alert log (created at runtime)
```

## Limitations

- Accuracy depends on camera angle, lighting, occlusions, and crowd density
- Performance depends on lighting and camera quality

## Improving Accuracy (Training / Fine-tuning)

If you want the system to be **accurate for your specific camera views**, fine-tune YOLO on your own labeled images.

1. Collect frames from your camera(s) in the real environment.
2. Label bounding boxes for the `person` class using a labeling tool.
3. Export as **YOLO format** and create a `data.yaml`.
4. Run:

```powershell
python train_yolo.py --data C:/path/to/data.yaml --epochs 50
```

5. Point the app to your trained weights:

```python
class Config:
    YOLO_MODEL = "runs/crowd_yolo_finetune/weights/best.pt"
```
- May have reduced accuracy in very dense crowds (occlusion)
- False positives possible with human-like shapes

## Future Enhancements

- [ ] Deep learning detector integration (YOLO, SSD)
- [ ] Density heatmap visualization
- [ ] Web dashboard for remote monitoring
- [ ] Mobile push notifications
- [ ] Database storage for analytics
- [ ] Multi-camera stitching

## License

This project is provided for educational and safety purposes.

---

**Safety Note**: This system is a supplementary tool and should not replace proper crowd management protocols, trained personnel, and physical safety measures.
#   c r o w d _ d e t e c t i o n  
 