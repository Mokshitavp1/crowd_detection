"""Download MobileNet-SSD (Caffe) model files for OpenCV DNN backend.

This project optionally supports an SSD person detector via OpenCV DNN.
The detector expects these files:
  - models/MobileNetSSD_deploy.prototxt
  - models/MobileNetSSD_deploy.caffemodel

This script downloads them into the local `models/` folder.

Usage:
  python download_ssd_models.py
  python download_ssd_models.py --out-dir models

Notes:
- Requires internet access.
- If your network blocks GitHub, download the same filenames manually and
  place them into the `models/` folder.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request


PROTO_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MODEL_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"


def download(url: str, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with urllib.request.urlopen(url) as r, open(tmp_path, "wb") as f:
        f.write(r.read())
    os.replace(tmp_path, out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download SSD model files for OpenCV DNN")
    p.add_argument("--out-dir", default="models", help="Output directory (default: models)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(base_dir, out_dir)

    proto_path = os.path.join(out_dir, "deploy.prototxt")
    model_path = os.path.join(out_dir, "mobilenet_iter_73000.caffemodel")

    print(f"[INFO] Downloading prototxt to: {proto_path}")
    try:
        download(PROTO_URL, proto_path)
    except Exception as e:
        print(f"[ERROR] Failed to download prototxt: {e}")
        return 2

    print(f"[INFO] Downloading caffemodel to: {model_path}")
    try:
        download(MODEL_URL, model_path)
    except Exception as e:
        print(f"[ERROR] Failed to download caffemodel: {e}")
        return 2

    print("[INFO] Done. You can now run SSD evaluation with --methods ssd")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
