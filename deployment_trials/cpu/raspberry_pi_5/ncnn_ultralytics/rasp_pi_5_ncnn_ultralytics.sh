#!/usr/bin/env bash
# Run from anywhere:  bash deployment_trials/cpu/raspberry_pi_5/ncnn_ultralytics/rasp_pi_5_ncnn_ultralytics.sh
# Paths are relative to this file, so the repo can be cloned anywhere.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
MODELS="$REPO/aiml_models/pre-built_models/vision/object_detection/cpu"

CURRENT_DIR=$(pwd)
cd "$HERE"
source "$REPO/venv_vision/bin/activate"    # shared venv at the repo root (Ultralytics + ncnn + Picamera2)

# Set the duration for running the inference script (format: Xm for minutes, Xs for seconds)
# Examples: 7m (7 minutes), 30s (30 seconds), 2h (2 hours)
TIME_DURATION="7m"

# YOLOV11 inference using ncnn format (ultralytics library)
timeout $TIME_DURATION python yolo11_ultralytics_ncnn_inference.py \
    --model "$MODELS/yolo11n_ncnn_model" \
    --source picamera0 \
    --thresh 0.5 \
    --iou 0.45 \
    --resolution 1296x972 \
    --log-latency \
    --log-inference-latency \
    --log-fps \
    --log-inference-fps \
    --csv-path "$HERE/yolo11_ultralytics_ncnn_metrics.csv"
    # --frame-window-size 30
    # --display 640x360 \
    # --record

deactivate
cd "$CURRENT_DIR"
