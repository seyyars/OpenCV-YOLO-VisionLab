# OpenCV-YOLO-VisionLab

A lightweight command-line object detector for images, videos, webcams, and
network streams. It uses Ultralytics YOLO for inference and OpenCV-backed
media handling. Annotated results are written to disk; model weights are not
stored in this repository.

## Requirements

- Python 3.9 or newer
- A supported PyTorch environment (CPU works; CUDA can be used when installed)

## Install

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

The `yolo11n.pt` model is the default. Ultralytics downloads official model
weights the first time they are needed. You can also pass a local model path
with `--weights`.

## Usage

Detect objects in a local image or video:

```bash
visionlab --source path/to/image.jpg
visionlab --source path/to/video.mp4 --output outputs
```

Use the first webcam, or a supported network stream:

```bash
visionlab --source 0 --show
visionlab --source rtsp://host:port/path --show
```

Choose another model, thresholds, or class filter:

```bash
visionlab \
  --source path/to/image.jpg \
  --weights yolo11s.pt \
  --conf 0.4 \
  --iou 0.5 \
  --imgsz 960 \
  --classes 0,2
```

The equivalent module invocation is `python -m opencv_yolo_visionlab`. By
default, annotated media is stored under `outputs/predictions/`.

Runnable examples for the Python API, images, videos, and webcams are in
[`examples/`](examples/).

## Development

Run the unit tests with:

```bash
python -m pytest
```

Tests use a fake inference model and do not download weights or require a
camera.

## Sample result

This is a real result produced by running the project on the sample photograph
with YOLO11n on CPU (`conf=0.25`). The model detected one bus (0.94) and four
people (0.89, 0.88, 0.86, 0.62).

![Actual YOLO11n output with detections drawn on a bus photograph](examples/assets/bus-detection-yolo11n.jpg)

The input photo source and license information are documented in
[`examples/assets/ATTRIBUTION.md`](examples/assets/ATTRIBUTION.md).