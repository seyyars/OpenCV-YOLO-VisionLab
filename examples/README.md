# Runnable examples

Install the project first with `python -m pip install -e .`.

## Detect objects in an image

```bash
visionlab --source path/to/image.jpg --output outputs/image-demo --conf 0.35
```

Or run the Python API example:

```bash
python examples/python_api.py path/to/image.jpg --output outputs/image-demo
```

The annotated image is saved in `outputs/image-demo/predictions/`.

## Process a video

```bash
visionlab --source path/to/video.mp4 --output outputs/video-demo
```

The annotated video is saved in `outputs/video-demo/predictions/`.

## Use a webcam

```bash
visionlab --source 0 --show
```

The first webcam is selected by index `0`. Press `q` in the preview window to
stop processing.

On the first run, Ultralytics downloads its default `yolo11n.pt` weights.
Provide `--weights path/to/model.pt` to use a local model instead.
