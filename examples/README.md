# Runnable examples

Install the project first with `python -m pip install -e .`.

## Run the bundled bus demo

The repository includes the sample input photo at `examples/assets/bus.jpg`.
Run the detector on it with:

```bash
visionlab \
  --source examples/assets/bus.jpg \
  --output outputs/bus-demo \
  --device cpu \
  --conf 0.25
```

The annotated output is saved to
`outputs/bus-demo/predictions/bus.jpg`. The checked-in result shown in the
project README was generated with this command and YOLO11n.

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
