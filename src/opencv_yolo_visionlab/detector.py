"""Small inference helpers built on top of Ultralytics YOLO."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse


def resolve_source(source: str) -> str | int:
    """Convert camera indices to integers and reject missing local files."""
    if source.isdecimal():
        return int(source)

    parsed = urlparse(source)
    if parsed.scheme.lower() in {"http", "https", "rtsp", "rtmp"}:
        return source

    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input source does not exist: {path}")
    return str(path.resolve())


def load_model(weights: str) -> Any:
    """Load a YOLO model, importing the optional runtime only when needed."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Install the project dependencies with "
            "`python -m pip install -e .`."
        ) from exc
    return YOLO(weights)


def run_detection(
    model: Any,
    source: str | int,
    output_dir: str | Path = "outputs",
    confidence: float = 0.25,
    iou: float = 0.45,
    image_size: int = 640,
    device: str | None = None,
    classes: list[int] | None = None,
    show: bool = False,
) -> int:
    """Run streaming inference and save annotated media in ``output_dir``.

    Returns the number of frames or images processed. Ultralytics selects the
    appropriate decoder and output format for images, videos, and cameras.
    """
    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    options: dict[str, Any] = {
        "source": source,
        "conf": confidence,
        "iou": iou,
        "imgsz": image_size,
        "classes": classes,
        "device": device,
        "project": str(output_path.resolve()),
        "name": "predictions",
        "exist_ok": True,
        "save": True,
        "show": show,
        "stream": True,
        "verbose": False,
    }

    results: Iterable[Any] = model.predict(**options)
    return sum(1 for _ in results)
