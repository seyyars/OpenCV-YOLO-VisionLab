"""Command-line entry point for YOLO object detection."""

from __future__ import annotations

import argparse
import math
from typing import Sequence

from .detector import load_model, resolve_source, run_detection


def _probability(value: str) -> float:
    try:
        probability = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from exc
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1")
    return probability


def _positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _class_ids(value: str) -> list[int]:
    try:
        class_ids = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated non-negative class IDs") from exc
    if not class_ids or any(class_id < 0 for class_id in class_ids):
        raise argparse.ArgumentTypeError("use comma-separated non-negative class IDs")
    return class_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visionlab",
        description="Detect objects in an image, video, webcam, or network stream.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an image/video, camera index (for example 0), or stream URL.",
    )
    parser.add_argument(
        "--weights",
        default="yolo11n.pt",
        help="Ultralytics model weights; missing official weights are downloaded automatically.",
    )
    parser.add_argument("--output", default="outputs", help="Directory for annotated results.")
    parser.add_argument("--conf", type=_probability, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=_probability, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=_positive_integer, default=640, help="Inference image size.")
    parser.add_argument("--device", help="Inference device, such as cpu, 0, or 0,1.")
    parser.add_argument(
        "--classes",
        type=_class_ids,
        help="Optional comma-separated class IDs to keep, such as 0,2,5.",
    )
    parser.add_argument("--show", action="store_true", help="Display detections while processing.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        source = resolve_source(args.source)
        model = load_model(args.weights)
        processed = run_detection(
            model=model,
            source=source,
            output_dir=args.output,
            confidence=args.conf,
            iou=args.iou,
            image_size=args.imgsz,
            device=args.device,
            classes=args.classes,
            show=args.show,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Processed {processed} frame(s). Results saved under: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
