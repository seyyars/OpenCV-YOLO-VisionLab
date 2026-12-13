"""Run YOLO on an image, video, webcam, or stream through the Python API."""

from __future__ import annotations

import argparse

from opencv_yolo_visionlab.detector import load_model, resolve_source, run_detection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        help="Image/video path, webcam index (such as 0), or network stream URL.",
    )
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--output", default="outputs/python-api")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    model = load_model(args.weights)
    processed = run_detection(
        model=model,
        source=resolve_source(args.source),
        output_dir=args.output,
        confidence=args.conf,
    )
    print(f"Processed {processed} frame(s). Annotated files: {args.output}/predictions/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
