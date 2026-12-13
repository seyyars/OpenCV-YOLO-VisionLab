from pathlib import Path

import pytest

from opencv_yolo_visionlab.cli import build_parser
from opencv_yolo_visionlab.detector import resolve_source, run_detection


class FakeModel:
    def __init__(self, results):
        self.results = results
        self.options = None

    def predict(self, **options):
        self.options = options
        return iter(self.results)


def test_resolve_source_accepts_camera_and_stream_url(tmp_path):
    assert resolve_source("0") == 0
    assert resolve_source("rtsp://example.test/stream") == "rtsp://example.test/stream"

    image = tmp_path / "image.jpg"
    image.touch()
    assert resolve_source(str(image)) == str(image.resolve())


def test_resolve_source_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_source(str(tmp_path / "missing.jpg"))


def test_run_detection_passes_inference_options_and_counts_results(tmp_path):
    model = FakeModel([object(), object(), object()])

    count = run_detection(
        model,
        source=0,
        output_dir=tmp_path / "results",
        confidence=0.4,
        iou=0.5,
        image_size=320,
        device="cpu",
        classes=[0, 2],
        show=True,
    )

    assert count == 3
    assert model.options["source"] == 0
    assert model.options["conf"] == 0.4
    assert model.options["iou"] == 0.5
    assert model.options["imgsz"] == 320
    assert model.options["device"] == "cpu"
    assert model.options["classes"] == [0, 2]
    assert model.options["save"] is True
    assert model.options["show"] is True
    assert model.options["stream"] is True
    assert Path(model.options["project"]).is_dir()


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf", "not-a-number"])
def test_parser_rejects_invalid_confidence(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--source", "0", "--conf", value])


def test_parser_parses_class_filter():
    args = build_parser().parse_args(["--source", "0", "--classes", "0,2,5"])
    assert args.classes == [0, 2, 5]
