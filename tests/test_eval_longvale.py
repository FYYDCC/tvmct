import pytest
import torch

from dcrope.eval_longvale import (
    choose_fps,
    grounding_metrics,
    media_prefix_pieces,
    official_interval,
    official_iou,
    parse_interval,
    temporal_iou,
)


def test_parse_longvale_interval_in_seconds_and_percent():
    assert parse_interval("From 12.50 seconds to 30.25 seconds.", 100.0) == [12.5, 30.25]
    assert parse_interval("between 25 and 50%", 200.0, "percent") == [50.0, 100.0]
    assert parse_interval("From 30 to 12 seconds.", 100.0) is None
    assert parse_interval("I cannot locate it.", 100.0) is None


def test_temporal_iou_and_official_metrics():
    assert temporal_iou([10.0, 20.0], [15.0, 25.0]) == pytest.approx(1 / 3)
    rows = [
        {"iou_raw": 0.296, "prediction_seconds": [1.0, 2.0]},
        {"iou_raw": 0.71, "prediction_seconds": [1.0, 2.0]},
        {"iou_raw": 0.0, "prediction_seconds": None},
    ]
    metrics = grounding_metrics(rows, official_round_iou=True, protocol="continuous_seconds")
    assert metrics["R1@0.3"] == pytest.approx(200 / 3)
    assert metrics["R1@0.5"] == pytest.approx(100 / 3)
    assert metrics["R1@0.7"] == pytest.approx(100 / 3)
    assert metrics["parsed"] == 2


def test_official_protocol_quantizes_seconds_to_00_99_before_iou():
    prediction = official_interval([10.4, 100.0], duration=100.0)
    assert prediction == [10, 99]
    assert official_iou(prediction, [10.0, 100.0], duration=100.0) == pytest.approx(0.89 / 0.9)
    rows = [
        {
            "prediction_seconds": [10.4, 100.0],
            "target_seconds": [10.0, 100.0],
            "duration": 100.0,
        }
    ]
    metrics = grounding_metrics(rows, protocol="official_exact")
    assert metrics["mIoU"] == 99.0


def test_media_prefix_and_auto_fps_policy():
    pieces = [
        {"type": "text", "ids": torch.tensor([1])},
        {"type": "text", "ids": torch.tensor([20, 21]), "parallel_position": True},
        {"type": "vision"},
        {"type": "text", "ids": torch.tensor([22, 23]), "parallel_position": True},
        {"type": "text", "ids": torch.tensor([2])},
    ]
    assert media_prefix_pieces(pieces, vision_eos_id=23) == pieces[:4]
    assert choose_fps(450.0, "auto") == 0.5
    assert choose_fps(450.1, "auto") == 0.25
    assert choose_fps(10.0, "0.125") == 0.125
