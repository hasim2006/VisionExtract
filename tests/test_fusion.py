"""Unit tests for detection fusion schema, normalization, and coordinate scaling math."""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from backend.vision.fusion import DetectionItem, FrameDetectionResult, fuse_detections


def test_detection_item_schema():
    """Test DetectionItem model initialization, validation, and dictionary conversion."""
    item = DetectionItem(
        id="obj_1",
        type="object",
        label="laptop",
        confidence=0.94,
        bbox=[120, 80, 620, 450],
        stable=True,
    )
    d = item.to_dict()
    assert d["id"] == "obj_1"
    assert d["type"] == "object"
    assert d["label"] == "laptop"
    assert d["confidence"] == 0.94
    assert d["bbox"] == [120, 80, 620, 450]
    assert d["stable"] is True


def test_fuse_detections_structure():
    """Test fusion of objects and text into normalized response matching prompt specification."""
    raw_objects = [
        {"id": "obj_1", "label": "laptop", "confidence": 0.94, "bbox": [120, 80, 620, 450], "stable": True}
    ]
    raw_text = [
        {"id": "txt_1", "value": "HELLO WORLD", "confidence": 0.97, "bbox": [210, 120, 510, 180], "stable": True}
    ]

    telemetry = {"inference_fps": 9.2, "ocr_fps": 3.1, "avg_latency_ms": 42.5}

    result = fuse_detections(
        frame_id=123,
        objects=raw_objects,
        text=raw_text,
        processing_ms=82.0,
        telemetry=telemetry,
    )

    assert isinstance(result, FrameDetectionResult)
    data = result.model_dump()

    # Verify root fields required by user prompt
    assert data["frame_id"] == 123
    assert "timestamp" in data
    assert data["processing_ms"] == 82.0
    assert len(data["objects"]) == 1
    assert len(data["text"]) == 1
    assert len(data["detections"]) == 2  # Unified collection

    # Check object entry
    obj_entry = data["objects"][0]
    assert obj_entry["id"] == "obj_1"
    assert obj_entry["label"] == "laptop"
    assert obj_entry["confidence"] == 0.94
    assert obj_entry["bbox"] == [120, 80, 620, 450]

    # Check text entry
    txt_entry = data["text"][0]
    assert txt_entry["id"] == "txt_1"
    assert txt_entry["value"] == "HELLO WORLD"
    assert txt_entry["confidence"] == 0.97
    assert txt_entry["bbox"] == [210, 120, 510, 180]

    # Check telemetry
    assert data["fps"]["inference_fps"] == 9.2
    assert data["fps"]["ocr_fps"] == 3.1


def test_bounding_box_letterbox_coordinate_scaling():
    """Test math for scaling frame bounding boxes to letterboxed display canvas.

    Simulates the frontend canvas coordinate transformation:
    frame: 640x480 (4:3 aspect ratio)
    display canvas: 1280x720 (16:9 aspect ratio)
    """
    frame_w, frame_h = 640, 480
    canvas_w, canvas_h = 1280, 720

    scale = min(canvas_w / frame_w, canvas_h / frame_h)
    # 720 / 480 = 1.5; 1280 / 640 = 2.0 -> scale is 1.5
    assert scale == 1.5

    rendered_w = frame_w * scale  # 960
    rendered_h = frame_h * scale  # 720
    offset_x = (canvas_w - rendered_w) / 2  # (1280 - 960) / 2 = 160
    offset_y = (canvas_h - rendered_h) / 2  # (720 - 720) / 2 = 0

    # Test coordinate mapping for a center box in frame: [200, 100, 400, 300]
    fx1, fy1, fx2, fy2 = 200, 100, 400, 300
    cx1 = fx1 * scale + offset_x
    cy1 = fy1 * scale + offset_y
    cx2 = fx2 * scale + offset_x
    cy2 = fy2 * scale + offset_y

    assert cx1 == 200 * 1.5 + 160  # 460.0
    assert cy1 == 100 * 1.5 + 0    # 150.0
    assert cx2 == 400 * 1.5 + 160  # 760.0
    assert cy2 == 300 * 1.5 + 0    # 450.0

    # Dimensions on canvas
    assert (cx2 - cx1) == (fx2 - fx1) * scale
    assert (cy2 - cy1) == (fy2 - fy1) * scale
