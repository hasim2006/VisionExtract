"""Unit tests for YOLO object detection, result parsing, and coordinate clamping."""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from backend.config import settings
from backend.vision.detector import BaseDetector, YOLOObjectDetector
from tests.generate_test_image import create_synthetic_test_image


def test_base_detector_contract():
    """Verify that BaseDetector enforces implementation of detect and warmup."""
    class IncompleteDetector(BaseDetector):
        pass

    with pytest.raises(TypeError):
        IncompleteDetector()


def test_yolo_detector_initialization():
    """Test YOLO detector initialization with custom settings."""
    detector = YOLOObjectDetector(
        model_path="yolov8n.pt",
        confidence_threshold=0.35,
        device="cpu",
    )
    assert detector.model_path == "yolov8n.pt"
    assert detector.conf_threshold == 0.35
    assert detector.device == "cpu"


def test_yolo_detector_warmup():
    """Test detector warmup does not raise exceptions."""
    detector = YOLOObjectDetector(model_path="yolov8n.pt", device="cpu")
    detector.warmup()


def test_yolo_detect_empty_or_none():
    """Test detector returns empty list when given None or empty array."""
    detector = YOLOObjectDetector(model_path="yolov8n.pt", device="cpu")
    assert detector.detect(None) == []
    empty_img = np.zeros((0, 0, 3), dtype=np.uint8)
    assert detector.detect(empty_img) == []


def test_yolo_detect_and_parse_results():
    """Test running YOLO detection on synthetic test image and validating output structure."""
    detector = YOLOObjectDetector(
        model_path="yolov8n.pt",
        confidence_threshold=0.25,
        device="cpu",
    )
    img = create_synthetic_test_image(width=640, height=480)
    results = detector.detect(img)

    assert isinstance(results, list)

    for item in results:
        # Check required keys
        assert "id" in item
        assert "label" in item
        assert "confidence" in item
        assert "bbox" in item

        # Validate types and ranges
        assert isinstance(item["label"], str)
        assert isinstance(item["confidence"], float)
        assert 0.0 <= item["confidence"] <= 1.0

        bbox = item["bbox"]
        assert len(bbox) == 4
        x1, y1, x2, y2 = bbox
        assert 0 <= x1 < x2 <= 640, f"Invalid bbox horizontal coordinates: {bbox}"
        assert 0 <= y1 < y2 <= 480, f"Invalid bbox vertical coordinates: {bbox}"
