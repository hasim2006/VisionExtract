"""Unit tests for OCR engines, candidate region extraction, preprocessing, and throttling."""

import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pytest

from backend.vision.ocr import (
    BaseOCREngine,
    EasyOCREngine,
    TextRegionDetector,
    VisionOCR,
)
from tests.generate_test_image import create_synthetic_test_image


def test_base_ocr_engine_contract():
    """Verify BaseOCREngine enforces abstract recognize method."""
    class IncompleteOCR(BaseOCREngine):
        pass

    with pytest.raises(TypeError):
        IncompleteOCR()


def test_candidate_text_regions_detection():
    """Test morphological candidate text region extraction on synthetic image."""
    img = create_synthetic_test_image(width=800, height=600)
    candidates = TextRegionDetector.detect_candidate_regions(
        img,
        min_area=100,
        max_regions=10,
    )

    assert isinstance(candidates, list)
    assert len(candidates) > 0, "Expected to find candidate text regions in synthetic test image."

    for box in candidates:
        assert len(box) == 4
        x1, y1, x2, y2 = box
        assert 0 <= x1 < x2 <= 800
        assert 0 <= y1 < y2 <= 600
        area = (x2 - x1) * (y2 - y1)
        assert area >= 100


def test_merge_boxes():
    """Test merging overlapping candidate boxes."""
    # Two overlapping boxes
    boxes = [
        [50, 50, 150, 100],
        [70, 60, 180, 110],
        [400, 400, 500, 450],  # Distinct disjoint box
    ]
    merged = TextRegionDetector.merge_boxes(boxes, iou_thresh=0.2)
    assert len(merged) == 2
    # The first merged box must enclose both overlapping boxes
    assert merged[0][0] <= 50
    assert merged[0][1] <= 50
    assert merged[0][2] >= 180
    assert merged[0][3] >= 110


def test_preprocess_crop():
    """Test CLAHE contrast preprocessing on a text crop."""
    crop = np.full((50, 100, 3), 120, dtype=np.uint8)
    # Add high contrast text lines
    cv2.putText(crop, "TEST", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    prep = VisionOCR.preprocess_crop(crop)

    assert prep is not None
    assert prep.shape == crop.shape
    assert prep.dtype == np.uint8


def test_vision_ocr_extract_text_and_throttling():
    """Test VisionOCR end-to-end extraction, output formatting, and rate throttling."""
    ocr = VisionOCR(target_fps=2.0, conf_threshold=0.30)
    img = create_synthetic_test_image(width=640, height=480)

    # First call: should execute OCR
    results, was_executed = ocr.extract_text(img, force=True)
    assert isinstance(results, list)
    assert was_executed is True

    for item in results:
        assert "id" in item
        assert "value" in item
        assert "confidence" in item
        assert "bbox" in item
        assert len(item["value"]) > 0
        assert 0.0 <= item["confidence"] <= 1.0
        x1, y1, x2, y2 = item["bbox"]
        assert 0 <= x1 < x2 <= 640
        assert 0 <= y1 < y2 <= 480

    # Immediate second call without force: should be throttled and return cached results
    cached_results, was_throttled = ocr.extract_text(img, force=False)
    assert was_throttled is False
    assert cached_results == results
