"""Unit tests for temporal stabilization, object tracking, and text anti-flicker merging."""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from backend.vision.tracker import (
    DetectionTracker,
    calculate_iou,
    normalize_string,
    smooth_bbox,
    string_similarity,
)


def test_calculate_iou():
    """Test IoU computation on identical, disjoint, and overlapping boxes."""
    # Identical boxes
    box_a = [10, 10, 100, 100]
    assert calculate_iou(box_a, box_a) == pytest.approx(1.0, rel=1e-3)

    # Disjoint boxes
    box_b = [200, 200, 300, 300]
    assert calculate_iou(box_a, box_b) == 0.0

    # 50% overlap
    box1 = [0, 0, 100, 100]  # area 10,000
    box2 = [0, 0, 100, 50]   # area 5,000 (subset of box1)
    # intersection: 5000, union: 10000 -> IoU = 0.5
    assert calculate_iou(box1, box2) == pytest.approx(0.5, rel=1e-3)


def test_normalize_string():
    """Test text normalization collapses whitespace and trims."""
    raw = "  HELLO   WORLD  \n 2026\t"
    assert normalize_string(raw) == "HELLO WORLD 2026"
    assert normalize_string("") == ""


def test_string_similarity():
    """Test Levenshtein string similarity metric."""
    assert string_similarity("VisionExtract", "VisionExtract") == 1.0
    assert string_similarity("VisionExtract", "visionextract") == 1.0
    # Minor OCR typo (e.g. 'O' vs '0')
    sim_typo = string_similarity("LAPTOP 2026", "LAPT0P 2026")
    assert sim_typo > 0.85
    # Distinct strings
    assert string_similarity("Laptop", "Coffee Mug") < 0.3


def test_smooth_bbox():
    """Test exponential smoothing of bounding boxes."""
    old_box = [100, 100, 200, 200]
    new_box = [120, 110, 210, 220]
    # alpha=0.5 -> exactly midpoints
    smoothed = smooth_bbox(old_box, new_box, alpha=0.5)
    assert smoothed == [110, 105, 205, 210]


def test_object_tracker_temporal_stability():
    """Test that DetectionTracker maintains track IDs and stabilizes detections."""
    tracker = DetectionTracker(iou_threshold=0.3, max_age=5, stable_hits=2)

    # Frame 1: Detection of laptop
    frame1_detections = [
        {"id": "raw_1", "label": "laptop", "confidence": 0.88, "bbox": [100, 100, 300, 250]}
    ]
    tracks1 = tracker.update_objects(frame1_detections)
    assert len(tracks1) == 1
    track_id = tracks1[0]["id"]
    assert tracks1[0]["label"] == "laptop"
    # First observation should not be marked stable yet (hits=1 < stable_hits=2)
    assert tracks1[0]["stable"] is False

    # Frame 2: Laptop slightly shifted
    frame2_detections = [
        {"id": "raw_2", "label": "laptop", "confidence": 0.91, "bbox": [102, 101, 305, 252]}
    ]
    tracks2 = tracker.update_objects(frame2_detections)
    assert len(tracks2) == 1
    # ID must persist
    assert tracks2[0]["id"] == track_id
    # Second hit should now mark detection as stable
    assert tracks2[0]["stable"] is True


def test_anti_flicker_grace_period():
    """Test that detection survives when an object is momentarily undetected for 1 frame."""
    tracker = DetectionTracker(iou_threshold=0.3, max_age=3, stable_hits=2)

    # Frame 1: Initial detection
    tracker.update_objects([{"id": "1", "label": "person", "confidence": 0.9, "bbox": [50, 50, 120, 200]}])
    # Frame 2: Confirmed detection
    res2 = tracker.update_objects([{"id": "2", "label": "person", "confidence": 0.92, "bbox": [51, 51, 121, 201]}])
    assert res2[0]["stable"] is True

    # Frame 3: Object missed by detector in this frame (empty detection input)
    res3 = tracker.update_objects([])
    # The stabilized track must still be present to prevent visual flicker!
    assert len(res3) == 1
    assert res3[0]["label"] == "person"
    assert res3[0]["stable"] is True


def test_text_tracking_and_merging():
    """Test text tracker merges similar OCR detections and normalizes duplicates."""
    tracker = DetectionTracker(max_age=3, stable_hits=2, text_similarity_threshold=0.7)

    # Frame 1
    t1 = tracker.update_text([
        {"id": "t1", "value": "VISIONEXTRACT", "confidence": 0.85, "bbox": [100, 100, 250, 130]}
    ])
    assert len(t1) == 1
    txt_id = t1[0]["id"]

    # Frame 2: Slight OCR noise or shift
    t2 = tracker.update_text([
        {"id": "t2", "value": "VISIONEXTRACT", "confidence": 0.95, "bbox": [101, 100, 252, 132]}
    ])
    assert len(t2) == 1
    assert t2[0]["id"] == txt_id
    assert t2[0]["stable"] is True
