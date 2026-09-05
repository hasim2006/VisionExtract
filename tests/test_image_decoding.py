"""Unit tests for image decoding, encoding, bounding-box clipping, and crop extraction."""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pytest

from backend.utils.image import (
    clip_bbox,
    decode_image_bytes,
    encode_image_bytes,
    extract_crop,
    to_base64,
)
from tests.generate_test_image import create_synthetic_test_image


@pytest.fixture
def sample_image() -> np.ndarray:
    return create_synthetic_test_image(width=640, height=480)


def test_encode_and_decode_jpeg(sample_image):
    """Test JPEG encoding and round-trip decoding."""
    encoded = encode_image_bytes(sample_image, ext=".jpg", quality=80)
    assert encoded is not None
    assert len(encoded) > 0
    # Check JPEG magic bytes
    assert encoded[:2] == b"\xff\xd8"

    decoded = decode_image_bytes(encoded)
    assert decoded is not None
    assert decoded.shape[0] == 480
    assert decoded.shape[1] == 640
    assert decoded.shape[2] == 3


def test_encode_and_decode_webp(sample_image):
    """Test WebP encoding and round-trip decoding."""
    encoded = encode_image_bytes(sample_image, ext=".webp", quality=85)
    assert encoded is not None
    assert encoded[:4] == b"RIFF"

    decoded = decode_image_bytes(encoded)
    assert decoded is not None
    assert decoded.shape[:2] == (480, 640)


def test_decode_invalid_bytes():
    """Test graceful handling of corrupted or empty byte payloads."""
    # Empty bytes
    assert decode_image_bytes(b"") is None
    # Random corrupted bytes
    corrupted = b"this is completely random garbage not an image"
    assert decode_image_bytes(corrupted) is None
    # Truncated header
    assert decode_image_bytes(b"\xff\xd8") is None


def test_clip_bbox_within_bounds():
    """Test bounding box clipping when within image dimensions."""
    bbox = [50, 60, 200, 250]
    clipped = clip_bbox(bbox, max_w=640, max_h=480)
    assert clipped == [50, 60, 200, 250]


def test_clip_bbox_out_of_bounds():
    """Test bounding box clipping when coordinates exceed dimensions or are negative."""
    # Negative coordinates
    clipped_neg = clip_bbox([-50, -30, 200, 150], max_w=640, max_h=480)
    assert clipped_neg[0] == 0
    assert clipped_neg[1] == 0
    assert clipped_neg[2] == 200
    assert clipped_neg[3] == 150

    # Oversized coordinates
    clipped_over = clip_bbox([500, 400, 750, 600], max_w=640, max_h=480)
    assert clipped_over[0] == 500
    assert clipped_over[1] == 400
    assert clipped_over[2] == 640
    assert clipped_over[3] == 480


def test_clip_bbox_inverted_coordinates():
    """Test that inverted coordinates x1 >= x2 or y1 >= y2 are corrected to valid non-zero area."""
    clipped = clip_bbox([300, 200, 250, 150], max_w=640, max_h=480)
    assert clipped[0] < clipped[2]
    assert clipped[1] < clipped[3]


def test_extract_crop(sample_image):
    """Test crop extraction with and without padding."""
    bbox = [100, 100, 250, 200]
    crop = extract_crop(sample_image, bbox, pad_pct=0.0)
    assert crop is not None
    assert crop.shape == (100, 150, 3)

    # With 10% padding: width is 150 (pad 15 on each side -> 180), height is 100 (pad 10 on each side -> 120)
    crop_padded = extract_crop(sample_image, bbox, pad_pct=0.10)
    assert crop_padded is not None
    assert crop_padded.shape[0] >= 115
    assert crop_padded.shape[1] >= 170


def test_extract_crop_invalid():
    """Test crop extraction on invalid inputs."""
    assert extract_crop(None, [0, 0, 10, 10]) is None
    empty_img = np.zeros((0, 0, 3), dtype=np.uint8)
    assert extract_crop(empty_img, [0, 0, 10, 10]) is None


def test_to_base64(sample_image):
    """Test base64 encoding returns valid data URI format."""
    data_uri = to_base64(sample_image, ext=".jpg", quality=75)
    assert data_uri is not None
    assert data_uri.startswith("data:image/jpeg;base64,")
    assert len(data_uri) > 50
