"""Synthetic test image generator for VisionExtract testing and offline validation."""

import os
import sys
from pathlib import Path
from typing import Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from backend.utils.image import encode_image_bytes

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def create_synthetic_test_image(width: int = 800, height: int = 600) -> np.ndarray:
    """Create a synthetic test image containing:
    1. Multiple distinct simulated objects (laptop, cup/bottle, smartphone, person silhouette).
    2. Multiple lines of text with different font scales and weights.
    3. High-contrast labels suitable for both YOLO and OCR candidate region detectors.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        np.ndarray: OpenCV BGR image array.
    """
    # Create dark slate background with subtle grid
    img = np.full((height, width, 3), (25, 30, 36), dtype=np.uint8)

    # Draw faint grid lines
    for x in range(0, width, 40):
        cv2.line(img, (x, 0), (x, height), (35, 42, 50), 1)
    for y in range(0, height, 40):
        cv2.line(img, (y, 0), (width, y), (35, 42, 50), 1)

    # -------------------------------------------------------------
    # Simulated Object 1: Laptop (Grey chassis + blue screen + keyboard)
    # -------------------------------------------------------------
    # Screen lid
    cv2.rectangle(img, (80, 100), (320, 260), (70, 75, 80), -1)
    cv2.rectangle(img, (90, 110), (310, 250), (180, 120, 40), -1)  # Blue-ish screen
    # Keyboard base
    pts = np.array([[60, 260], [340, 260], [360, 310], [40, 310]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (90, 95, 100))
    cv2.rectangle(img, (150, 280), (250, 305), (60, 65, 70), -1)  # Trackpad

    # -------------------------------------------------------------
    # Simulated Object 2: Smartphone
    # -------------------------------------------------------------
    cv2.rectangle(img, (400, 120), (520, 320), (45, 50, 55), -1)
    cv2.rectangle(img, (410, 140), (510, 300), (220, 210, 200), -1)  # Bright screen
    cv2.circle(img, (460, 130), 4, (120, 120, 120), -1)  # Camera notch

    # -------------------------------------------------------------
    # Simulated Object 3: Bottle / Cup
    # -------------------------------------------------------------
    cv2.rectangle(img, (600, 160), (700, 330), (50, 130, 200), -1)  # Amber bottle body
    cv2.rectangle(img, (625, 125), (675, 160), (40, 100, 160), -1)  # Neck
    cv2.rectangle(img, (620, 115), (680, 125), (200, 200, 200), -1)  # Cap
    cv2.rectangle(img, (605, 210), (695, 270), (240, 240, 245), -1)  # White bottle label

    # -------------------------------------------------------------
    # Text Line 1: Large Bold Header (Font scale 1.1)
    # -------------------------------------------------------------
    cv2.putText(
        img,
        "VISIONEXTRACT OCR TEST",
        (80, 380),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # -------------------------------------------------------------
    # Text Line 2: Medium Technical Heading (Font scale 0.75)
    # -------------------------------------------------------------
    cv2.putText(
        img,
        "Deep Learning Computer Vision 2026",
        (80, 430),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 230, 255),  # Cyan
        2,
        cv2.LINE_AA,
    )

    # -------------------------------------------------------------
    # Text Line 3: Small High-Density Text (Font scale 0.55)
    # -------------------------------------------------------------
    cv2.putText(
        img,
        "Continuous Real-time AI Inference: YOLO & PaddleOCR",
        (80, 475),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 220, 240),
        1,
        cv2.LINE_AA,
    )

    # -------------------------------------------------------------
    # Text Line 4: Compact Monospace Code/Serial (Font scale 0.48)
    # -------------------------------------------------------------
    cv2.putText(
        img,
        "SERIAL: VX-9482-TX82 | LATENCY < 45MS | STATUS: OK",
        (80, 520),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 255, 180),  # Mint green
        1,
        cv2.LINE_AA,
    )

    # Text inside bottle label
    cv2.putText(
        img,
        "NATURAL",
        (615, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )

    # Text inside phone screen
    cv2.putText(
        img,
        "10:45 AM",
        (425, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )

    return img


def get_synthetic_test_image_bytes(
    width: int = 800, height: int = 600, fmt: str = ".jpg", quality: int = 85
) -> bytes:
    """Return synthetic test image as encoded bytes."""
    img = create_synthetic_test_image(width, height)
    raw = encode_image_bytes(img, ext=fmt, quality=quality)
    if raw is None:
        raise RuntimeError("Failed to encode synthetic test image.")
    return raw


def save_fixtures() -> Path:
    """Save synthetic test image to tests/fixtures directory."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIXTURES_DIR / "synthetic_test_image.png"
    img = create_synthetic_test_image()
    cv2.imwrite(str(out_path), img)
    jpg_path = FIXTURES_DIR / "synthetic_test_image.jpg"
    cv2.imwrite(str(jpg_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path


if __name__ == "__main__":
    saved = save_fixtures()
    print(f"Synthetic test image saved to: {saved}")
