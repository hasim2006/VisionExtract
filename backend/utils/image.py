"""Image decoding, transformation, and cropping utilities."""

import base64
import logging
from typing import List, Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def decode_image_bytes(data: bytes) -> Optional[np.ndarray]:
    """Decode raw image bytes (JPEG, WebP, PNG) into an OpenCV BGR numpy array.

    Args:
        data: Raw binary byte data of the image.

    Returns:
        np.ndarray: OpenCV BGR image array, or None if decoding failed.
    """
    if not data or len(data) == 0:
        logger.warning("Empty byte array provided for image decoding.")
        return None

    try:
        np_arr = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Failed to decode image from buffer (unsupported format or corrupted data).")
            return None
        return image
    except Exception as e:
        logger.error(f"Error decoding image bytes: {e}", exc_info=True)
        return None


def encode_image_bytes(image: np.ndarray, ext: str = ".jpg", quality: int = 80) -> Optional[bytes]:
    """Encode an OpenCV BGR numpy array into binary image bytes.

    Args:
        image: OpenCV BGR image array.
        ext: Target format extension (e.g. '.jpg', '.webp', '.png').
        quality: Compression quality (1-100).

    Returns:
        bytes: Raw encoded image bytes or None if failed.
    """
    if image is None or image.size == 0:
        return None

    try:
        params = []
        if ext.lower() in [".jpg", ".jpeg"]:
            params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        elif ext.lower() == ".webp":
            params = [int(cv2.IMWRITE_WEBP_QUALITY), quality]
        elif ext.lower() == ".png":
            params = [int(cv2.IMWRITE_PNG_COMPRESSION), 4]

        success, buffer = cv2.imencode(ext, image, params)
        if not success:
            return None
        return buffer.tobytes()
    except Exception as e:
        logger.error(f"Error encoding image to bytes: {e}")
        return None


def clip_bbox(bbox: List[int], max_w: int, max_h: int) -> List[int]:
    """Clip bounding box coordinates [x1, y1, x2, y2] to image bounds.

    Args:
        bbox: Bounding box as [x1, y1, x2, y2].
        max_w: Image width.
        max_h: Image height.

    Returns:
        List[int]: Clamped bounding box [x1, y1, x2, y2] where x1 < x2 and y1 < y2.
    """
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), max_w - 1))
    y1 = max(0, min(int(y1), max_h - 1))
    x2 = max(x1 + 1, min(int(x2), max_w))
    y2 = max(y1 + 1, min(int(y2), max_h))
    return [x1, y1, x2, y2]


def extract_crop(image: np.ndarray, bbox: List[int], pad_pct: float = 0.0) -> Optional[np.ndarray]:
    """Extract a cropped region from an image using a bounding box.

    Args:
        image: Source OpenCV BGR image.
        bbox: Bounding box [x1, y1, x2, y2].
        pad_pct: Optional percentage of padding around the crop (e.g. 0.05 for 5%).

    Returns:
        np.ndarray: Cropped image sub-array, or None if invalid.
    """
    if image is None or image.size == 0 or len(bbox) != 4:
        return None

    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox

    if pad_pct > 0.0:
        box_w = x2 - x1
        box_h = y2 - y1
        pad_w = int(box_w * pad_pct)
        pad_h = int(box_h * pad_pct)
        x1 -= pad_w
        y1 -= pad_h
        x2 += pad_w
        y2 += pad_h

    cx1, cy1, cx2, cy2 = clip_bbox([x1, y1, x2, y2], w, h)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    return image[cy1:cy2, cx1:cx2].copy()


def to_base64(image: np.ndarray, ext: str = ".jpg", quality: int = 80) -> Optional[str]:
    """Convert an OpenCV image to a base64 data URI string."""
    raw = encode_image_bytes(image, ext=ext, quality=quality)
    if not raw:
        return None
    b64_str = base64.b64encode(raw).decode("utf-8")
    mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else ("image/webp" if ext == ".webp" else "image/png")
    return f"data:{mime};base64,{b64_str}"
