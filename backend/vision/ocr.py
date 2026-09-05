"""OCR module supporting PaddleOCR with EasyOCR fallback, candidate region extraction, and throttling."""

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from backend.config import settings
from backend.utils.image import clip_bbox, extract_crop

logger = logging.getLogger(__name__)


class BaseOCREngine(ABC):
    """Abstract interface for OCR engines."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run OCR on an image crop or full frame.

        Args:
            image: OpenCV BGR image array.

        Returns:
            List of dicts: [{'text': str, 'confidence': float, 'bbox': [x1, y1, x2, y2]}]
        """
        pass


class PaddleOCREngine(BaseOCREngine):
    """PaddleOCR implementation of BaseOCREngine."""

    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.lang = lang
        self.use_gpu = use_gpu
        self._ocr = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang=self.lang, use_gpu=self.use_gpu, show_log=False)
            logger.info("PaddleOCR initialized successfully.")
        except Exception as e:
            logger.warning(f"PaddleOCR could not be initialized ({e}).")
            self._ocr = None

    @property
    def is_available(self) -> bool:
        return self._ocr is not None

    def recognize(self, image: np.ndarray) -> List[Dict[str, Any]]:
        if not self.is_available or image is None or image.size == 0:
            return []

        results: List[Dict[str, Any]] = []
        try:
            # PaddleOCR returns list of [[box, (text, score)], ...]
            ocr_res = self._ocr.ocr(image, cls=True)
            if not ocr_res or len(ocr_res) == 0 or ocr_res[0] is None:
                return []

            for line in ocr_res[0]:
                box, (text, score) = line
                pts = np.array(box, dtype=np.int32)
                x1 = int(np.min(pts[:, 0]))
                y1 = int(np.min(pts[:, 1]))
                x2 = int(np.max(pts[:, 0]))
                y2 = int(np.max(pts[:, 1]))

                results.append({
                    "text": text.strip(),
                    "confidence": float(score),
                    "bbox": [x1, y1, x2, y2],
                })
        except Exception as e:
            logger.error(f"Error in PaddleOCR recognize: {e}", exc_info=True)

        return results


class EasyOCREngine(BaseOCREngine):
    """EasyOCR implementation used as a robust, pure-PyTorch OCR engine."""

    def __init__(self, lang_list: Optional[List[str]] = None, use_gpu: Optional[bool] = None):
        self.lang_list = lang_list or ["en"]
        if use_gpu is None:
            self.use_gpu = torch.cuda.is_available()
        else:
            self.use_gpu = use_gpu

        self._reader = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            import easyocr
            logger.info(f"Initializing EasyOCR reader (gpu={self.use_gpu})...")
            self._reader = easyocr.Reader(self.lang_list, gpu=self.use_gpu)
            logger.info("EasyOCR reader initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR reader: {e}", exc_info=True)
            self._reader = None

    @property
    def is_available(self) -> bool:
        return self._reader is not None

    def recognize(self, image: np.ndarray) -> List[Dict[str, Any]]:
        if not self.is_available or image is None or image.size == 0:
            return []

        results: List[Dict[str, Any]] = []
        try:
            # readtext returns [ (bbox, text, prob), ... ]
            # bbox is [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            raw_res = self._reader.readtext(image)
            for box, text, prob in raw_res:
                pts = np.array(box, dtype=np.int32)
                x1 = int(np.min(pts[:, 0]))
                y1 = int(np.min(pts[:, 1]))
                x2 = int(np.max(pts[:, 0]))
                y2 = int(np.max(pts[:, 1]))

                clean_text = text.strip()
                if len(clean_text) > 0:
                    results.append({
                        "text": clean_text,
                        "confidence": float(prob),
                        "bbox": [x1, y1, x2, y2],
                    })
        except Exception as e:
            logger.error(f"Error in EasyOCR recognize: {e}", exc_info=True)

        return results


class TextRegionDetector:
    """Detects candidate text regions in frames to avoid running OCR on empty regions."""

    @staticmethod
    def detect_candidate_regions(
        image: np.ndarray,
        min_area: int = 120,
        max_area_ratio: float = 0.85,
        max_regions: int = 8,
    ) -> List[List[int]]:
        """Extract candidate text bounding boxes [x1, y1, x2, y2] using edge/morphology analysis.

        Args:
            image: OpenCV BGR image.
            min_area: Minimum pixel area to consider as candidate text.
            max_area_ratio: Max fraction of frame area to prevent whole-screen false positives.
            max_regions: Maximum candidate regions to return.

        Returns:
            List of bounding boxes [x1, y1, x2, y2].
        """
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        frame_area = h * w
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply morphological gradient / Sobel X filter to highlight high-frequency horizontal text transitions
        grad_x = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)

        # Otsu thresholding
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # Connect horizontal characters into text blocks using rectangular structuring element
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
        connected = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # Find external contours
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: List[List[int]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            aspect_ratio = bw / float(bh + 1e-5)

            # Filter out tiny noise and massive background components
            if area < min_area or area > (frame_area * max_area_ratio):
                continue
            # Text lines typically have aspect ratio > 0.6 and height > 8px
            if bh < 8 or bw < 12:
                continue

            # Add padding
            pad_x = int(bw * 0.08)
            pad_y = int(bh * 0.12)
            bx1 = max(0, x - pad_x)
            by1 = max(0, y - pad_y)
            bx2 = min(w, x + bw + pad_x)
            by2 = min(h, y + bh + pad_y)

            candidates.append([bx1, by1, bx2, by2])

        # Merge overlapping/adjacent candidate boxes
        merged = TextRegionDetector.merge_boxes(candidates)
        # Sort by area descending and take top N
        merged.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return merged[:max_regions]

    @staticmethod
    def merge_boxes(boxes: List[List[int]], iou_thresh: float = 0.2) -> List[List[int]]:
        """Merge heavily overlapping candidate boxes."""
        if not boxes:
            return []

        boxes = [list(b) for b in boxes]
        merged: List[List[int]] = []

        while boxes:
            cur = boxes.pop(0)
            has_merged = False
            for i, other in enumerate(merged):
                # Calculate overlap
                x1 = max(cur[0], other[0])
                y1 = max(cur[1], other[1])
                x2 = min(cur[2], other[2])
                y2 = min(cur[3], other[3])

                if x2 > x1 and y2 > y1:
                    inter_area = (x2 - x1) * (y2 - y1)
                    cur_area = (cur[2] - cur[0]) * (cur[3] - cur[1])
                    other_area = (other[2] - other[0]) * (other[3] - other[1])
                    overlap_ratio = inter_area / float(min(cur_area, other_area))

                    if overlap_ratio > iou_thresh:
                        # Merge them into bounding union
                        merged[i] = [
                            min(cur[0], other[0]),
                            min(cur[1], other[1]),
                            max(cur[2], other[2]),
                            max(cur[3], other[3]),
                        ]
                        has_merged = True
                        break

            if not has_merged:
                merged.append(cur)

        return merged


class VisionOCR:
    """High-performance OCR coordinator with candidate region cropping, preprocessing, and throttling."""

    def __init__(self, target_fps: Optional[float] = None, conf_threshold: Optional[float] = None):
        self.target_fps = target_fps or settings.ocr_fps
        self.conf_threshold = conf_threshold or settings.ocr_confidence_threshold
        self.min_interval = 1.0 / max(0.1, self.target_fps)
        self.last_ocr_time: float = 0.0
        self.cached_results: List[Dict[str, Any]] = []

        # Try PaddleOCR first; fall back to EasyOCR
        self.engine: BaseOCREngine
        paddle_engine = PaddleOCREngine()
        if paddle_engine.is_available:
            self.engine = paddle_engine
            logger.info("VisionOCR using PaddleOCR engine.")
        else:
            easy_engine = EasyOCREngine()
            self.engine = easy_engine
            logger.info("VisionOCR using EasyOCR engine fallback.")

    @staticmethod
    def preprocess_crop(crop: np.ndarray) -> np.ndarray:
        """Preprocess text crop with contrast enhancement for sharper character recognition."""
        if crop is None or crop.size == 0:
            return crop

        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            # Convert back to 3-channel for OCR engines expecting color/grayscale
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        except Exception:
            return crop

    def extract_text(self, frame: np.ndarray, force: bool = False) -> Tuple[List[Dict[str, Any]], bool]:
        """Run OCR on frame respecting FPS throttle and candidate regions.

        Args:
            frame: OpenCV BGR image array.
            force: Force OCR run ignoring throttling.

        Returns:
            Tuple: (List of detections, was_executed_boolean)
        """
        now = time.perf_counter()
        if not force and (now - self.last_ocr_time < self.min_interval):
            # Return cached results while throttled
            return self.cached_results, False

        self.last_ocr_time = now
        h, w = frame.shape[:2]

        # 1. Detect candidate text regions
        candidate_boxes = TextRegionDetector.detect_candidate_regions(frame)
        all_results: List[Dict[str, Any]] = []

        if candidate_boxes:
            # 2. Crop candidate regions and run OCR on crops
            for i, box in enumerate(candidate_boxes):
                crop = extract_crop(frame, box)
                if crop is None or crop.size == 0:
                    continue

                # 3. Preprocess crop
                prep = self.preprocess_crop(crop)

                # 4. Recognize on crop
                crop_texts = self.engine.recognize(prep)

                # 5. Translate crop-local bbox to frame global bbox
                bx1, by1, _, _ = box
                for item in crop_texts:
                    cx1, cy1, cx2, cy2 = item["bbox"]
                    gx1 = bx1 + cx1
                    gy1 = by1 + cy1
                    gx2 = bx1 + cx2
                    gy2 = by1 + cy2

                    gx1, gy1, gx2, gy2 = clip_bbox([gx1, gy1, gx2, gy2], w, h)
                    confidence = round(float(item["confidence"]), 4)

                    if confidence >= self.conf_threshold and len(item["text"].strip()) > 0:
                        all_results.append({
                            "id": f"txt_{len(all_results)}",
                            "value": item["text"].strip(),
                            "confidence": confidence,
                            "bbox": [gx1, gy1, gx2, gy2],
                        })
        else:
            # Fallback: if no candidates found or frame has diffuse text, run directly
            raw_texts = self.engine.recognize(frame)
            for i, item in enumerate(raw_texts):
                conf = round(float(item["confidence"]), 4)
                if conf >= self.conf_threshold and len(item["text"].strip()) > 0:
                    bx = clip_bbox(item["bbox"], w, h)
                    all_results.append({
                        "id": f"txt_{i}",
                        "value": item["text"].strip(),
                        "confidence": conf,
                        "bbox": bx,
                    })

        self.cached_results = all_results
        self.last_ocr_time = time.perf_counter()
        return all_results, True
