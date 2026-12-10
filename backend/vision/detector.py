"""Ultralytics YOLO Object Detector module with modular interface."""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np
import torch
from backend.config import settings

logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    """Abstract base class for object detectors to ensure modularity."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run object detection on an image.

        Args:
            image: OpenCV BGR numpy array.

        Returns:
            List of detection dicts with 'id', 'label', 'confidence', 'bbox', 'track_id'.
        """
        pass

    @abstractmethod
    def warmup(self) -> None:
        """Warm up the model to prevent first-inference lag."""
        pass


class YOLOObjectDetector(BaseDetector):
    """Ultralytics YOLO implementation of BaseDetector."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        device: Optional[str] = None,
    ):
        self.model_path = model_path or settings.model_path
        self.conf_threshold = confidence_threshold or settings.confidence_threshold
        
        # Resolve device
        requested_device = device or settings.device
        if requested_device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = requested_device

        logger.info(f"Loading YOLO detector: model='{self.model_path}', device='{self.device}', conf={self.conf_threshold}")
        
        try:
            from ultralytics import YOLO
            # Ultralytics resolves cached weights or auto-downloads official checkpoints if absent locally
            self.model = YOLO(self.model_path)
            # Ensure model is transferred to device
            if hasattr(self.model, "to"):
                self.model.to(self.device)
            self._is_loaded = True
            logger.info("YOLO model initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load YOLO model from '{self.model_path}': {e}", exc_info=True)
            self.model = None
            self._is_loaded = False

    def warmup(self) -> None:
        """Run a dummy frame to prime model weights and CUDA/CPU caches."""
        if not self._is_loaded or self.model is None:
            return

        try:
            logger.info("Warming up YOLO model with dummy 640x480 frame...")
            dummy_img = np.zeros((settings.frame_height, settings.frame_width, 3), dtype=np.uint8)
            self.model.predict(
                source=dummy_img,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )
            logger.info("YOLO model warm-up complete.")
        except Exception as e:
            logger.warning(f"YOLO warm-up encountered an issue: {e}")

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run YOLO inference on frame and return structured detections."""
        if not self._is_loaded or self.model is None or image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        detections: List[Dict[str, Any]] = []

        try:
            # Predict using ultralytics YOLO
            results = self.model.predict(
                source=image,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )

            if not results or len(results) == 0:
                return []

            result = results[0]
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                return []

            # Extract coordinates, confidences, and class IDs
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            names = result.names or {}

            # Optional tracking IDs if tracking was invoked
            track_ids = None
            if hasattr(boxes, "id") and boxes.id is not None:
                track_ids = boxes.id.cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                confidence = float(confs[i])
                cls_id = int(cls_ids[i])
                label = names.get(cls_id, f"cls_{cls_id}")
                t_id = int(track_ids[i]) if track_ids is not None else None

                # Clamp bounding box coordinates to image dimensions
                x1 = max(0, min(int(round(x1)), w - 1))
                y1 = max(0, min(int(round(y1)), h - 1))
                x2 = max(x1 + 1, min(int(round(x2)), w))
                y2 = max(y1 + 1, min(int(round(y2)), h))

                detections.append({
                    "id": f"obj_{i}_{t_id or 'u'}",
                    "label": str(label),
                    "confidence": round(confidence, 4),
                    "bbox": [x1, y1, x2, y2],
                    "track_id": t_id,
                })

        except Exception as e:
            logger.error(f"Error during YOLO object detection: {e}", exc_info=True)

        return detections
