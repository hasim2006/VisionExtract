"""Vision pipeline orchestrator featuring latest-frame-wins queue, thread offloading, and telemetry."""

import asyncio
import logging
import time
from typing import Any, Callable, Coroutine, Dict, Optional, Tuple
import cv2
import numpy as np

from backend.config import settings
from backend.utils.image import decode_image_bytes
from backend.utils.metrics import FPSMeter, LatencyTracker
from backend.vision.detector import BaseDetector, YOLOObjectDetector
from backend.vision.fusion import FrameDetectionResult, fuse_detections
from backend.vision.ocr import VisionOCR
from backend.vision.tracker import DetectionTracker

logger = logging.getLogger(__name__)


class VisionPipeline:
    """Asynchronous vision pipeline with a latest-frame-wins bounded scheduler."""

    def __init__(
        self,
        detector: Optional[BaseDetector] = None,
        ocr: Optional[VisionOCR] = None,
        tracker: Optional[DetectionTracker] = None,
    ):
        self.detector = detector or YOLOObjectDetector()
        self.ocr = ocr or VisionOCR()
        self.tracker = tracker or DetectionTracker()

        # Telemetry meters
        self.inference_fps_meter = FPSMeter()
        self.ocr_fps_meter = FPSMeter()
        self.latency_tracker = LatencyTracker()

        # Frame scheduler slots (latest-frame-wins)
        self._latest_payload: Optional[Tuple[int, bytes, float]] = None
        self._has_new_frame = asyncio.Event()
        self._is_running = False
        self._worker_task: Optional[asyncio.Task] = None
        self._result_callback: Optional[Callable[[FrameDetectionResult], Coroutine[Any, Any, None]]] = None

    def warmup(self) -> None:
        """Warm up underlying models before servicing user frames."""
        logger.info("Starting pipeline model warm-up...")
        if self.detector:
            self.detector.warmup()
        logger.info("Pipeline warm-up completed.")

    async def start(self, result_callback: Callable[[FrameDetectionResult], Coroutine[Any, Any, None]]) -> None:
        """Start the background worker loop with the given consumer callback."""
        self._result_callback = result_callback
        self._is_running = True
        self._worker_task = asyncio.create_task(self._process_loop())
        logger.info("VisionPipeline worker task started.")

    async def stop(self) -> None:
        """Gracefully stop the background worker loop."""
        self._is_running = False
        self._has_new_frame.set()
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        logger.info("VisionPipeline worker task stopped.")

    def submit_frame(self, frame_id: int, image_bytes: bytes) -> None:
        """Submit a newly arrived frame.

        Applies 'latest frame wins' strategy: if an unconsumed frame is already waiting,
        it is immediately replaced with this newer frame, dropping the stale frame.
        """
        self._latest_payload = (frame_id, image_bytes, time.perf_counter())
        self._has_new_frame.set()

    async def _process_loop(self) -> None:
        """Continuous consumer loop offloading heavy CV inference to thread pool."""
        while self._is_running:
            await self._has_new_frame.wait()
            self._has_new_frame.clear()

            if not self._is_running or self._latest_payload is None:
                continue

            # Grab current latest frame atomically
            frame_id, img_bytes, received_time = self._latest_payload
            self._latest_payload = None

            try:
                # Offload synchronous CPU/GPU CV inference to worker thread so event loop remains responsive
                result = await asyncio.to_thread(self._process_single_frame, frame_id, img_bytes, received_time)
                
                if result and self._result_callback:
                    await self._result_callback(result)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in vision pipeline processing loop: {e}", exc_info=True)

    def _process_single_frame(
        self, frame_id: int, image_bytes: bytes, received_time: float
    ) -> Optional[FrameDetectionResult]:
        """Synchronous frame processing (decoding, detection, OCR, tracking, fusion)."""
        start_time = time.perf_counter()

        # 1. Fast binary decoding
        frame = decode_image_bytes(image_bytes)
        if frame is None:
            logger.warning(f"Frame {frame_id} could not be decoded.")
            return None

        # 2. Object detection (YOLO)
        raw_objects = []
        if settings.object_detection_enabled and self.detector:
            raw_objects = self.detector.detect(frame)

        # 3. OCR (Text recognition with candidate regions & throttling)
        raw_text = []
        ran_ocr = False
        if settings.ocr_enabled and self.ocr:
            raw_text, ran_ocr = self.ocr.extract_text(frame)
            if ran_ocr:
                self.ocr_fps_meter.tick()

        # 4. Temporal tracking & stabilization (anti-flicker)
        stabilized_objects = self.tracker.update_objects(raw_objects)
        stabilized_text = self.tracker.update_text(raw_text)

        # 5. Timing and metrics
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self.latency_tracker.record(elapsed_ms)
        inf_fps = self.inference_fps_meter.tick()

        telemetry = {
            "inference_fps": round(inf_fps, 1),
            "ocr_fps": round(self.ocr_fps_meter.fps, 1),
            "avg_latency_ms": round(self.latency_tracker.average_ms, 1),
        }

        # 6. Detection fusion
        return fuse_detections(
            frame_id=frame_id,
            objects=stabilized_objects,
            text=stabilized_text,
            processing_ms=elapsed_ms,
            telemetry=telemetry,
        )
