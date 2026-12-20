"""FastAPI application entry point for VisionExtract."""

import asyncio
import logging
import os
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.pipeline import VisionPipeline
from backend.vision.detector import YOLOObjectDetector
from backend.vision.ocr import VisionOCR
from backend.vision.tracker import DetectionTracker

# Setup structured logging
logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("visionextract")

# Global singleton vision models to avoid reloading weights per WebSocket connection
global_detector: Optional[YOLOObjectDetector] = None
global_ocr: Optional[VisionOCR] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for application startup and shutdown."""
    global global_detector, global_ocr
    logger.info("Initializing VisionExtract application...")

    try:
        # Pre-load and warm up models
        if settings.object_detection_enabled:
            global_detector = YOLOObjectDetector()
            global_detector.warmup()

        if settings.ocr_enabled:
            global_ocr = VisionOCR()

        logger.info("Vision models successfully primed.")
    except Exception as e:
        logger.error(f"Error initializing vision models: {e}", exc_info=True)

    yield

    logger.info("VisionExtract application shutting down.")


app = FastAPI(
    title="VisionExtract",
    description="Continuous Live Camera Stream with Real-time YOLO & OCR Inference",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware with explicit env-driven allowlist (never wildcard + credentials)
_default_origins = "http://localhost:8000,http://127.0.0.1:8000"
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]
_allow_credentials = "*" not in _allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/api/health")
async def health_check():
    """Health check endpoint returning system status and model readiness."""
    return {
        "status": "online",
        "timestamp": time.time(),
        "models": {
            "object_detection": settings.object_detection_enabled and global_detector is not None,
            "ocr": settings.ocr_enabled and global_ocr is not None,
            "yolo_model": settings.model_path,
        },
        "config": {
            "inference_fps": settings.inference_fps,
            "ocr_fps": settings.ocr_fps,
            "frame_width": settings.frame_width,
            "frame_height": settings.frame_height,
            "jpeg_quality": settings.jpeg_quality,
        },
    }


@app.websocket("/ws/vision")
async def websocket_vision_endpoint(websocket: WebSocket):
    """Primary WebSocket endpoint for real-time video frame inference.

    Receives binary image frames from browser canvas sampler and returns JSON detections.
    """
    await websocket.accept()
    logger.info(f"Client connected to /ws/vision: {websocket.client}")

    # Each client gets its own tracker instance for persistent temporal continuity
    client_tracker = DetectionTracker()
    pipeline = VisionPipeline(
        detector=global_detector,
        ocr=global_ocr,
        tracker=client_tracker,
    )

    async def send_result(result):
        """Callback to transmit inference result back to the browser."""
        try:
            # Model dump matches requested format
            await websocket.send_json(result.model_dump())
        except Exception as e:
            logger.debug(f"Failed sending detection result to client: {e}")

    # Start the worker task
    await pipeline.start(send_result)
    frame_counter = 0

    try:
        while True:
            # Receive message (binary frame or JSON command)
            message = await websocket.receive()

            if "bytes" in message and message["bytes"]:
                raw_bytes = message["bytes"]
                frame_counter += 1
                frame_id = frame_counter
                img_data = raw_bytes

                # Check if first 4 bytes encode a big-endian uint32 frame_id
                # (if not starting with JPEG 0xFFD8 or WebP 'RIFF' magic)
                if len(raw_bytes) > 4:
                    if raw_bytes[:2] != b"\xff\xd8" and raw_bytes[:4] != b"RIFF":
                        try:
                            hdr_id = struct.unpack("!I", raw_bytes[:4])[0]
                            # Check if rest is image bytes
                            if len(raw_bytes) > 8 and (raw_bytes[4:6] == b"\xff\xd8" or raw_bytes[4:8] == b"RIFF"):
                                frame_id = hdr_id
                                img_data = raw_bytes[4:]
                        except Exception:
                            pass

                # Submit frame to pipeline using latest-frame-wins scheduler
                pipeline.submit_frame(frame_id, img_data)

            elif "text" in message and message["text"]:
                # Handle control messages (ping, config adjustments)
                import json
                try:
                    payload = json.loads(message["text"])
                    action = payload.get("action")
                    if action == "ping":
                        await websocket.send_json({
                            "type": "pong",
                            "timestamp": time.time(),
                            "client_time": payload.get("timestamp"),
                        })
                    elif action == "reset_tracker":
                        client_tracker.object_tracks.clear()
                        client_tracker.text_tracks.clear()
                        await websocket.send_json({"type": "tracker_reset", "status": "ok"})
                except Exception as e:
                    logger.warning(f"Error handling WebSocket text command: {e}")

    except WebSocketDisconnect:
        logger.info(f"Client disconnected from /ws/vision: {websocket.client}")
    except Exception as e:
        logger.error(f"Unexpected WebSocket error: {e}", exc_info=True)
    finally:
        await pipeline.stop()


# Frontend static files mounting
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_index():
        """Serve the frontend single-page application."""
        index_file = frontend_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse({"message": "VisionExtract API running. Frontend index.html not found."}, status_code=404)
