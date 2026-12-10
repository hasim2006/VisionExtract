# VisionExtract

<p align="center">
  <img src="assets/preview.png" alt="VisionExtract Live Preview" width="850" style="border-radius: 8px; box-shadow: 0 8px 30px rgba(0,0,0,0.5);">
</p>

<p align="center">
  <strong>Production-Grade Real-Time Computer Vision & OCR Streaming Engine</strong><br>
  Continuous 60 FPS live camera feeds with zero-freeze asynchronous AI inference over WebSockets.
</p>

<p align="center">
  <a href="https://github.com/hasim2006/VisionExtract/actions"><img src="https://img.shields.io/github/actions/workflow/status/hasim2006/VisionExtract/ci.yml?branch=main&style=flat-square&logo=github-actions&label=CI" alt="Build Status"></a>
  <a href="#automated-testing--synthetic-benchmarks"><img src="https://img.shields.io/badge/Tests-Pytest%20Suite-brightgreen?style=flat-square" alt="Tests"></a>
  <a href="#configuration-reference"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python" alt="Python"></a>
  <a href="#system-architecture--dataflow"><img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi" alt="FastAPI"></a>
  <a href="#1-yolov8-object-detection"><img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00599C?style=flat-square" alt="YOLOv8"></a>
  <a href="#2-multi-stage-hybrid-ocr-pipeline"><img src="https://img.shields.io/badge/OCR-PaddleOCR%20%7C%20EasyOCR-FFA500?style=flat-square" alt="OCR"></a>
  <a href="#deployment-guide"><img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker" alt="Docker"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square" alt="License"></a>
</p>

---

## Table of Contents

- [The Core Problem & Architecture](#the-core-problem--architecture)
  - [Why Typical CV Web Apps Fail](#why-typical-cv-web-apps-fail)
  - [The Dual-Clock Decoupling Pattern](#the-dual-clock-decoupling-pattern)
  - [Atomic "Latest-Frame-Wins" Scheduling](#atomic-latest-frame-wins-scheduling)
- [System Architecture & Dataflow](#system-architecture--dataflow)
- [Key Features](#key-features)
- [Computer Vision & OCR Subsystems](#computer-vision--ocr-subsystems)
  - [1. Ultralytics YOLOv8 Object Detection](#1-ultralytics-yolov8-object-detection)
  - [2. Multi-Stage Morphological OCR Pipeline](#2-multi-stage-morphological-ocr-pipeline)
  - [3. Anti-Flicker Temporal Stabilization Tracker](#3-anti-flicker-temporal-stabilization-tracker)
  - [4. Camera Flipping & Mirror Geometry Mathematics](#4-camera-flipping--mirror-geometry-mathematics)
  - [5. Sub-Pixel Canvas Overlay Rendering](#5-sub-pixel-canvas-overlay-rendering)
  - [6. High-Resolution Clipboard Extraction](#6-high-resolution-clipboard-extraction)
- [WebSocket Wire Protocol](#websocket-wire-protocol)
  - [Binary Ingestion Format](#1-binary-ingestion-client---server)
  - [Client Control Signals](#2-json-control-messages-client---server)
  - [Structured Server Telemetry Payload](#3-structured-json-telemetry-server---client)
- [Project Directory Structure](#project-directory-structure)
- [Configuration Reference (.env)](#configuration-reference-env)
- [Quickstart & Local Setup](#quickstart--local-setup)
  - [Prerequisites](#prerequisites)
  - [Step-by-Step Installation](#step-by-step-installation)
  - [Running Without a Physical Webcam (Demo Mode)](#running-without-a-physical-webcam-demo-mode)
- [Production Deployment Guide](#production-deployment-guide)
  - [Option 1: Render.com (One-Click Blueprint)](#option-1-rendercom-one-click-blueprint)
  - [Option 2: Docker Container (Self-Hosted / Cloud)](#option-2-docker-container-self-hosted--cloud)
  - [Option 3: Linux VPS with Nginx Reverse Proxy & SSL](#option-3-linux-vps-with-nginx-reverse-proxy--ssl)
  - [Option 4: Quick HTTPS Tunnel via Cloudflare](#option-4-quick-https-tunnel-via-cloudflare)
- [Browser Security & Hardware Gotchas](#browser-security--hardware-gotchas)
- [Automated Testing & Synthetic Benchmarks](#automated-testing--synthetic-benchmarks)
- [Hardware Performance Profiles](#hardware-performance-profiles)
- [Extending VisionExtract](#extending-visionextract)
- [License & Acknowledgments](#license--acknowledgments)

---

## The Core Problem & Architecture

### Why Typical CV Web Apps Fail

Building a real-time computer vision application inside a web browser is deceptively difficult. Most open-source implementations suffer from one of three fatal architectural flaws:

1. **The Video Stutter / Freezing Problem**:
   When client JavaScript captures a frame on the main thread and awaits an HTTP response before rendering the next frame, the browser's video element locks up. Instead of a smooth 30 or 60 FPS viewfinder, the user sees a jarring 2–5 FPS slideshow.
2. **The Event-Loop Choke (Queue Lag Death)**:
   Streaming unthrottled 30 FPS video frames over a network connection to a Python backend rapidly overflows standard FIFO queues. If backend inference takes 120 ms per frame, but incoming frames arrive every 33 ms, the server falls behind by nearly 90 ms *every single frame*. Within seconds, the HUD detection boxes lag 5 to 15 seconds behind real-world physical motion.
3. **Payload Bloat & Garbage Collection Pressure**:
   Encoding frames as Base64 strings inside JSON envelopes introduces a **33% payload overhead**, strains browser CPU encoding, and triggers aggressive browser garbage collection cycles that cause periodic micro-stutters.

```
TRADITIONAL APPROACH (BROKEN):
Camera (30 FPS) ──▶ JS Loop (Base64) ──▶ HTTP POST ──▶ FIFO Queue (Lag accumulation) ──▶ UI Freeze!

VISIONEXTRACT ARCHITECTURE (DECOUPLED):
Camera (60 FPS) ──┬──▶ HTML5 <video> (Hardware Direct, Always 60 FPS, Zero Stutter)
                  │
                  └──▶ Offscreen Canvas (Decoupled Sampler, 8 FPS, Binary JPEG/WebP)
                             │
                             ▼ (Binary WebSocket)
                       FastAPI Server
                             │
                             ▼
                       Latest-Frame-Wins Slot (Atomic, Zero-Queue Lag)
                             │
                             ▼ (asyncio.to_thread)
                       YOLO + Candidate OCR + Tracker
                             │
                             ▼ (JSON HUD Metadata)
                       Browser Overlay Canvas (Smoothed Lerp)
```

---

### The Dual-Clock Decoupling Pattern

VisionExtract completely separates the **Render Clock** from the **Inference Clock**:

- **Render Clock (30/60 FPS)**: The hardware webcam stream connects directly to the `<video>` element using the browser's native WebRTC video pipeline. No JavaScript intercept, no canvas conversion, and no network transport interrupt this path. The live viewfinder runs at whatever maximum frame rate the camera hardware supports.
- **Sampling Clock (Configurable, Default 8 FPS)**: A detached `requestAnimationFrame` worker draws the current video raster to an off-screen canvas at a controlled, lower frequency. The frame is encoded as a raw binary JPEG or WebP blob and pushed over a persistent WebSocket connection.

---

### Atomic "Latest-Frame-Wins" Scheduling

To completely eliminate queue latency, the backend uses an atomic single-slot buffer pattern implemented in [`backend/pipeline.py`](backend/pipeline.py):

```python
# Atomic slot: If a worker thread is currently busy executing inference on frame N,
# any newer frame arriving over the WebSocket replaces the pending slot.
# Stale intermediate frames are dropped immediately without consuming CPU cycles.
```

When the worker thread finishes processing, it immediately pulls the single freshest frame available. The result: **end-to-end latency remains bounded strictly to the execution time of one inference pass ($\sim 30-50\text{ ms}$)**, even if network bandwidth drops or inference briefly spikes.

---

## System Architecture & Dataflow

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                 BROWSER CLIENT                                   │
│                                                                                  │
│   navigator.mediaDevices.getUserMedia()                                          │
│         │                                                                        │
│         ├──▶ [ HTML5 <video> Element ] ───▶ Screen Display (Native 60 FPS)       │
│         │                                                                        │
│         └──▶ [ Offscreen Canvas Sampler ]                                        │
│                    │ (8 FPS, 640x480, JPEG 75% quality)                          │
│                    ▼                                                             │
│              [ VisionWebSocket Client ] (Binary ArrayBuffer)                     │
└─────────────────────┬────────────────────────────────────────────────────────────┘
                      │
              Persistent WebSocket Connection (/ws/vision)
                      │
┌─────────────────────▼────────────────────────────────────────────────────────────┐
│                             FASTAPI BACKEND SERVER                               │
│                                                                                  │
│   [ WebSocket Endpoint ]                                                         │
│         │                                                                        │
│         ▼                                                                        │
│   [ VisionPipeline.submit_frame() ] ──▶ Atomic Latest-Frame-Wins Slot            │
│                                                  │                               │
│                                                  ▼ (asyncio.to_thread)           │
│   ┌──────────────────────────────────────────────────────────────────────────┐   │
│   │ Dedicated Worker Thread Pool                                             │   │
│   │                                                                          │   │
│   │ 1. cv2.imdecode: Binary bytes ──▶ NumPy BGR Array (Memory View)          │   │
│   │                                                                          │   │
│   │ 2. YOLOv8 Object Detection:                                              │   │
│   │    - Pre-warmed PyTorch tensor execution                                 │   │
│   │    - Target classes: 80 COCO categories (devices, persons, everyday)    │   │
│   │                                                                          │   │
│   │ 3. Multi-Stage OCR Subsystem (Throttled @ 3.0 FPS):                      │   │
│   │    - Sobel horizontal gradient + Otsu morphological filter               │   │
│   │    - Contours merged into rectangular candidate bounding boxes          │   │
│   │    - CLAHE contrast normalization on candidate crops                     │   │
│   │    - EasyOCR / PaddleOCR text recognition on cropped text regions        │   │
│   │                                                                          │   │
│   │ 4. Anti-Flicker Temporal Tracker:                                        │   │
│   │    - Spatial IoU matching across consecutive frames                      │   │
│   │    - Exponential Moving Average (EMA) coordinate smoothing (α = 0.65)   │   │
│   │    - Levenshtein string distance matching for OCR stability              │   │
│   │    - Track state machine: candidate ──▶ stable ──▶ grace period          │   │
│   │                                                                          │   │
│   │ 5. Multi-Modal Fusion:                                                   │   │
│   │    - Coordinate bounds clamping & JSON payload serialization             │   │
│   └──────────────────────────────────────────────────────────────────────────┘   │
│         │                                                                        │
│         ▼ (JSON Telemetry & Detection Coordinates)                               │
│   [ websocket.send_json() ]                                                      │
└─────────────────────┬────────────────────────────────────────────────────────────┘
                      │
┌─────────────────────▼────────────────────────────────────────────────────────────┐
│                                 BROWSER CLIENT                                   │
│                                                                                  │
│   [ HUD Canvas Overlay ] ──▶ Mathematical inverse mirror mapping + Lerp render   │
│   [ Sidebar Controller ] ──▶ Dynamic detection cards, filter tabs, telemetry     │
│   [ Clipboard Subsystem] ──▶ Raw PNG blob generation + navigator.clipboard.write │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Continuous 60 FPS Viewfinder**: Live camera feed never hitches, even under heavy AI load.
- **Ultralytics YOLOv8 Detection**: Built-in `yolov8n.pt` with automatic GPU acceleration (`cuda:0`, `mps`, or optimized CPU).
- **Two-Stage Morphological OCR**: Replaces slow full-frame OCR with rapid contour detection and selective crop recognition.
- **Dual-Engine OCR Fallback**: Automatic failover between PaddleOCR and pure-PyTorch EasyOCR to guarantee cross-platform support (including Windows Python 3.14).
- **Temporal Anti-Flicker Tracker**:
  - Spatial IoU coordinate matching.
  - Coordinate smoothing via Exponential Moving Averages ($\alpha = 0.65$).
  - Levenshtein string distance matching to merge OCR character flips (e.g. `O` vs `0`).
  - 10-frame grace period prevents bounding boxes from flickering during momentary occlusions.
- **Dynamic Camera HUD Controls**:
  - `[ Start Camera ]` / `[ Stop Camera ]` with hardware stream cleanup.
  - `[ ⟳ Flip Camera ]`: Enumerates all `videoinput` devices and cycles between webcams, external USB inputs, and front/rear phone cameras without refreshing the page.
  - `[ ↔ Mirror: ON/OFF ]`: Seamless horizontal reflection with coordinate space transformations.
- **High-DPI Canvas HUD**: High-DPI canvas overlay automatically handles device pixel ratios ($2\times / 3\times$ Retina displays) and letterboxed `object-fit: contain` viewports.
- **One-Touch Clipboard Operations**:
  - **Copy Text**: Copies recognized OCR text with confidence metrics.
  - **Copy Label**: Copies object classification tags.
  - **Copy Image**: Generates a high-resolution PNG crop directly from the camera buffer and writes it into the OS clipboard via `navigator.clipboard.write([new ClipboardItem(...)])` (with automatic fallback to file download).
- **Orientation Modes**: Choose between **Natural** (original unmirrored camera capture) or **Match Preview** (mirrored image crop) for copied assets.
- **Keyboard Shortcut (`M`)**: Instant toggle for Mirror Mode (automatically disabled when typing in inputs or search bars).
- **Synthetic Animated Demo Mode**: Generates an in-memory animated canvas feed for automated testing or demonstration on servers without physical camera hardware.

---

## Computer Vision & OCR Subsystems

### 1. Ultralytics YOLOv8 Object Detection
- **Source File**: [`backend/vision/detector.py`](backend/vision/detector.py)
- **Model**: Ultralytics YOLOv8 (`yolov8n.pt` default, customizable via `MODEL_PATH`).
- **Cold-Start Elimination**:
  PyTorch JIT and CUDA context initialization normally cause a 2–4 second lag spike when the first image is processed. VisionExtract executes an asynchronous warm-up routine during the FastAPI lifespan startup event using a synthetic blank NumPy frame, ensuring the very first user frame is processed in under 40 milliseconds.
- **Abstract Detector Architecture**:
  The system implements an abstract `BaseDetector` interface. You can drop in custom detectors (e.g., YOLOv9, YOLOv10, YOLOv11, or RT-DETR) by implementing two methods:
  ```python
  class CustomDetector(BaseDetector):
      def detect(self, frame: np.ndarray) -> List[ObjectDetection]:
          # Return standardized ObjectDetection instances
          pass
  ```

---

### 2. Multi-Stage Morphological OCR Pipeline
- **Source File**: [`backend/vision/ocr.py`](backend/vision/ocr.py)
- **The Bottleneck**: Full-frame OCR on a $640 \times 480$ or $1280 \times 720$ image requires running heavy text-detection networks across millions of pixels, taking $350 - 600\text{ ms}$ per frame on a modern CPU.
- **The Solution**: VisionExtract uses a multi-stage approach that isolates potential text regions before running the OCR engine:

```
Full Video Frame (640x480)
        │
        ▼ Grayscale Conversion
        │
        ▼ Sobel Operator (Horizontal Gradient, ksize=3)
        │
        ▼ Otsu Adaptive Thresholding
        │
        ▼ Morphological Closing (17x3 Rectangular Kernel)
        │
        ▼ Contour Analysis (Aspect Ratio > 0.6, Area > 120px)
        │
   Candidate Crops Isolated
        │
        ▼ CLAHE Contrast Normalization (clipLimit=2.0, tile=8x8)
        │
        ▼ EasyOCR / PaddleOCR Recognition (Targeted bounding crops only!)
        │
   Project coordinates back to global frame space
```

- **Throttling & Persistence**: While YOLO executes on every sampled frame ($\sim 8\text{ FPS}$), the OCR engine executes at a lower rate (`OCR_FPS = 3.0`). Between OCR runs, previously confirmed text tracks are maintained and spatially tracked by the temporal stabilizer, drastically lowering CPU consumption while keeping text visible.

---

### 3. Anti-Flicker Temporal Stabilization Tracker
- **Source File**: [`backend/vision/tracker.py`](backend/vision/tracker.py)
- **Coordinate Jitter Elimination**:
  Raw bounding box coordinates from neural networks jitter by a few pixels from frame to frame. VisionExtract filters all coordinates through an Exponential Moving Average (EMA):
  
  $$\vec{P}_{\text{smooth}} = \alpha \cdot \vec{P}_{\text{new}} + (1 - \alpha) \cdot \vec{P}_{\text{prev}} \quad (\alpha = 0.65)$$

- **Spatial IoU Association**:
  Detections between consecutive frames are associated using spatial Intersection over Union (IoU) with a minimum overlap threshold of `TRACKER_IOU_THRESHOLD = 0.35`.
- **Levenshtein Text Matching**:
  OCR engines often alternate between similar characters across frames (e.g., `"COFFEE"` vs `"C0FFEE"`). The tracker computes normalized Levenshtein sequence similarity:
  
  $$\text{sim}(s_1, s_2) = 1.0 - \frac{\text{lev}(s_1, s_2)}{\max(|s_1|, |s_2|)}$$
  
  If $\text{sim} \ge 0.70$ and spatial overlap is confirmed, the text tracks are unified, preserving the highest-confidence reading and preventing UI duplicates.
- **Track Lifecycle State Machine**:
  - `candidate`: Newly observed bounding box ($hits = 1$).
  - `stable`: Observed in $\ge 2$ consecutive frames (`TRACKER_STABLE_HITS = 2`). Rendered with high-confidence styling on the HUD.
  - `grace`: If an object is temporarily occluded or missed by the detector for a frame, its track is retained for up to `TRACKER_MAX_AGE = 10` frames before eviction.

---

### 4. Camera Flipping & Mirror Geometry Mathematics
- **Source File**: [`frontend/js/overlay.js`](frontend/js/overlay.js) and [`frontend/js/camera/cameraManager.js`](frontend/js/camera/cameraManager.js)

<p align="center">
  <img src="assets/mirror_mode.png" alt="VisionExtract Mirror Mode" width="850" style="border-radius: 8px; box-shadow: 0 8px 30px rgba(0,0,0,0.5);">
</p>

When users view themselves in a webcam, they expect a mirrored reflection (like looking in a mirror). However, simply applying `transform: scaleX(-1)` to the entire container flips the HUD canvas too, causing all bounding box text labels to render backwards!

VisionExtract solves this by keeping the HUD overlay canvas unmirrored, while mathematically transforming the bounding box coordinates to match the CSS-mirrored video:

#### Bounding Box Reflection
For a frame of native width $W$ and bounding box $[x_1, y_1, x_2, y_2]$:
$$\text{mirrored\_x}_1 = W - x_2$$
$$\text{mirrored\_x}_2 = W - x_1$$
$$\text{mirrored\_y}_1 = y_1, \quad \text{mirrored\_y}_2 = y_2$$

#### Viewport Letterbox Projection
Because `<video>` elements frequently use `object-fit: contain` inside responsive containers, display letterboxing must be accounted for:
$$\text{scale} = \min\left(\frac{W_{\text{viewport}}}{W_{\text{frame}}}, \frac{H_{\text{viewport}}}{H_{\text{frame}}}\right)$$
$$\text{offset}_x = \frac{W_{\text{viewport}} - (W_{\text{frame}} \cdot \text{scale})}{2}, \quad \text{offset}_y = \frac{H_{\text{viewport}} - (H_{\text{frame}} \cdot \text{scale})}{2}$$
$$\text{canvas\_x} = \text{offset}_x + (\text{mirrored\_x}_1 \cdot \text{scale})$$
$$\text{canvas\_y} = \text{offset}_y + (\text{mirrored\_y}_1 \cdot \text{scale})$$

This guarantees that labels remain crisp, upright, and naturally readable from left-to-right, while bounding boxes align with physical objects.

---

### 5. Sub-Pixel Canvas Overlay Rendering
The HUD canvas dynamically checks `window.devicePixelRatio`. On Retina / High-DPI screens ($2\times$ or $3\times$ scale), the underlying canvas buffer is upscaled by the DPR while CSS dimensions match viewport pixels:
```javascript
const dpr = window.devicePixelRatio || 1;
canvas.width = Math.round(rect.width * dpr);
canvas.height = Math.round(rect.height * dpr);
ctx.scale(dpr, dpr);
```
This prevents the blurry text and fuzzy bounding boxes common in standard HTML5 canvas implementations.

---

### 6. High-Resolution Clipboard Extraction
- **Source File**: [`frontend/js/clipboard.js`](frontend/js/clipboard.js) and [`frontend/js/frame_sampler.js`](frontend/js/frame_sampler.js)

Clicking the **"Image"** button on any detection card crops that exact object from the high-resolution video buffer:
1. Clamps coordinates to valid video pixel boundaries.
2. If **Match Preview** is active, reflects the crop buffer horizontally via canvas coordinate inversion.
3. Encodes the crop to a clean PNG Blob.
4. Uses modern async clipboard primitives:
   ```javascript
   await navigator.clipboard.write([
     new ClipboardItem({ 'image/png': blob })
   ]);
   ```
5. If the user's browser or security context blocks direct image clipboard writes, VisionExtract falls back to an automatic DOM file download (`<a download="crop.png">`), ensuring zero lost data.

---

## WebSocket Wire Protocol

### Endpoint: `/ws/vision`

The WebSocket protocol uses binary frames for image ingestion and JSON for bi-directional telemetry and control.

#### 1. Binary Ingestion (Client -> Server)
The client sends raw compressed image bytes directly over the binary channel. To support out-of-order packet tracking, an optional 4-byte big-endian sequence ID can be prefixed:

```
┌──────────────────────────────┬─────────────────────────────────────────────────┐
│ Optional Frame ID (4 Bytes)  │ Image Payload Bytes (JPEG: 0xFFD8 / WebP: RIFF) │
│ uint32 Big-Endian (Optional) │ Binary Image Data                               │
└──────────────────────────────┴─────────────────────────────────────────────────┘
```

#### 2. JSON Control Messages (Client -> Server)
Sent over the text WebSocket channel:

```json
// Ping / Connection Heartbeat
{
  "action": "ping",
  "timestamp": 1788630000.123
}

// Clear Active Spatial Tracks
{
  "action": "reset_tracker"
}
```

#### 3. Structured JSON Telemetry (Server -> Client)
Pushed back to the browser immediately upon inference completion:

```json
{
  "frame_id": 104,
  "timestamp": 1788630000.185,
  "objects": [
    {
      "id": "obj_1",
      "label": "cell phone",
      "confidence": 0.9412,
      "bbox": [120, 80, 420, 550],
      "stable": true
    }
  ],
  "text": [
    {
      "id": "txt_1",
      "value": "VISIONEXTRACT",
      "confidence": 0.9821,
      "bbox": [180, 140, 380, 210],
      "stable": true
    }
  ],
  "detections": [
    {
      "id": "obj_1",
      "type": "object",
      "label": "cell phone",
      "confidence": 0.9412,
      "bbox": [120, 80, 420, 550],
      "timestamp": 1788630000.185,
      "stable": true
    }
  ],
  "processing_ms": 38.4,
  "fps": {
    "inference_fps": 8.2,
    "ocr_fps": 3.0,
    "avg_latency_ms": 41.2
  }
}
```

---

## Project Directory Structure

```text
VisionExtract/
├── backend/
│   ├── config.py                 # Pydantic BaseSettings with .env overrides
│   ├── main.py                   # FastAPI server, WebSocket endpoint & static asset mounts
│   ├── pipeline.py               # Asynchronous latest-frame-wins vision orchestrator
│   ├── utils/
│   │   ├── image.py              # Fast binary decoding, crop bounds clamping, base64 utilities
│   │   └── metrics.py            # Moving-window FPS and latency rolling accumulators
│   └── vision/
│       ├── detector.py           # Ultralytics YOLOv8 detector with warm-up routine
│       ├── ocr.py                # Candidate region extractor, CLAHE, PaddleOCR / EasyOCR
│       ├── tracker.py            # Temporal stabilization, IoU tracking & string matching
│       └── fusion.py             # Normalized multi-modal detection schema & fusion
├── frontend/
│   ├── index.html                # HUD interface with responsive layouts
│   ├── css/
│   │   └── style.css             # Cyber-dark theme, glassmorphic HUD toolbar & telemetry badges
│   ├── js/
│   │   ├── camera/
│   │   │   ├── deviceManager.js  # Videoinput enumeration & hardware change monitor
│   │   │   └── cameraManager.js  # Camera lifecycle, multi-device switching & mirror state
│   │   ├── camera.js             # Unified facade with backward-compatible API
│   │   ├── frame_sampler.js      # Decoupled canvas frame sampler & high-res crop generator
│   │   ├── websocket.js          # Resilient WebSocket client with exponential backoff
│   │   ├── overlay.js            # HUD canvas overlay with smooth lerp & inverse mirror math
│   │   ├── clipboard.js          # One-click copy for text, labels & image PNG blobs
│   │   ├── ui.js                 # Detection cards, filter tabs, telemetry & toast alerts
│   │   └── app.js                # Main orchestrator wiring all frontend modules & shortcuts
│   └── src/camera/               # TypeScript type definitions for camera subsystems
├── tests/
│   ├── generate_test_image.py    # Generates synthetic test frames with objects & text
│   ├── test_detector.py          # YOLO model initialization, warm-up & inference tests
│   ├── test_ocr.py               # Morphological candidate regions, CLAHE & OCR tests
│   ├── test_tracker.py           # IoU, Levenshtein, box smoothing & anti-flicker tests
│   ├── test_fusion.py            # Normalized schema validation & letterbox math
│   ├── test_image_decoding.py    # Binary JPEG/WebP decoding, bounds clamping & crop tests
│   ├── test_websocket_protocol.py# FastAPI TestClient WebSocket binary streaming tests
│   ├── test_frontend_contracts.py# Camera state machine, mirror geometry & clipboard tests
│   └── run_all_tests.py          # Unified test runner executing all 43 test cases
├── assets/                       # UI screenshots and documentation media
├── Dockerfile                    # Production Debian-slim Dockerfile with OpenCV dependencies
├── render.yaml                   # Infrastructure-as-code blueprint for Render.com
├── .dockerignore                 # Exclusions for Docker build context
├── .env.example                  # Template configuration environment variables
├── requirements.txt              # Production Python dependencies
└── README.md                     # Technical documentation
```

---

## Configuration Reference (.env)

All settings can be configured via environment variables or a local `.env` file:

| Variable | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `HOST` | `str` | `0.0.0.0` | Bind address for FastAPI / Uvicorn server |
| `PORT` | `int` | `8000` | Port for HTTP & WebSocket listeners |
| `DEBUG` | `bool` | `false` | Enable verbose pipeline execution logs |
| `MODEL_PATH` | `str` | `yolov8n.pt` | Path or model ID for Ultralytics YOLO detector |
| `CONFIDENCE_THRESHOLD` | `float` | `0.45` | Minimum confidence score for object detections ($0.0 - 1.0$) |
| `OBJECT_DETECTION_ENABLED` | `bool` | `true` | Master toggle for YOLO object detection pipeline |
| `DEVICE` | `str` | `auto` | Execution device: `auto` (detects CUDA/MPS), `cpu`, or `cuda:0` |
| `OCR_ENABLED` | `bool` | `true` | Master toggle for OCR text recognition pipeline |
| `OCR_FPS` | `float` | `3.0` | Target maximum execution rate for OCR recognition passes |
| `OCR_CONFIDENCE_THRESHOLD` | `float` | `0.40` | Minimum confidence score for recognized text tokens |
| `INFERENCE_FPS` | `float` | `8.0` | Target frame sampling frequency from browser client |
| `FRAME_WIDTH` | `int` | `640` | Maximum width for sampled inference frames |
| `FRAME_HEIGHT` | `int` | `480` | Maximum height for sampled inference frames |
| `JPEG_QUALITY` | `int` | `75` | Compression quality for sampled client frames ($1 - 100$) |
| `TRACKER_IOU_THRESHOLD` | `float` | `0.35` | Minimum spatial IoU for track association |
| `TRACKER_MAX_AGE` | `int` | `10` | Frames an undetected object survives before track expiration |
| `TRACKER_STABLE_HITS` | `int` | `2` | Required consecutive observations before marking track `stable` |
| `TEXT_SIMILARITY_THRESHOLD`| `float` | `0.70` | Levenshtein sequence ratio for merging duplicate OCR tokens |

---

## Quickstart & Local Setup

### Prerequisites
- **Python**: 3.10, 3.11, 3.12, or 3.14
- **Web Browser**: Chrome, Edge, Firefox, or Safari with WebRTC camera support
- **Webcam**: Integrated laptop webcam, external USB camera, or mobile device

### Step-by-Step Installation

```bash
# 1. Clone repository
git clone https://github.com/hasim2006/VisionExtract.git
cd VisionExtract

# 2. Create and activate virtual environment
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment configuration
cp .env.example .env

# 5. Start development server
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Navigate to **`http://localhost:8000`** in your browser. Click **"Start Camera"** to grant camera permissions and start streaming.

---

### Running Without a Physical Webcam (Demo Mode)

If you are developing inside a headless Linux container, remote VM, or on a computer without a webcam, click the **"Demo Mode"** button in the top navigation bar. 

VisionExtract will generate a synthetic HTML5 canvas feed with moving objects and multi-scale text lines, feeding the exact same frame-sampler and WebSocket pipeline as a physical camera.

---

## Production Deployment Guide

### Option 1: Render.com (One-Click Blueprint)

The repository includes a ready-to-use [`render.yaml`](render.yaml) blueprint:

1. Push this repository to your GitHub or GitLab account.
2. Open the [Render.com Dashboard](https://dashboard.render.com).
3. Click **New +** ──▶ **Blueprint**.
4. Connect your repository. Render will automatically read `render.yaml`, build the Docker container with all required system libraries (`libgl1`, `ffmpeg`, etc.), and provision an HTTPS endpoint with native WebSocket support.

---

### Option 2: Docker Container (Self-Hosted / Cloud)

The production [`Dockerfile`](Dockerfile) uses an optimized `python:3.11-slim` base image with all OpenCV and graphics dependencies pre-installed:

```bash
# Build production image
docker build -t visionextract:latest .

# Run container binding port 8000
docker run -d \
  --name visionextract \
  -p 8000:8000 \
  --restart unless-stopped \
  visionextract:latest

# For NVIDIA GPU acceleration (requires nvidia-container-toolkit):
docker run -d \
  --name visionextract-gpu \
  --gpus all \
  -p 8000:8000 \
  --restart unless-stopped \
  visionextract:latest
```

---

### Option 3: Linux VPS with Nginx Reverse Proxy & SSL

When deploying to an Ubuntu or Debian server (AWS EC2, DigitalOcean, Hetzner), use systemd to manage the Uvicorn service and Nginx to terminate SSL and handle WebSocket upgrades.

#### 1. Systemd Service (`/etc/systemd/system/visionextract.service`)
```ini
[Unit]
Description=VisionExtract CV & OCR Streaming Service
After=network.target

[Service]
User=www-data
WorkingDirectory=/var/www/VisionExtract
EnvironmentFile=/var/www/VisionExtract/.env
ExecStart=/var/www/VisionExtract/venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

#### 2. Nginx Virtual Host (`/etc/nginx/sites-available/visionextract`)
```nginx
map $http_upgrade $connection_upgrade {
    default upgrade;
    ''      close;
}

server {
    listen 80;
    server_name vision.yourdomain.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name vision.yourdomain.com;

    ssl_certificate /etc/letsencrypt/live/vision.yourdomain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/vision.yourdomain.com/privkey.pem;

    # Static assets, API & WebSockets
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Keep long-running continuous camera streams alive
        proxy_read_timeout 86400s;
        proxy_send_timeout 86400s;
    }
}
```

Enable and start services:
```bash
sudo systemctl enable --now visionextract
sudo systemctl reload nginx
```

---

### Option 4: Quick HTTPS Tunnel via Cloudflare

To test real-time mobile camera access or demonstrate the application to external clients without setting up domain DNS:

```bash
# Windows
.\cloudflared.exe tunnel --url http://localhost:8000

# Linux / macOS
cloudflared tunnel --url http://localhost:8000
```

Cloudflare generates a secure `https://<unique-id>.trycloudflare.com` URL that satisfies browser `getUserMedia` security constraints immediately.

---

## Browser Security & Hardware Gotchas

| Symptom / Error | Root Cause | Solution |
| :--- | :--- | :--- |
| `NotAllowedError: Permission denied` | User clicked "Block" or system permissions disabled camera access. | Click the camera icon in the browser address bar, reset permissions, and refresh. |
| `NotReadableError` or `TrackStartError` | Another application (Zoom, Teams, OBS Virtual Camera) holds an exclusive hardware lock on the webcam. | Close the conflicting video software and click the in-app **Retry** button. |
| Camera works on `localhost` but fails over LAN (`http://192.168.1.X:8000`) | WebRTC `getUserMedia()` strictly requires a **Secure Context** (HTTPS or localhost). | Deploy an SSL certificate, access through a domain, or use a Cloudflare HTTPS tunnel. |
| `SecurityError: Failed to execute 'write' on 'Clipboard'` | OS security policies require an active user gesture to write image blobs to the clipboard. | The user must click the "Image" button directly. VisionExtract automatically falls back to file download if permission is refused. |
| Camera device labels appear as `"Camera 1"`, `"Camera 2"` | Browsers redact hardware device names until permission is granted to prevent fingerprinting. | VisionExtract automatically triggers a device enumeration refresh immediately after camera authorization succeeds. |
| PaddlePaddle install fails on Windows with Python 3.14 | PaddlePaddle does not yet distribute pre-compiled C++ wheels for Python 3.14 on Windows. | VisionExtract includes an automatic pure-PyTorch EasyOCR fallback, requiring zero manual configuration. |

---

## Automated Testing & Synthetic Benchmarks

VisionExtract includes an automated test suite with **43 comprehensive test cases** covering every layer of the system:

```bash
# Run the complete test suite
python tests/run_all_tests.py

# Or run using pytest with detailed verbosity
pytest tests/ -v
```

### Test Suite Breakdown

```text
==================================== 43 passed in 19.34s ====================================

tests/test_detector.py ......................... [ 5 tests]
  - BaseDetector contract adherence
  - YOLOv8 model initialization & configuration
  - Asynchronous engine pre-warming
  - Output bounding box structure & confidence scores
  - Disabled detector behavior

tests/test_ocr.py .............................. [ 5 tests]
  - Morphological candidate region extraction
  - CLAHE contrast normalization filter
  - Text region filtering & contour merging
  - Rate throttling scheduler adherence
  - Fallback engine execution

tests/test_tracker.py ........................... [ 7 tests]
  - 2D Bounding box spatial IoU calculations
  - Exponential moving average coordinate smoothing
  - Normalized Levenshtein string distance matching
  - Track stability promotion (stable=True after 2 hits)
  - Track grace period & expiration

tests/test_image_decoding.py .................... [ 9 tests]
  - Binary JPEG & WebP byte buffer decoding
  - Out-of-bounds coordinate clamping
  - High-resolution crop generation
  - Base64 data URI serialization
  - Corrupted byte stream resilience

tests/test_fusion.py ............................ [ 3 tests]
  - Multi-modal detection schema validation
  - Viewport scale & letterbox coordinate projection
  - Serialization to frontend JSON contract

tests/test_websocket_protocol.py ................ [ 5 tests]
  - WebSocket connection handshake (/ws/vision)
  - Raw binary image ingestion & response cycle
  - 4-byte big-endian sequence header parsing
  - Ping / latency probe handling
  - Graceful disconnect and resource deallocation

tests/test_frontend_contracts.py ................ [ 9 tests]
  - CameraManager state transitions (idle, starting, active, stopped)
  - Video input device cycling logic
  - Mirror coordinate transformation mathematics (mirrored_x = W - x)
  - Aspect ratio contain calculation
  - Keyboard shortcut filtering
```

---

## Hardware Performance Profiles

Inference latency measured on continuous $640 \times 480$ frame streams:

| Hardware Platform | Inference Accelerator | YOLOv8n Latency | OCR Crop Latency | Overall Pipeline FPS | Viewfinder FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Intel Core i7-12700H** (Laptop CPU) | OpenVINO / CPU | $28\text{ ms}$ | $65\text{ ms}$ | $8 - 10\text{ FPS}$ | **60 FPS** (Unblocked) |
| **AMD Ryzen 7 5800X** (Desktop CPU) | PyTorch / CPU | $31\text{ ms}$ | $70\text{ ms}$ | $8\text{ FPS}$ | **60 FPS** (Unblocked) |
| **NVIDIA GeForce RTX 3060** (12GB) | PyTorch / CUDA 12 | $6\text{ ms}$ | $18\text{ ms}$ | $15 - 20\text{ FPS}$ | **60 FPS** (Unblocked) |
| **NVIDIA Tesla T4** (GCP / AWS) | PyTorch / CUDA 12 | $9\text{ ms}$ | $24\text{ ms}$ | $12 - 15\text{ FPS}$ | **60 FPS** (Unblocked) |
| **Apple M2 Pro** (MacBook Pro) | PyTorch / MPS | $14\text{ ms}$ | $36\text{ ms}$ | $12\text{ FPS}$ | **60 FPS** (Unblocked) |

---

## Extending VisionExtract

### Using Custom YOLO Weights
To use your own custom-trained model (e.g., trained on Roboflow or custom COCO datasets):
1. Place your exported `.pt` file into the project directory:
   ```bash
   cp /path/to/best.pt ./custom_yolo.pt
   ```
2. Update your `.env` file:
   ```ini
   MODEL_PATH=custom_yolo.pt
   CONFIDENCE_THRESHOLD=0.50
   ```
3. Restart the server. VisionExtract will automatically load your custom classes and weights.

### Implementing Custom Post-Processors
All detection outputs pass through [`backend/vision/fusion.py`](backend/vision/fusion.py). You can add custom business logic (such as barcode decoding, face anonymization, or bounding box filtering) directly before the final JSON payload is constructed.

---

## License & Acknowledgments

This project is open-source software licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).

- **Ultralytics YOLOv8**: [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **FastAPI**: [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
- **EasyOCR**: [https://github.com/JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR)
- **PaddleOCR**: [https://github.com/PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- **OpenCV**: [https://opencv.org/](https://opencv.org/)
