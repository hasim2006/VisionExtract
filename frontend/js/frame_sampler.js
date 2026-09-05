/**
 * Independent Frame Sampler and Scheduler.
 * Captures video frames from <video> onto an offscreen canvas at a configurable rate,
 * compresses to JPEG/WebP blobs, and maintains high-res frame references for clipping.
 */

class FrameSampler {
  constructor(videoElement, options = {}) {
    this.video = videoElement;
    this.targetFps = options.fps || 8;
    this.maxWidth = options.maxWidth || 640;
    this.maxHeight = options.maxHeight || 480;
    this.format = options.format || 'image/jpeg'; // 'image/jpeg' or 'image/webp'
    this.quality = options.quality !== undefined ? options.quality : 0.75;

    // Off-screen canvas for sampling
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });

    // High-resolution canvas kept for client-side object crops
    this.cropCanvas = document.createElement('canvas');
    this.cropCtx = this.cropCanvas.getContext('2d');

    this.timer = null;
    this.isRunning = false;
    this.onFrameSampled = null;
    this.frameId = 0;

    // Keep latest raw frame dimensions
    this.latestFrameWidth = 0;
    this.latestFrameHeight = 0;
  }

  setFps(fps) {
    this.targetFps = Math.max(1, Math.min(30, fps));
    if (this.isRunning) {
      this.restart();
    }
  }

  setQuality(quality) {
    this.quality = Math.max(0.1, Math.min(1.0, quality));
  }

  setMaxResolution(width, height) {
    this.maxWidth = width;
    this.maxHeight = height;
  }

  start(onFrameSampled) {
    this.onFrameSampled = onFrameSampled;
    this.isRunning = true;
    this._scheduleNext();
  }

  stop() {
    this.isRunning = false;
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  restart() {
    this.stop();
    this.start(this.onFrameSampled);
  }

  _scheduleNext() {
    if (!this.isRunning) return;
    const intervalMs = 1000.0 / this.targetFps;
    this.timer = setTimeout(() => {
      this._sampleFrame();
      this._scheduleNext();
    }, intervalMs);
  }

  _sampleFrame() {
    if (!this.video || this.video.readyState < 2 || this.video.videoWidth === 0) {
      return;
    }

    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    this.latestFrameWidth = vw;
    this.latestFrameHeight = vh;

    // Calculate scaled dimensions maintaining aspect ratio
    let targetW = vw;
    let targetH = vh;
    if (targetW > this.maxWidth || targetH > this.maxHeight) {
      const scale = Math.min(this.maxWidth / targetW, this.maxHeight / targetH);
      targetW = Math.round(targetW * scale);
      targetH = Math.round(targetH * scale);
    }

    // Set sampling canvas size
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    // Draw video frame to canvas
    this.ctx.drawImage(this.video, 0, 0, targetW, targetH);

    // Keep cropCanvas sized to native video for maximum resolution crop fidelity
    if (this.cropCanvas.width !== vw || this.cropCanvas.height !== vh) {
      this.cropCanvas.width = vw;
      this.cropCanvas.height = vh;
    }
    this.cropCtx.drawImage(this.video, 0, 0, vw, vh);

    this.frameId++;
    const currentFrameId = this.frameId;

    // Convert to compressed blob
    this.canvas.toBlob(
      (blob) => {
        if (blob && this.isRunning && this.onFrameSampled) {
          this.onFrameSampled(currentFrameId, blob, targetW, targetH);
        }
      },
      this.format,
      this.quality
    );
  }

  /**
   * Crop an object sub-image from the latest frame using bounding box [x1, y1, x2, y2].
   * Coordinates should match the sampled frame dimensions or will be scaled.
   */
  cropObject(bbox, srcWidth, srcHeight, options = {}) {
    if (!this.cropCanvas || this.cropCanvas.width === 0) return null;

    const [bx1, by1, bx2, by2] = bbox;
    const scaleX = this.cropCanvas.width / (srcWidth || this.canvas.width || 1);
    const scaleY = this.cropCanvas.height / (srcHeight || this.canvas.height || 1);

    const x = Math.max(0, Math.round(bx1 * scaleX));
    const y = Math.max(0, Math.round(by1 * scaleY));
    const w = Math.min(this.cropCanvas.width - x, Math.round((bx2 - bx1) * scaleX));
    const h = Math.min(this.cropCanvas.height - y, Math.round((by2 - by1) * scaleY));

    if (w <= 0 || h <= 0) return null;

    const outCanvas = document.createElement('canvas');
    outCanvas.width = w;
    outCanvas.height = h;
    const outCtx = outCanvas.getContext('2d');

    if (options.mirror) {
      // Horizontally flip crop to match mirrored preview orientation
      outCtx.translate(w, 0);
      outCtx.scale(-1, 1);
    }

    outCtx.drawImage(this.cropCanvas, x, y, w, h, 0, 0, w, h);

    return outCanvas;
  }
}
