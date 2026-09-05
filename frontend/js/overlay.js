/**
 * High-performance HUD canvas overlay for live bounding boxes.
 * Handles exact letterbox coordinate scaling, High-DPI displays, and smooth bounding box interpolation.
 */

class OverlayRenderer {
  constructor(canvasElement, videoElement) {
    this.canvas = canvasElement;
    this.ctx = this.canvas.getContext('2d');
    this.video = videoElement;

    this.currentObjects = [];
    this.currentText = [];
    this.interpolatedBoxes = new Map(); // id -> {x1, y1, x2, y2, label, conf, type, stable}

    this.sourceWidth = 640;
    this.sourceHeight = 480;
    this.isMirrored = false;

    this.animId = null;
    this.isRunning = false;

    // Visual theme palette
    this.colors = {
      object: '#00f0ff',
      objectBg: 'rgba(0, 240, 255, 0.15)',
      text: '#f59e0b',
      textBg: 'rgba(245, 158, 11, 0.15)',
      stableBadge: '#10b981',
      glow: 'rgba(0, 240, 255, 0.4)',
    };
  }

  setMirrored(mirrored) {
    const nextVal = Boolean(mirrored);
    if (this.isMirrored === nextVal) return;
    this.isMirrored = nextVal;

    // Transform existing in-flight interpolated boxes immediately to avoid jarring visual jumps
    const W = this.sourceWidth || (this.video && this.video.videoWidth) || 640;
    for (const item of this.interpolatedBoxes.values()) {
      const origX1 = item.x1;
      const origX2 = item.x2;
      item.x1 = W - origX2;
      item.x2 = W - origX1;
    }
  }

  start() {
    this.isRunning = true;
    const loop = () => {
      if (!this.isRunning) return;
      this.render();
      this.animId = requestAnimationFrame(loop);
    };
    this.animId = requestAnimationFrame(loop);
  }

  stop() {
    this.isRunning = false;
    if (this.animId) {
      cancelAnimationFrame(this.animId);
      this.animId = null;
    }
    this.clear();
  }

  clear() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  updateDetections(data, srcWidth, srcHeight) {
    this.currentObjects = data.objects || [];
    this.currentText = data.text || [];
    if (srcWidth) this.sourceWidth = srcWidth;
    if (srcHeight) this.sourceHeight = srcHeight;
  }

  /**
   * Compute exact display rectangle of video taking object-fit: contain into account.
   */
  _computeVideoLayout() {
    const dpr = window.devicePixelRatio || 1;
    const cw = this.video.clientWidth;
    const ch = this.video.clientHeight;
    const vw = this.video.videoWidth || this.sourceWidth || 640;
    const vh = this.video.videoHeight || this.sourceHeight || 480;

    // Resize canvas resolution if dimensions changed
    if (this.canvas.width !== Math.round(cw * dpr) || this.canvas.height !== Math.round(ch * dpr)) {
      this.canvas.width = Math.round(cw * dpr);
      this.canvas.height = Math.round(ch * dpr);
      this.canvas.style.width = `${cw}px`;
      this.canvas.style.height = `${ch}px`;
    }

    const videoAspect = vw / vh;
    const containerAspect = cw / ch;

    let renderW, renderH, offsetX, offsetY;

    if (containerAspect > videoAspect) {
      // Letterbox bars on left and right
      renderH = ch;
      renderW = ch * videoAspect;
      offsetX = (cw - renderW) / 2;
      offsetY = 0;
    } else {
      // Letterbox bars on top and bottom
      renderW = cw;
      renderH = cw / videoAspect;
      offsetX = 0;
      offsetY = (ch - renderH) / 2;
    }

    return {
      dpr,
      cw,
      ch,
      renderW,
      renderH,
      offsetX,
      offsetY,
      scaleX: renderW / (this.sourceWidth || 1),
      scaleY: renderH / (this.sourceHeight || 1),
    };
  }

  render() {
    if (!this.video || this.video.clientWidth === 0) return;

    const layout = this._computeVideoLayout();
    const ctx = this.ctx;
    const dpr = layout.dpr;

    ctx.save();
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.scale(dpr, dpr);

    // Active detection IDs for cleanup
    const activeIds = new Set();
    const W = this.sourceWidth || (this.video && this.video.videoWidth) || 640;

    // 1. Process Objects
    for (const obj of this.currentObjects) {
      const id = obj.id || `obj_${obj.label}`;
      activeIds.add(id);
      const rawBbox = obj.bbox || [0, 0, 0, 0];
      const bbox = this.isMirrored
        ? [W - rawBbox[2], rawBbox[1], W - rawBbox[0], rawBbox[3]]
        : rawBbox;
      this._updateInterpolatedBox(id, bbox, obj.label, obj.confidence, 'object', obj.stable);
    }

    // 2. Process Text
    for (const txt of this.currentText) {
      const id = txt.id || `txt_${txt.value}`;
      activeIds.add(id);
      const rawBbox = txt.bbox || [0, 0, 0, 0];
      const bbox = this.isMirrored
        ? [W - rawBbox[2], rawBbox[1], W - rawBbox[0], rawBbox[3]]
        : rawBbox;
      this._updateInterpolatedBox(id, bbox, txt.value, txt.confidence, 'text', txt.stable);
    }

    // Remove old tracks no longer in active list
    for (const id of this.interpolatedBoxes.keys()) {
      if (!activeIds.has(id)) {
        this.interpolatedBoxes.delete(id);
      }
    }

    // 3. Draw interpolated boxes
    for (const box of this.interpolatedBoxes.values()) {
      this._drawHudBox(ctx, box, layout);
    }

    ctx.restore();
  }

  _updateInterpolatedBox(id, targetBbox, label, confidence, type, stable) {
    let item = this.interpolatedBoxes.get(id);
    if (!item) {
      item = {
        x1: targetBbox[0],
        y1: targetBbox[1],
        x2: targetBbox[2],
        y2: targetBbox[3],
        label,
        confidence,
        type,
        stable: Boolean(stable),
      };
      this.interpolatedBoxes.set(id, item);
      return;
    }

    // Smooth lerp (linear interpolation) towards target coordinates
    const lerpFactor = 0.35;
    item.x1 += (targetBbox[0] - item.x1) * lerpFactor;
    item.y1 += (targetBbox[1] - item.y1) * lerpFactor;
    item.x2 += (targetBbox[2] - item.x2) * lerpFactor;
    item.y2 += (targetBbox[3] - item.y2) * lerpFactor;
    item.label = label;
    item.confidence = confidence;
    item.type = type;
    item.stable = Boolean(stable);
  }

  _drawHudBox(ctx, box, layout) {
    const isText = box.type === 'text';
    const mainColor = isText ? this.colors.text : this.colors.object;
    const bgColor = isText ? this.colors.textBg : this.colors.objectBg;

    // Scale from frame space to viewport display space
    const x = layout.offsetX + box.x1 * layout.scaleX;
    const y = layout.offsetY + box.y1 * layout.scaleY;
    const w = (box.x2 - box.x1) * layout.scaleX;
    const h = (box.y2 - box.y1) * layout.scaleY;

    if (w <= 0 || h <= 0) return;

    // Semi-transparent box background fill
    ctx.fillStyle = bgColor;
    ctx.fillRect(x, y, w, h);

    // Sleek border
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = mainColor;
    ctx.strokeRect(x, y, w, h);

    // Futuristic Sci-Fi Corner Brackets
    const bracketLen = Math.min(14, Math.min(w, h) / 3);
    ctx.lineWidth = 3;
    ctx.beginPath();
    // Top-Left
    ctx.moveTo(x, y + bracketLen);
    ctx.lineTo(x, y);
    ctx.lineTo(x + bracketLen, y);
    // Top-Right
    ctx.moveTo(x + w - bracketLen, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + bracketLen);
    // Bottom-Right
    ctx.moveTo(x + w, y + h - bracketLen);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w - bracketLen, y + h);
    // Bottom-Left
    ctx.moveTo(x + bracketLen, y + h);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x, y + h - bracketLen);
    ctx.stroke();

    // HUD Label Pill
    const confPct = Math.round(box.confidence * 100);
    const labelText = `${box.label} ${confPct}%`;

    ctx.font = '600 11px Inter, sans-serif';
    const textMetrics = ctx.measureText(labelText);
    const badgeW = textMetrics.width + 14;
    const badgeH = 18;
    const badgeY = Math.max(0, y - badgeH - 3);

    // Pill background
    ctx.fillStyle = 'rgba(9, 12, 21, 0.88)';
    ctx.beginPath();
    ctx.roundRect(x, badgeY, badgeW, badgeH, 4);
    ctx.fill();

    // Pill border
    ctx.lineWidth = 1;
    ctx.strokeStyle = mainColor;
    ctx.stroke();

    // Label text
    ctx.fillStyle = mainColor;
    ctx.fillText(labelText, x + 6, badgeY + 13);
  }
}
