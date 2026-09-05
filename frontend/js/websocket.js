/**
 * WebSocket manager for real-time bidirectional communication with FastAPI backend.
 * Features auto-reconnection, latency tracking, and binary frame dispatching.
 */

class VisionWebSocket {
  constructor(url) {
    this.url = url || this._getDefaultWsUrl();
    this.ws = null;
    this.isConnected = false;
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 10;
    this.reconnectTimer = null;

    // Latency tracking map: frame_id -> sent_timestamp
    this.frameTimestamps = new Map();
    this.latencyMs = 0;
    this.inferenceFps = 0;
    this.ocrFps = 0;

    // Callbacks
    this.onOpen = null;
    this.onClose = null;
    this.onError = null;
    this.onDetectionResult = null;
    this.onTelemetryUpdate = null;
  }

  _getDefaultWsUrl() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host || 'localhost:8000';
    return `${protocol}//${host}/ws/vision`;
  }

  connect() {
    if (this.ws && (this.ws.readyState === WebSocket.CONNECTING || this.ws.readyState === WebSocket.OPEN)) {
      return;
    }

    try {
      this.ws = new WebSocket(this.url);
      this.ws.binaryType = 'arraybuffer';

      this.ws.onopen = () => {
        this.isConnected = true;
        this.reconnectAttempts = 0;
        console.log('Connected to VisionExtract WebSocket at', this.url);
        if (this.onOpen) this.onOpen();
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this._handleMessage(data);
        } catch (err) {
          console.warn('Received non-JSON message from WebSocket:', err);
        }
      };

      this.ws.onclose = (event) => {
        this.isConnected = false;
        console.warn(`WebSocket connection closed (code=${event.code})`);
        if (this.onClose) this.onClose(event);
        this._scheduleReconnect();
      };

      this.ws.onerror = (error) => {
        console.error('WebSocket encountered an error:', error);
        if (this.onError) this.onError(error);
      };
    } catch (err) {
      console.error('Failed to initiate WebSocket connection:', err);
      this._scheduleReconnect();
    }
  }

  disconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.isConnected = false;
  }

  _scheduleReconnect() {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.warn('Max WebSocket reconnection attempts reached.');
      return;
    }
    const delay = Math.min(1000 * Math.pow(1.5, this.reconnectAttempts), 10000);
    this.reconnectAttempts++;
    console.log(`Scheduling WebSocket reconnect in ${Math.round(delay)}ms (attempt ${this.reconnectAttempts})...`);
    this.reconnectTimer = setTimeout(() => this.connect(), delay);
  }

  /**
   * Send a compressed binary image frame to backend.
   */
  sendFrame(frameId, blob) {
    if (!this.isConnected || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }

    // Record send timestamp for end-to-end latency measurement
    this.frameTimestamps.set(frameId, performance.now());
    // Limit memory size of timestamp map
    if (this.frameTimestamps.size > 100) {
      const oldestKey = this.frameTimestamps.keys().next().value;
      this.frameTimestamps.delete(oldestKey);
    }

    // Prefix frame with 4-byte uint32 frame_id
    blob.arrayBuffer().then((buffer) => {
      if (!this.isConnected || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;

      const header = new ArrayBuffer(4);
      const view = new DataView(header);
      view.setUint32(0, frameId, false); // big-endian

      const combined = new Uint8Array(4 + buffer.byteLength);
      combined.set(new Uint8Array(header), 0);
      combined.set(new Uint8Array(buffer), 4);

      this.ws.send(combined.buffer);
    }).catch((err) => {
      console.error('Error packing frame for transmission:', err);
    });

    return true;
  }

  _handleMessage(data) {
    // 1. Calculate round-trip latency if frame_id matches
    if (data.frame_id && this.frameTimestamps.has(data.frame_id)) {
      const sentTime = this.frameTimestamps.get(data.frame_id);
      this.latencyMs = Math.round(performance.now() - sentTime);
      this.frameTimestamps.delete(data.frame_id);
    }

    // 2. Extract telemetry
    if (data.fps) {
      this.inferenceFps = data.fps.inference_fps || 0;
      this.ocrFps = data.fps.ocr_fps || 0;
    }

    if (this.onTelemetryUpdate) {
      this.onTelemetryUpdate({
        latencyMs: this.latencyMs,
        inferenceFps: this.inferenceFps,
        ocrFps: this.ocrFps,
        processingMs: data.processing_ms || 0,
      });
    }

    // 3. Dispatch detections
    if (this.onDetectionResult) {
      this.onDetectionResult(data);
    }
  }
}
