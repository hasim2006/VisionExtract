/**
 * Camera stream controller and facade for VisionExtract.
 * Re-exports and wraps CameraManager & DeviceManager for unified API access.
 */

// Ensure window exports
if (typeof window !== 'undefined') {
  if (!window.DeviceManager && typeof DeviceManager !== 'undefined') {
    window.DeviceManager = DeviceManager;
  }
  if (!window.CameraManager && typeof CameraManager !== 'undefined') {
    window.CameraManager = CameraManager;
  }
}

/**
 * Backward-compatible CameraController wrapper around CameraManager.
 */
class CameraController {
  constructor(videoElement) {
    this.manager = new CameraManager(videoElement);
    this.video = videoElement;

    // Delegate callbacks
    this.manager.onStateChange((state) => {
      if (this.onStateChange) this.onStateChange(state.status);
    });

    this.manager.onFpsUpdate((fps) => {
      if (this.onFpsUpdate) this.onFpsUpdate(fps);
    });
  }

  get isActive() {
    return this.manager.state.active;
  }

  get currentFacingMode() {
    return this.manager.state.facingMode;
  }

  get currentDeviceId() {
    return this.manager.state.deviceId;
  }

  get cameraFps() {
    return this.manager.frameCount;
  }

  get availableDevices() {
    return this.manager.getAvailableDevices();
  }

  async getDevices() {
    return this.manager.deviceManager.enumerateVideoDevices();
  }

  async start(options = {}) {
    return this.manager.startCamera(options);
  }

  stop() {
    this.manager.stopCamera();
  }

  async toggleFacingMode() {
    return this.manager.switchCamera();
  }

  toggleMirror() {
    return this.manager.toggleMirror();
  }

  setMirror(val) {
    return this.manager.setMirror(val);
  }
}

window.CameraController = CameraController;
