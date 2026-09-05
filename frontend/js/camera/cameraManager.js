/**
 * Dedicated Camera Manager for VisionExtract.
 * Exposes methods: startCamera, stopCamera, switchCamera, toggleMirror, setMirror,
 * getCurrentDevice, getAvailableDevices, and manages CameraState.
 */

class CameraManager {
  constructor(videoElement, deviceManager) {
    this.video = videoElement;
    this.deviceManager = deviceManager || (window.DeviceManager ? new window.DeviceManager() : new DeviceManager());
    this.stream = null;

    this.state = {
      active: false,
      deviceId: null,
      deviceName: null,
      availableDevices: [],
      mirror: false,
      facingMode: 'environment',
      status: 'inactive', // 'inactive' | 'requesting' | 'active' | 'switching' | 'error'
      errorMessage: null,
    };

    this.stateListeners = [];
    this.fpsListeners = [];
    this.errorListeners = [];

    // Native FPS measurement
    this.frameCount = 0;
    this.lastFrameTime = 0;
    this.fpsTimer = null;
    this.rvfcId = null;

    this.deviceManager.addDeviceChangeListener((devices) => {
      this.state.availableDevices = devices;
      this._updateCurrentDeviceName();
      this._notifyState();
    });
  }

  getState() {
    return { ...this.state };
  }

  getCurrentDevice() {
    if (!this.state.deviceId) return null;
    return this.deviceManager.findDeviceById(this.state.deviceId) || null;
  }

  getAvailableDevices() {
    return this.deviceManager.getAvailableDevices();
  }

  /**
   * Start camera stream.
   * Keeps existing connections alive while swapping tracks.
   */
  async startCamera(options = {}) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = new Error('Camera API (getUserMedia) is not supported or requires HTTPS/localhost.');
      this._setError(err.message);
      throw err;
    }

    this._setStatus('requesting');
    this._stopMediaTracks();

    const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    const targetFacingMode = options.facingMode || (isMobile ? 'environment' : 'user');

    const constraints = {
      video: {
        width: { ideal: options.width || 1280 },
        height: { ideal: options.height || 720 },
      },
      audio: false,
    };

    if (options.deviceId) {
      constraints.video.deviceId = { exact: options.deviceId };
      this.state.deviceId = options.deviceId;
    } else {
      constraints.video.facingMode = { ideal: targetFacingMode };
      this.state.facingMode = targetFacingMode;
      this.state.deviceId = null;
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.video.srcObject = this.stream;
      this.video.setAttribute('playsinline', 'true');
      this.video.setAttribute('webkit-playsinline', 'true');
      this.video.setAttribute('autoplay', 'true');
      this.video.muted = true;

      await this.video.play();

      // Retrieve track settings
      const videoTrack = this.stream.getVideoTracks()[0];
      if (videoTrack) {
        const trackSettings = videoTrack.getSettings ? videoTrack.getSettings() : {};
        if (trackSettings.deviceId) this.state.deviceId = trackSettings.deviceId;
        if (trackSettings.facingMode) {
          this.state.facingMode = trackSettings.facingMode;
          // Intelligent default: mirror front/selfie camera, unmirror rear/environment camera
          if (options.mirror === undefined) {
            this.state.mirror = (trackSettings.facingMode === 'user');
          }
        }
      }

      // Refresh devices with actual labels
      const devices = await this.deviceManager.enumerateVideoDevices();
      this.state.availableDevices = devices;
      this._updateCurrentDeviceName();

      this.state.active = true;
      this.state.errorMessage = null;
      this._setStatus('active');
      this._applyMirrorStyle();
      this._startFpsMeasurement();

      return this.stream;
    } catch (err) {
      this._stopMediaTracks();
      const friendly = this._resolveCameraError(err);
      this._setError(friendly.message);
      throw friendly;
    }
  }

  /**
   * Stop active camera stream and release hardware tracks immediately.
   */
  stopCamera() {
    this._stopFpsMeasurement();
    this._stopMediaTracks();

    if (this.video) {
      this.video.srcObject = null;
    }

    this.state.active = false;
    this._setStatus('inactive');
  }

  /**
   * Flip/Switch to next camera in cyclic sequence without breaking WebSocket or AI inference.
   */
  async switchCamera(targetDeviceId = null) {
    let devices = this.deviceManager.getAvailableDevices();
    if (devices.length === 0) {
      devices = await this.deviceManager.enumerateVideoDevices();
    }

    let nextDevice = null;

    if (targetDeviceId) {
      nextDevice = this.deviceManager.findDeviceById(targetDeviceId);
    } else if (devices.length > 1) {
      nextDevice = this.deviceManager.getNextDevice(this.state.deviceId);
    }

    if (nextDevice && nextDevice.deviceId !== this.state.deviceId) {
      this._setStatus('switching');
      try {
        const isFront = /front|user|selfie/i.test(nextDevice.label);
        const isBack = /back|rear|environment/i.test(nextDevice.label);
        if (isFront) this.setMirror(true);
        else if (isBack) this.setMirror(false);

        await this.startCamera({ deviceId: nextDevice.deviceId });
        return { success: true, device: nextDevice };
      } catch (err) {
        console.error('Failed switching camera to:', nextDevice.label, err);
        return { success: false, device: null, reason: err.message };
      }
    }

    // Single device or mobile: toggle facing mode
    const nextFacing = this.state.facingMode === 'environment' ? 'user' : 'environment';
    this._setStatus('switching');
    try {
      this.setMirror(nextFacing === 'user');
      await this.startCamera({ facingMode: nextFacing, deviceId: null });
      return { success: true, device: this.getCurrentDevice() };
    } catch (err) {
      return { success: false, device: null, reason: 'Only one camera detected' };
    }
  }

  /**
   * Toggle visual horizontal preview mirroring.
   */
  toggleMirror() {
    return this.setMirror(!this.state.mirror);
  }

  /**
   * Set visual horizontal preview mirroring.
   */
  setMirror(mirror) {
    this.state.mirror = Boolean(mirror);
    this._applyMirrorStyle();
    this._notifyState();
    return this.state.mirror;
  }

  onStateChange(listener) {
    this.stateListeners.push(listener);
    listener(this.getState());
    return () => {
      this.stateListeners = this.stateListeners.filter((l) => l !== listener);
    };
  }

  onFpsUpdate(listener) {
    this.fpsListeners.push(listener);
    return () => {
      this.fpsListeners = this.fpsListeners.filter((l) => l !== listener);
    };
  }

  onError(listener) {
    this.errorListeners.push(listener);
    return () => {
      this.errorListeners = this.errorListeners.filter((l) => l !== listener);
    };
  }

  _applyMirrorStyle() {
    if (!this.video) return;
    if (this.state.mirror) {
      this.video.classList.add('mirrored');
    } else {
      this.video.classList.remove('mirrored');
    }
  }

  _updateCurrentDeviceName() {
    if (!this.state.deviceId) {
      this.state.deviceName = this.state.facingMode === 'user' ? 'Front Camera' : 'Webcam';
      return;
    }
    const dev = this.deviceManager.findDeviceById(this.state.deviceId);
    if (dev && dev.label) {
      this.state.deviceName = dev.label;
    } else {
      const idx = this.state.availableDevices.findIndex((d) => d.deviceId === this.state.deviceId);
      this.state.deviceName = idx >= 0 ? `Camera ${idx + 1}` : 'Active Camera';
    }
  }

  _stopMediaTracks() {
    if (this.stream) {
      this.stream.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch (e) {
          console.warn('Track stop error:', e);
        }
      });
      this.stream = null;
    }
  }

  _setStatus(status) {
    this.state.status = status;
    this._notifyState();
  }

  _setError(msg) {
    this.state.errorMessage = msg;
    this.state.status = 'error';
    this.state.active = false;
    this._notifyState();
    const err = new Error(msg);
    for (const listener of this.errorListeners) {
      listener(err);
    }
  }

  _notifyState() {
    const s = this.getState();
    for (const listener of this.stateListeners) {
      try {
        listener(s);
      } catch (e) {
        console.error('Error in camera state listener:', e);
      }
    }
  }

  _startFpsMeasurement() {
    this._stopFpsMeasurement();
    this.frameCount = 0;
    this.lastFrameTime = performance.now();

    if ('requestVideoFrameCallback' in this.video) {
      const onFrame = () => {
        this.frameCount++;
        if (this.state.active) {
          this.rvfcId = this.video.requestVideoFrameCallback(onFrame);
        }
      };
      this.rvfcId = this.video.requestVideoFrameCallback(onFrame);

      this.fpsTimer = setInterval(() => {
        const now = performance.now();
        const deltaSec = (now - this.lastFrameTime) / 1000.0;
        if (deltaSec > 0) {
          const fps = Math.round(this.frameCount / deltaSec);
          for (const l of this.fpsListeners) l(fps);
        }
        this.frameCount = 0;
        this.lastFrameTime = now;
      }, 1000);
    } else {
      this.fpsTimer = setInterval(() => {
        for (const l of this.fpsListeners) l(30);
      }, 1000);
    }
  }

  _stopFpsMeasurement() {
    if (this.fpsTimer) {
      clearInterval(this.fpsTimer);
      this.fpsTimer = null;
    }
    if (this.rvfcId && 'cancelVideoFrameCallback' in this.video) {
      this.video.cancelVideoFrameCallback(this.rvfcId);
      this.rvfcId = null;
    }
  }

  _resolveCameraError(err) {
    let message = 'Unable to access camera.';
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      message = 'Camera permission denied. Please allow camera access in browser site settings.';
    } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      message = 'No camera device found.';
    } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      message = 'Camera hardware is in use by another application or operating system process.';
    } else if (err.name === 'OverconstrainedError') {
      message = 'Requested camera resolution or constraints are not supported.';
    } else if (err.message) {
      message = err.message;
    }
    return new Error(message);
  }
}

window.CameraManager = CameraManager;
