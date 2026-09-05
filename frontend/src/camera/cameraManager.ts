/**
 * Dedicated Camera Manager for VisionExtract.
 * Handles camera lifecycle, multi-device switching, video mirroring,
 * native FPS metering, and error recovery.
 */

import { CameraState, CameraStateListener, CameraFpsListener, CameraErrorListener } from './cameraState';
import { DeviceManager } from './deviceManager';

export interface StartCameraOptions {
  deviceId?: string;
  facingMode?: 'user' | 'environment' | string;
  width?: number;
  height?: number;
}

export class CameraManager {
  private video: HTMLVideoElement;
  private stream: MediaStream | null = null;
  private deviceManager: DeviceManager;

  private state: CameraState = {
    active: false,
    deviceId: null,
    deviceName: null,
    availableDevices: [],
    mirror: false,
    facingMode: 'environment',
    status: 'inactive',
    errorMessage: null,
  };

  private stateListeners: CameraStateListener[] = [];
  private fpsListeners: CameraFpsListener[] = [];
  private errorListeners: CameraErrorListener[] = [];

  // FPS measurement
  private frameCount: number = 0;
  private lastFrameTime: number = 0;
  private fpsTimer: any = null;
  private rvfcId: number | null = null;

  constructor(videoElement: HTMLVideoElement, deviceManager?: DeviceManager) {
    this.video = videoElement;
    this.deviceManager = deviceManager || new DeviceManager();

    this.deviceManager.addDeviceChangeListener((devices) => {
      this.state.availableDevices = devices;
      this._updateCurrentDeviceName();
      this._notifyState();
    });
  }

  getState(): CameraState {
    return { ...this.state };
  }

  getCurrentDevice(): MediaDeviceInfo | null {
    if (!this.state.deviceId) return null;
    return this.deviceManager.findDeviceById(this.state.deviceId) || null;
  }

  getAvailableDevices(): MediaDeviceInfo[] {
    return this.deviceManager.getAvailableDevices();
  }

  /**
   * Start or restart camera stream with specific device or facing mode.
   */
  async startCamera(options: StartCameraOptions = {}): Promise<MediaStream> {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = new Error('Camera API (getUserMedia) is not supported or requires HTTPS / localhost context.');
      this._setError(err.message);
      throw err;
    }

    this._setStatus('requesting');

    // Stop existing stream tracks to avoid hardware lockups
    this._stopMediaTracks();

    const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    const targetFacingMode = options.facingMode || (isMobile ? 'environment' : 'user');

    const constraints: MediaStreamConstraints = {
      video: {
        width: { ideal: options.width || 1280 },
        height: { ideal: options.height || 720 },
      },
      audio: false,
    };

    const videoConstraints = constraints.video as MediaTrackConstraints;

    if (options.deviceId) {
      videoConstraints.deviceId = { exact: options.deviceId };
      this.state.deviceId = options.deviceId;
    } else {
      videoConstraints.facingMode = { ideal: targetFacingMode };
      this.state.facingMode = targetFacingMode;
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.video.srcObject = this.stream;
      this.video.setAttribute('playsinline', 'true');
      this.video.setAttribute('autoplay', 'true');
      this.video.muted = true;

      await this.video.play();

      // Retrieve active track settings
      const videoTrack = this.stream.getVideoTracks()[0];
      if (videoTrack) {
        const settings = videoTrack.getSettings();
        this.state.deviceId = settings.deviceId || this.state.deviceId;
        this.state.facingMode = (settings.facingMode as any) || this.state.facingMode;
      }

      // Enumerate devices now that permission has been granted
      const devices = await this.deviceManager.enumerateVideoDevices();
      this.state.availableDevices = devices;
      this._updateCurrentDeviceName();

      this.state.active = true;
      this.state.errorMessage = null;
      this._setStatus('active');
      this._applyMirrorStyle();
      this._startFpsMeasurement();

      return this.stream;
    } catch (err: any) {
      this._stopMediaTracks();
      const friendlyError = this._resolveCameraError(err);
      this._setError(friendlyError.message);
      throw friendlyError;
    }
  }

  /**
   * Stop active camera stream and release hardware.
   */
  stopCamera(): void {
    this._stopFpsMeasurement();
    this._stopMediaTracks();

    if (this.video) {
      this.video.srcObject = null;
    }

    this.state.active = false;
    this._setStatus('inactive');
  }

  /**
   * Flip to next available video device.
   * If only one camera is present, switches facing mode or returns status.
   */
  async switchCamera(targetDeviceId?: string): Promise<{ success: boolean; device: MediaDeviceInfo | null; reason?: string }> {
    const devices = this.deviceManager.getAvailableDevices();

    if (devices.length === 0) {
      await this.deviceManager.enumerateVideoDevices();
    }

    let nextDevice: MediaDeviceInfo | null = null;

    if (targetDeviceId) {
      nextDevice = this.deviceManager.findDeviceById(targetDeviceId) || null;
    } else if (devices.length > 1) {
      nextDevice = this.deviceManager.getNextDevice(this.state.deviceId);
    }

    if (nextDevice && nextDevice.deviceId !== this.state.deviceId) {
      this._setStatus('switching');
      try {
        await this.startCamera({ deviceId: nextDevice.deviceId });
        return { success: true, device: nextDevice };
      } catch (err: any) {
        console.error('Failed to switch to camera device:', err);
        return { success: false, device: null, reason: err.message };
      }
    }

    // If only one device or mobile, toggle facing mode
    if (this.state.facingMode) {
      const nextFacing = this.state.facingMode === 'environment' ? 'user' : 'environment';
      this._setStatus('switching');
      try {
        await this.startCamera({ facingMode: nextFacing });
        return { success: true, device: this.getCurrentDevice() };
      } catch (err: any) {
        return { success: false, device: null, reason: 'Only one camera detected' };
      }
    }

    return { success: false, device: null, reason: 'Only one camera detected' };
  }

  /**
   * Toggle visual horizontal preview mirroring.
   */
  toggleMirror(): boolean {
    return this.setMirror(!this.state.mirror);
  }

  /**
   * Set visual horizontal preview mirroring.
   */
  setMirror(mirror: boolean): boolean {
    this.state.mirror = mirror;
    this._applyMirrorStyle();
    this._notifyState();
    return this.state.mirror;
  }

  onStateChange(listener: CameraStateListener): () => void {
    this.stateListeners.push(listener);
    listener(this.getState());
    return () => {
      this.stateListeners = this.stateListeners.filter((l) => l !== listener);
    };
  }

  onFpsUpdate(listener: CameraFpsListener): () => void {
    this.fpsListeners.push(listener);
    return () => {
      this.fpsListeners = this.fpsListeners.filter((l) => l !== listener);
    };
  }

  onError(listener: CameraErrorListener): () => void {
    this.errorListeners.push(listener);
    return () => {
      this.errorListeners = this.errorListeners.filter((l) => l !== listener);
    };
  }

  private _applyMirrorStyle(): void {
    if (!this.video) return;
    if (this.state.mirror) {
      this.video.classList.add('mirrored');
    } else {
      this.video.classList.remove('mirrored');
    }
  }

  private _updateCurrentDeviceName(): void {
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

  private _stopMediaTracks(): void {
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

  private _setStatus(status: CameraState['status']): void {
    this.state.status = status;
    this._notifyState();
  }

  private _setError(msg: string): void {
    this.state.errorMessage = msg;
    this.state.status = 'error';
    this.state.active = false;
    this._notifyState();
    const err = new Error(msg);
    for (const listener of this.errorListeners) {
      listener(err);
    }
  }

  private _notifyState(): void {
    const s = this.getState();
    for (const listener of this.stateListeners) {
      try {
        listener(s);
      } catch (e) {
        console.error('Error in camera state listener:', e);
      }
    }
  }

  private _startFpsMeasurement(): void {
    this._stopFpsMeasurement();
    this.frameCount = 0;
    this.lastFrameTime = performance.now();

    if ('requestVideoFrameCallback' in this.video) {
      const onFrame = () => {
        this.frameCount++;
        if (this.state.active) {
          this.rvfcId = (this.video as any).requestVideoFrameCallback(onFrame);
        }
      };
      this.rvfcId = (this.video as any).requestVideoFrameCallback(onFrame);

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

  private _stopFpsMeasurement(): void {
    if (this.fpsTimer) {
      clearInterval(this.fpsTimer);
      this.fpsTimer = null;
    }
    if (this.rvfcId && 'cancelVideoFrameCallback' in this.video) {
      (this.video as any).cancelVideoFrameCallback(this.rvfcId);
      this.rvfcId = null;
    }
  }

  private _resolveCameraError(err: any): Error {
    let message = 'Unable to access camera.';
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      message = 'Camera permission was denied. Please allow camera access in browser site settings.';
    } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      message = 'No camera device found.';
    } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      message = 'Camera hardware is in use by another application or operating system process.';
    } else if (err.name === 'OverconstrainedError') {
      message = 'Requested resolution or constraints are not supported by this camera.';
    } else if (err.message) {
      message = err.message;
    }
    return new Error(message);
  }
}
