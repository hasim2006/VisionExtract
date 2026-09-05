/**
 * Device enumeration, hardware event monitoring, and device selection.
 */

import { DeviceChangeListener } from './cameraState';

export class DeviceManager {
  private availableDevices: MediaDeviceInfo[] = [];
  private onDeviceChangeListeners: DeviceChangeListener[] = [];
  private isListening: boolean = false;

  constructor() {
    this._initDeviceChangeListener();
  }

  /**
   * Enumerate all connected videoinput devices.
   */
  async enumerateVideoDevices(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      console.warn('enumerateDevices is not supported in this environment.');
      this.availableDevices = [];
      return [];
    }

    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      this.availableDevices = devices.filter((device) => device.kind === 'videoinput');
      this._notifyDeviceChange();
      return this.availableDevices;
    } catch (err) {
      console.error('Failed to enumerate video devices:', err);
      this.availableDevices = [];
      return [];
    }
  }

  getAvailableDevices(): MediaDeviceInfo[] {
    return [...this.availableDevices];
  }

  findDeviceById(deviceId: string): MediaDeviceInfo | undefined {
    return this.availableDevices.find((d) => d.deviceId === deviceId);
  }

  /**
   * Returns the next camera device in cyclic sequence.
   */
  getNextDevice(currentDeviceId: string | null): MediaDeviceInfo | null {
    if (this.availableDevices.length === 0) return null;
    if (this.availableDevices.length === 1) return this.availableDevices[0];

    const currentIndex = this.availableDevices.findIndex((d) => d.deviceId === currentDeviceId);
    if (currentIndex === -1) {
      return this.availableDevices[0];
    }
    const nextIndex = (currentIndex + 1) % this.availableDevices.length;
    return this.availableDevices[nextIndex];
  }

  addDeviceChangeListener(listener: DeviceChangeListener): void {
    this.onDeviceChangeListeners.push(listener);
  }

  removeDeviceChangeListener(listener: DeviceChangeListener): void {
    this.onDeviceChangeListeners = this.onDeviceChangeListeners.filter((l) => l !== listener);
  }

  private _initDeviceChangeListener(): void {
    if (this.isListening || !navigator.mediaDevices) return;

    navigator.mediaDevices.addEventListener('devicechange', async () => {
      console.info('Hardware device change detected. Refreshing video devices...');
      await this.enumerateVideoDevices();
    });
    this.isListening = true;
  }

  private _notifyDeviceChange(): void {
    const list = this.getAvailableDevices();
    for (const listener of this.onDeviceChangeListeners) {
      try {
        listener(list);
      } catch (err) {
        console.error('Error in device change listener:', err);
      }
    }
  }
}
