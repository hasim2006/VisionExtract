/**
 * Device Manager for Video Input Enumeration and Hardware Change Monitoring.
 */

class DeviceManager {
  constructor() {
    this.availableDevices = [];
    this.listeners = [];
    this.isListening = false;
    this._initDeviceChangeListener();
  }

  async enumerateVideoDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      console.warn('enumerateDevices is not supported in this browser.');
      this.availableDevices = [];
      return [];
    }

    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      this.availableDevices = devices.filter((d) => d.kind === 'videoinput');
      this._notifyChange();
      return this.availableDevices;
    } catch (err) {
      console.error('Failed to enumerate video devices:', err);
      this.availableDevices = [];
      return [];
    }
  }

  getAvailableDevices() {
    return [...this.availableDevices];
  }

  findDeviceById(deviceId) {
    return this.availableDevices.find((d) => d.deviceId === deviceId);
  }

  getNextDevice(currentDeviceId) {
    if (this.availableDevices.length === 0) return null;
    if (this.availableDevices.length === 1) return this.availableDevices[0];

    const currentIndex = this.availableDevices.findIndex((d) => d.deviceId === currentDeviceId);
    if (currentIndex === -1) {
      return this.availableDevices[0];
    }
    const nextIndex = (currentIndex + 1) % this.availableDevices.length;
    return this.availableDevices[nextIndex];
  }

  addDeviceChangeListener(listener) {
    this.listeners.push(listener);
  }

  removeDeviceChangeListener(listener) {
    this.listeners = this.listeners.filter((l) => l !== listener);
  }

  _initDeviceChangeListener() {
    if (this.isListening || !navigator.mediaDevices) return;

    navigator.mediaDevices.addEventListener('devicechange', async () => {
      console.info('Media device change detected. Re-enumerating cameras...');
      await this.enumerateVideoDevices();
    });
    this.isListening = true;
  }

  _notifyChange() {
    const list = this.getAvailableDevices();
    for (const listener of this.listeners) {
      try {
        listener(list);
      } catch (err) {
        console.error('Error in device change listener:', err);
      }
    }
  }
}

window.DeviceManager = DeviceManager;
