/**
 * Camera state interface and types for VisionExtract.
 */

export interface CameraState {
  active: boolean;
  deviceId: string | null;
  deviceName: string | null;
  availableDevices: MediaDeviceInfo[];
  mirror: boolean;
  facingMode: 'user' | 'environment' | string | null;
  status: 'inactive' | 'requesting' | 'active' | 'switching' | 'error';
  errorMessage: string | null;
}

export type CameraStateListener = (state: CameraState) => void;
export type CameraFpsListener = (fps: number) => void;
export type CameraErrorListener = (error: Error) => void;
export type DeviceChangeListener = (devices: MediaDeviceInfo[]) => void;
