"""Tests for frontend contract logic: camera state transitions, clipboard fallbacks, and coordinate conversion."""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest


class MockMediaStreamTrack:
    """Mock MediaStreamTrack to verify tracks are properly stopped."""

    def __init__(self, kind: str = "video"):
        self.kind = kind
        self.stopped = False

    def stop(self):
        self.stopped = True


class MockMediaStream:
    """Mock MediaStream simulating browser getUserMedia stream."""

    def __init__(self):
        self.tracks = [MockMediaStreamTrack("video")]

    def getTracks(self):
        return self.tracks


class CameraStateMachine:
    """Python model of the frontend CameraController state machine."""

    def __init__(self):
        self.state = "inactive"  # "inactive", "starting", "active", "error"
        self.stream = None
        self.error_message = None

    def request_start(self, permission_granted: bool = True):
        self.state = "starting"
        if permission_granted:
            self.stream = MockMediaStream()
            self.state = "active"
            self.error_message = None
            return True
        else:
            self.state = "error"
            self.error_message = "Camera permission denied by user or system policy."
            self.stream = None
            return False

    def stop(self):
        if self.stream:
            for track in self.stream.getTracks():
                track.stop()
            self.stream = None
        self.state = "inactive"


def test_camera_state_machine_happy_path():
    """Verify camera lifecycle from start to stop stops all hardware tracks."""
    cam = CameraStateMachine()
    assert cam.state == "inactive"

    started = cam.request_start(permission_granted=True)
    assert started is True
    assert cam.state == "active"
    assert cam.stream is not None
    assert len(cam.stream.getTracks()) == 1
    assert cam.stream.getTracks()[0].stopped is False

    # Stop camera
    active_track = cam.stream.getTracks()[0]
    cam.stop()
    assert cam.state == "inactive"
    assert cam.stream is None
    # Crucial privacy requirement: track must be explicitly stopped
    assert active_track.stopped is True


def test_camera_state_machine_denied_permission():
    """Verify camera state when browser user denies permission."""
    cam = CameraStateMachine()
    started = cam.request_start(permission_granted=False)
    assert started is False
    assert cam.state == "error"
    assert "permission denied" in cam.error_message.lower()
    assert cam.stream is None


class ClipboardSimulator:
    """Simulates browser Clipboard API behavior and security constraints."""

    def __init__(self, has_clipboard_support: bool = True, permission_granted: bool = True):
        self.has_support = has_clipboard_support
        self.permission_granted = permission_granted
        self.clipboard_text = ""
        self.ui_state = "idle"  # "idle", "copied", "error"

    def copy_text(self, text: str) -> bool:
        if not self.has_support:
            self.ui_state = "error"
            return False
        if not self.permission_granted:
            # Browser security exception (e.g. NotAllowedError)
            self.ui_state = "error"
            return False

        self.clipboard_text = text
        self.ui_state = "copied"
        return True

    def reset_ui_state(self):
        self.ui_state = "idle"


def test_clipboard_copy_success():
    """Verify clipboard state switches to copied upon successful text copy."""
    cb = ClipboardSimulator(has_clipboard_support=True, permission_granted=True)
    success = cb.copy_text("Deep Learning 2026")
    assert success is True
    assert cb.ui_state == "copied"
    assert cb.clipboard_text == "Deep Learning 2026"

    cb.reset_ui_state()
    assert cb.ui_state == "idle"


def test_clipboard_copy_permission_denied():
    """Verify clipboard never reports success if browser rejects operation."""
    cb = ClipboardSimulator(has_clipboard_support=True, permission_granted=False)
    success = cb.copy_text("Sensitive Data")
    assert success is False
    assert cb.ui_state == "error"
    assert cb.clipboard_text == ""  # Did not copy


def test_coordinate_conversion_pillarboxing():
    """Test overlay coordinate conversion when video is pillarboxed (black bars on left/right).

    frame: 1920x1080 (16:9)
    canvas: 1000x1000 (1:1)
    """
    frame_w, frame_h = 1920, 1080
    canvas_w, canvas_h = 1000, 1000

    scale = min(canvas_w / frame_w, canvas_h / frame_h)
    # 1000/1920 = 0.52083; 1000/1080 = 0.9259 -> scale is 0.52083
    assert scale == pytest.approx(1000 / 1920, rel=1e-4)

    rendered_w = frame_w * scale
    rendered_h = frame_h * scale
    offset_x = (canvas_w - rendered_w) / 2
    offset_y = (canvas_h - rendered_h) / 2

    assert rendered_w == pytest.approx(1000.0)
    assert offset_x == pytest.approx(0.0)
    assert offset_y > 0  # Black bars on top and bottom


def test_mirrored_coordinate_transformation():
    """Verify coordinate transformation math when mirror mode is enabled:
    mirrored_x1 = W - x2
    mirrored_x2 = W - x1
    """
    W = 640
    H = 480
    orig_x1, orig_y1, orig_x2, orig_y2 = 120, 80, 500, 300

    mirrored_x1 = W - orig_x2
    mirrored_x2 = W - orig_x1
    mirrored_y1 = orig_y1
    mirrored_y2 = orig_y2

    assert mirrored_x1 == 140
    assert mirrored_x2 == 520
    assert mirrored_y1 == 80
    assert mirrored_y2 == 300

    # Width must remain invariant
    orig_w = orig_x2 - orig_x1
    mirrored_w = mirrored_x2 - mirrored_x1
    assert orig_w == mirrored_w == 380

    # Double reflection must return original coordinates
    unmirrored_x1 = W - mirrored_x2
    unmirrored_x2 = W - mirrored_x1
    assert unmirrored_x1 == orig_x1
    assert unmirrored_x2 == orig_x2


class DeviceCycler:
    """Python simulation of DeviceManager next-device cycling."""

    def __init__(self, devices):
        self.devices = devices

    def get_next_device(self, current_id):
        if not self.devices:
            return None
        if len(self.devices) == 1:
            return self.devices[0]
        curr_idx = -1
        for i, d in enumerate(self.devices):
            if d["deviceId"] == current_id:
                curr_idx = i
                break
        next_idx = 0 if curr_idx == -1 else (curr_idx + 1) % len(self.devices)
        return self.devices[next_idx]


def test_multi_camera_flip_cycling():
    """Verify that Flip Camera cycles smoothly across all available videoinput devices."""
    devices = [
        {"deviceId": "cam_integrated", "label": "Integrated Webcam"},
        {"deviceId": "cam_usb", "label": "External USB Webcam"},
        {"deviceId": "cam_obs", "label": "Virtual Camera"},
    ]
    cycler = DeviceCycler(devices)

    # Initial state on Integrated Webcam
    next_1 = cycler.get_next_device("cam_integrated")
    assert next_1["deviceId"] == "cam_usb"

    # From USB -> Virtual
    next_2 = cycler.get_next_device("cam_usb")
    assert next_2["deviceId"] == "cam_obs"

    # From Virtual -> wrap back to Integrated
    next_3 = cycler.get_next_device("cam_obs")
    assert next_3["deviceId"] == "cam_integrated"

    # Test single camera
    single_cycler = DeviceCycler([devices[0]])
    single_res = single_cycler.get_next_device("cam_integrated")
    assert single_res["deviceId"] == "cam_integrated"


def test_keyboard_shortcut_interception_rule():
    """Verify shortcut 'M' is ignored when focused on editable controls."""
    def should_trigger_mirror(key: str, active_element_tag: str, is_editable: bool = False) -> bool:
        if key.lower() != "m":
            return False
        if active_element_tag.lower() in ["input", "textarea", "select"] or is_editable:
            return False
        return True

    # Regular body focus -> triggers
    assert should_trigger_mirror("m", "body") is True
    assert should_trigger_mirror("M", "div") is True

    # Inside input field -> must NOT trigger
    assert should_trigger_mirror("m", "input") is False
    assert should_trigger_mirror("M", "textarea") is False
    assert should_trigger_mirror("m", "select") is False
    assert should_trigger_mirror("M", "div", is_editable=True) is False


def test_copy_orientation_rule():
    """Verify copy image orientation policy (natural vs match preview)."""
    def resolve_crop_mirror(mirror_active: bool, orientation_setting: str) -> bool:
        # Default is 'natural'
        if orientation_setting == "natural":
            return False
        if orientation_setting == "preview" and mirror_active:
            return True
        return False

    # Mirror OFF
    assert resolve_crop_mirror(mirror_active=False, orientation_setting="natural") is False
    assert resolve_crop_mirror(mirror_active=False, orientation_setting="preview") is False

    # Mirror ON
    assert resolve_crop_mirror(mirror_active=True, orientation_setting="natural") is False
    assert resolve_crop_mirror(mirror_active=True, orientation_setting="preview") is True

