"""Integration tests for FastAPI WebSocket protocol and health endpoints."""

import struct
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from tests.generate_test_image import get_synthetic_test_image_bytes


@pytest.fixture(scope="module")
def client():
    # Use lifespan context so models are primed as in production
    with TestClient(app) as test_client:
        yield test_client


def test_health_check_endpoint(client):
    """Verify that /api/health returns 200 and valid system configuration."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "models" in data
    assert "config" in data
    assert data["config"]["frame_width"] > 0
    assert data["config"]["frame_height"] > 0


def test_websocket_ping_pong_control(client):
    """Verify WebSocket control commands (ping/pong)."""
    with client.websocket_connect("/ws/vision") as websocket:
        # Send ping text command
        client_ts = time.time()
        websocket.send_json({"action": "ping", "timestamp": client_ts})

        response = websocket.receive_json()
        assert response.get("type") == "pong"
        assert response.get("client_time") == client_ts
        assert "timestamp" in response


def test_websocket_reset_tracker_command(client):
    """Verify tracker reset control message via WebSocket."""
    with client.websocket_connect("/ws/vision") as websocket:
        websocket.send_json({"action": "reset_tracker"})
        response = websocket.receive_json()
        assert response.get("type") == "tracker_reset"
        assert response.get("status") == "ok"


def test_websocket_binary_frame_inference(client):
    """Verify binary image frame transmission and JSON inference response."""
    with client.websocket_connect("/ws/vision") as websocket:
        # Get synthetic test image bytes (JPEG format)
        img_bytes = get_synthetic_test_image_bytes(width=640, height=480, fmt=".jpg", quality=80)

        # Transmit binary image bytes directly
        websocket.send_bytes(img_bytes)

        # Receive inference response
        result = websocket.receive_json()

        # Validate response structure against user specification
        assert "frame_id" in result
        assert "timestamp" in result
        assert "processing_ms" in result
        assert "objects" in result
        assert "text" in result
        assert "detections" in result

        assert isinstance(result["objects"], list)
        assert isinstance(result["text"], list)
        assert isinstance(result["detections"], list)
        assert result["processing_ms"] >= 0.0


def test_websocket_frame_with_uint32_header(client):
    """Verify binary frame with 4-byte big-endian frame_id header."""
    with client.websocket_connect("/ws/vision") as websocket:
        img_bytes = get_synthetic_test_image_bytes(width=640, height=480, fmt=".jpg", quality=80)
        custom_frame_id = 9482
        header = struct.pack("!I", custom_frame_id)
        payload = header + img_bytes

        websocket.send_bytes(payload)
        result = websocket.receive_json()

        assert result["frame_id"] == custom_frame_id
        assert "objects" in result
        assert "text" in result
