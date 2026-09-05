"""Performance and telemetry metrics calculation."""

import time
from collections import deque
from typing import Dict, Any


class FPSMeter:
    """Calculates smoothed rolling frames per second (FPS)."""

    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.timestamps = deque(maxlen=window_size)

    def tick(self) -> float:
        """Record a frame event and return the current average FPS."""
        now = time.perf_counter()
        self.timestamps.append(now)
        if len(self.timestamps) < 2:
            return 0.0

        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0

        return (len(self.timestamps) - 1) / elapsed

    @property
    def fps(self) -> float:
        """Get current FPS without ticking."""
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed


class LatencyTracker:
    """Tracks latency percentiles and rolling averages."""

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.latencies_ms = deque(maxlen=window_size)

    def record(self, latency_ms: float) -> None:
        """Record a measured latency in milliseconds."""
        self.latencies_ms.append(latency_ms)

    @property
    def average_ms(self) -> float:
        """Return the average latency in milliseconds."""
        if not self.latencies_ms:
            return 0.0
        return sum(self.latencies_ms) / len(self.latencies_ms)

    def summary(self) -> Dict[str, float]:
        """Return summary statistics."""
        if not self.latencies_ms:
            return {"avg_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
        return {
            "avg_ms": round(self.average_ms, 1),
            "min_ms": round(min(self.latencies_ms), 1),
            "max_ms": round(max(self.latencies_ms), 1),
        }
