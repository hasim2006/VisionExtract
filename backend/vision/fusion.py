"""Detection fusion module combining objects, text, and future modalities into a unified schema."""

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    """Normalized unified detection structure for all vision outputs."""

    id: str
    type: str = Field(description="'object', 'text', or future modalities like 'barcode', 'face'")
    label: str = Field(description="Display label: class name for objects, recognized string for text")
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: List[int] = Field(description="[x1, y1, x2, y2] pixel coordinates in frame space")
    timestamp: float = Field(default_factory=time.time)
    stable: bool = Field(default=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "timestamp": self.timestamp,
            "stable": self.stable,
        }
        if self.metadata:
            data["metadata"] = self.metadata
        return data


class FrameDetectionResult(BaseModel):
    """Structured response payload transmitted back to browser via WebSocket."""

    frame_id: int
    timestamp: float
    objects: List[Dict[str, Any]]
    text: List[Dict[str, Any]]
    detections: List[Dict[str, Any]]
    processing_ms: float
    fps: Dict[str, float] = Field(default_factory=dict)


def fuse_detections(
    frame_id: int,
    objects: List[Dict[str, Any]],
    text: List[Dict[str, Any]],
    processing_ms: float,
    telemetry: Optional[Dict[str, float]] = None,
) -> FrameDetectionResult:
    """Fuse object and OCR detections into the standard VisionExtract response format.

    Args:
        frame_id: Monotonic incoming frame identifier.
        objects: Stabilized object detections.
        text: Stabilized text detections.
        processing_ms: Elapsed pipeline processing time in milliseconds.
        telemetry: Optional FPS / latency telemetry dictionary.

    Returns:
        FrameDetectionResult ready for JSON serialization.
    """
    now = time.time()
    unified_detections: List[Dict[str, Any]] = []

    # Format objects
    formatted_objects: List[Dict[str, Any]] = []
    for obj in objects:
        item = DetectionItem(
            id=obj.get("id", f"obj_{len(formatted_objects)}"),
            type="object",
            label=obj.get("label", "unknown"),
            confidence=float(obj.get("confidence", 0.0)),
            bbox=obj.get("bbox", [0, 0, 0, 0]),
            timestamp=now,
            stable=bool(obj.get("stable", False)),
        )
        dict_rep = item.to_dict()
        formatted_objects.append({
            "id": dict_rep["id"],
            "label": dict_rep["label"],
            "confidence": dict_rep["confidence"],
            "bbox": dict_rep["bbox"],
            "stable": dict_rep["stable"],
        })
        unified_detections.append(dict_rep)

    # Format text
    formatted_text: List[Dict[str, Any]] = []
    for txt in text:
        val = txt.get("value") or txt.get("label", "")
        item = DetectionItem(
            id=txt.get("id", f"txt_{len(formatted_text)}"),
            type="text",
            label=val,
            confidence=float(txt.get("confidence", 0.0)),
            bbox=txt.get("bbox", [0, 0, 0, 0]),
            timestamp=now,
            stable=bool(txt.get("stable", False)),
        )
        dict_rep = item.to_dict()
        formatted_text.append({
            "id": dict_rep["id"],
            "value": val,
            "confidence": dict_rep["confidence"],
            "bbox": dict_rep["bbox"],
            "stable": dict_rep["stable"],
        })
        unified_detections.append(dict_rep)

    return FrameDetectionResult(
        frame_id=frame_id,
        timestamp=round(now, 3),
        objects=formatted_objects,
        text=formatted_text,
        detections=unified_detections,
        processing_ms=round(processing_ms, 1),
        fps=telemetry or {},
    )
