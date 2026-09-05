"""Temporal stabilization and detection tracking to eliminate flickering across frames."""

import difflib
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from backend.config import settings

logger = logging.getLogger(__name__)


def calculate_iou(boxA: List[int], boxB: List[int]) -> float:
    """Calculate the Intersection over Union (IoU) of two bounding boxes [x1, y1, x2, y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    areaA = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    areaB = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

    union_area = float(areaA + areaB - inter_area)
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def normalize_string(text: str) -> str:
    """Normalize text by collapsing whitespace and standardizing casing for comparison."""
    if not text:
        return ""
    # Strip non-alphanumeric except basic punctuation and collapse spaces
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned


def string_similarity(s1: str, s2: str) -> float:
    """Calculate string similarity ratio between 0.0 and 1.0."""
    if not s1 or not s2:
        return 0.0
    s1_norm = normalize_string(s1).lower()
    s2_norm = normalize_string(s2).lower()
    if s1_norm == s2_norm:
        return 1.0
    return difflib.SequenceMatcher(None, s1_norm, s2_norm).ratio()


def smooth_bbox(old_box: List[int], new_box: List[int], alpha: float = 0.65) -> List[int]:
    """Exponential smoothing for bounding box coordinates to reduce jitter.

    alpha: weight of the new observation (0.0 = keep old, 1.0 = use new).
    """
    return [
        int(round(alpha * new_box[0] + (1 - alpha) * old_box[0])),
        int(round(alpha * new_box[1] + (1 - alpha) * old_box[1])),
        int(round(alpha * new_box[2] + (1 - alpha) * old_box[2])),
        int(round(alpha * new_box[3] + (1 - alpha) * old_box[3])),
    ]


class TrackedItem:
    """Represents an active tracked item (object or text)."""

    def __init__(
        self,
        track_id: str,
        item_type: str,
        label_or_value: str,
        confidence: float,
        bbox: List[int],
    ):
        self.id = track_id
        self.item_type = item_type
        self.label_or_value = label_or_value
        self.confidence = confidence
        self.bbox = list(bbox)
        self.hits = 1
        self.time_since_update = 0
        self.first_seen = time.time()
        self.last_seen = time.time()

    @property
    def is_stable(self) -> bool:
        return self.hits >= settings.tracker_stable_hits

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.item_type,
            "label" if self.item_type == "object" else "value": self.label_or_value,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox,
            "stable": self.is_stable,
            "hits": self.hits,
            "age": self.time_since_update,
        }


class DetectionTracker:
    """Maintains persistent tracks and temporal stability for detected objects and text."""

    def __init__(
        self,
        max_age: Optional[int] = None,
        iou_threshold: Optional[float] = None,
        stable_hits: Optional[int] = None,
        text_similarity_threshold: Optional[float] = None,
    ):
        self.max_age = max_age or settings.tracker_max_age
        self.iou_threshold = iou_threshold or settings.tracker_iou_threshold
        self.stable_hits = stable_hits or settings.tracker_stable_hits
        self.text_sim_threshold = text_similarity_threshold or settings.text_similarity_threshold

        self.object_tracks: Dict[str, TrackedItem] = {}
        self.text_tracks: Dict[str, TrackedItem] = {}
        self.next_obj_id = 1
        self.next_txt_id = 1

    def update_objects(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Associate new object detections with existing tracks to prevent flicker.

        Args:
            detections: List of raw YOLO detections.

        Returns:
            List of stabilized object detection dicts.
        """
        # Increment time_since_update on all tracks
        for track in self.object_tracks.values():
            track.time_since_update += 1

        matched_track_ids = set()
        unmatched_detections = []

        # Try matching each detection to an existing track with highest IoU and matching label
        for det in detections:
            bbox = det["bbox"]
            label = det["label"]
            conf = det["confidence"]

            best_iou = 0.0
            best_track_id = None

            for tid, track in self.object_tracks.items():
                if tid in matched_track_ids:
                    continue
                # Require matching or compatible label
                if track.label_or_value.lower() == label.lower():
                    iou = calculate_iou(track.bbox, bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_track_id = tid

            if best_track_id is not None and best_iou >= self.iou_threshold:
                # Update existing track
                track = self.object_tracks[best_track_id]
                track.bbox = smooth_bbox(track.bbox, bbox)
                track.confidence = 0.6 * conf + 0.4 * track.confidence
                track.hits += 1
                track.time_since_update = 0
                track.last_seen = time.time()
                matched_track_ids.add(best_track_id)
            else:
                unmatched_detections.append(det)

        # Create new tracks for unmatched detections
        for det in unmatched_detections:
            tid = f"obj_{self.next_obj_id}"
            self.next_obj_id += 1
            new_track = TrackedItem(
                track_id=tid,
                item_type="object",
                label_or_value=det["label"],
                confidence=det["confidence"],
                bbox=det["bbox"],
            )
            self.object_tracks[tid] = new_track

        # Remove dead tracks that haven't been seen for max_age frames
        expired = [tid for tid, track in self.object_tracks.items() if track.time_since_update > self.max_age]
        for tid in expired:
            del self.object_tracks[tid]

        # Return active tracks (even those in grace period time_since_update <= max_age)
        results = []
        for track in self.object_tracks.values():
            # Include in results if recently seen or confirmed stable
            if track.time_since_update <= 2 or track.is_stable:
                item_dict = track.to_dict()
                results.append({
                    "id": item_dict["id"],
                    "label": item_dict["label"],
                    "confidence": item_dict["confidence"],
                    "bbox": item_dict["bbox"],
                    "stable": item_dict["stable"],
                })

        return results

    def update_text(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Associate new OCR detections with existing tracks using string similarity and spatial IoU.

        Args:
            detections: List of raw OCR detections.

        Returns:
            List of stabilized text detection dicts.
        """
        for track in self.text_tracks.values():
            track.time_since_update += 1

        matched_track_ids = set()
        unmatched_detections = []

        for det in detections:
            raw_val = det["value"]
            norm_val = normalize_string(raw_val)
            bbox = det["bbox"]
            conf = det["confidence"]

            best_score = 0.0
            best_track_id = None

            for tid, track in self.text_tracks.items():
                if tid in matched_track_ids:
                    continue

                iou = calculate_iou(track.bbox, bbox)
                sim = string_similarity(track.label_or_value, norm_val)

                # Combined score: spatial overlap + text similarity
                score = (0.5 * iou) + (0.5 * sim)
                if (iou >= 0.2 or sim >= self.text_sim_threshold) and score > best_score:
                    best_score = score
                    best_track_id = tid

            if best_track_id is not None and best_score >= 0.4:
                # Update existing track
                track = self.text_tracks[best_track_id]
                track.bbox = smooth_bbox(track.bbox, bbox, alpha=0.5)
                # Keep higher confidence text string if close
                if conf > track.confidence:
                    track.label_or_value = norm_val
                track.confidence = max(track.confidence, conf)
                track.hits += 1
                track.time_since_update = 0
                track.last_seen = time.time()
                matched_track_ids.add(best_track_id)
            else:
                unmatched_detections.append((det, norm_val))

        # Create new tracks for unmatched detections
        for det, norm_val in unmatched_detections:
            if not norm_val:
                continue
            tid = f"txt_{self.next_txt_id}"
            self.next_txt_id += 1
            new_track = TrackedItem(
                track_id=tid,
                item_type="text",
                label_or_value=norm_val,
                confidence=det["confidence"],
                bbox=det["bbox"],
            )
            self.text_tracks[tid] = new_track

        # Remove dead text tracks
        expired = [tid for tid, track in self.text_tracks.items() if track.time_since_update > (self.max_age + 2)]
        for tid in expired:
            del self.text_tracks[tid]

        # Merge nearby duplicate text detections
        self._merge_duplicate_texts()

        results = []
        for track in self.text_tracks.values():
            if track.time_since_update <= 3:
                item_dict = track.to_dict()
                results.append({
                    "id": item_dict["id"],
                    "value": item_dict["value"],
                    "confidence": item_dict["confidence"],
                    "bbox": item_dict["bbox"],
                    "stable": item_dict["stable"],
                })

        return results

    def _merge_duplicate_texts(self) -> None:
        """Merge text tracks that occupy virtually the same box or represent duplicate strings."""
        tids = list(self.text_tracks.keys())
        to_delete = set()

        for i in range(len(tids)):
            tid_a = tids[i]
            if tid_a in to_delete or tid_a not in self.text_tracks:
                continue
            track_a = self.text_tracks[tid_a]

            for j in range(i + 1, len(tids)):
                tid_b = tids[j]
                if tid_b in to_delete or tid_b not in self.text_tracks:
                    continue
                track_b = self.text_tracks[tid_b]

                iou = calculate_iou(track_a.bbox, track_b.bbox)
                sim = string_similarity(track_a.label_or_value, track_b.label_or_value)

                if (iou > 0.6 and sim > 0.6) or sim > 0.95:
                    # Merge into the one with more hits or higher confidence
                    if track_b.hits > track_a.hits or track_b.confidence > track_a.confidence:
                        track_a.label_or_value = track_b.label_or_value
                        track_a.confidence = max(track_a.confidence, track_b.confidence)
                        track_a.hits = max(track_a.hits, track_b.hits)
                    to_delete.add(tid_b)

        for tid in to_delete:
            if tid in self.text_tracks:
                del self.text_tracks[tid]
