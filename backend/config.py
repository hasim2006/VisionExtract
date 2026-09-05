"""Configuration module for VisionExtract."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Application configuration settings with environment variable overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Server settings
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    debug: bool = Field(default=False, alias="DEBUG")

    # Object Detection (YOLO)
    model_path: str = Field(default="yolov8n.pt", alias="MODEL_PATH")
    confidence_threshold: float = Field(default=0.45, alias="CONFIDENCE_THRESHOLD")
    object_detection_enabled: bool = Field(default=True, alias="OBJECT_DETECTION_ENABLED")
    device: str = Field(default="auto", alias="DEVICE")  # "auto", "cpu", "cuda"

    # OCR Settings
    ocr_enabled: bool = Field(default=True, alias="OCR_ENABLED")
    ocr_fps: float = Field(default=3.0, alias="OCR_FPS")
    ocr_confidence_threshold: float = Field(default=0.40, alias="OCR_CONFIDENCE_THRESHOLD")

    # Frame Processing & Scheduling
    inference_fps: float = Field(default=8.0, alias="INFERENCE_FPS")
    frame_width: int = Field(default=640, alias="FRAME_WIDTH")
    frame_height: int = Field(default=480, alias="FRAME_HEIGHT")
    jpeg_quality: int = Field(default=75, alias="JPEG_QUALITY")

    # Tracking & Stabilization
    tracker_iou_threshold: float = Field(default=0.35, alias="TRACKER_IOU_THRESHOLD")
    tracker_max_age: int = Field(default=10, alias="TRACKER_MAX_AGE")  # frames before expiring
    tracker_stable_hits: int = Field(default=2, alias="TRACKER_STABLE_HITS")  # hits before marking stable
    text_similarity_threshold: float = Field(default=0.70, alias="TEXT_SIMILARITY_THRESHOLD")


# Global singleton instance
settings = Settings()
