"""
utils/helpers.py
Miscellaneous utilities for the Stampede Prediction System.

Includes:
  - FPS counter
  - Frame-source factory (webcam / video file / RTSP)
  - Pixel-to-m² calibration helper
  - Logger factory
  - Alert event logger (CSV)
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from pathlib import Path
from collections import deque
from typing import Optional

import cv2
import numpy as np


# ─── FPS counter ─────────────────────────────────────────────────────────────

class FPSCounter:
    """Rolling-average FPS counter."""

    def __init__(self, window: int = 30):
        self._times: deque[float] = deque(maxlen=window)
        self._last: Optional[float] = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            self._times.append(now - self._last)
        self._last = now
        return self.fps

    @property
    def fps(self) -> float:
        if not self._times:
            return 0.0
        return 1.0 / (sum(self._times) / len(self._times))


# ─── Video / camera source factory ───────────────────────────────────────────

class VideoSource:
    """
    Unified interface for webcam, video file, or RTSP stream.

    Args:
        source: int (webcam index), str (file path or rtsp:// URL).
        width, height: desired capture resolution (webcam only).
        fps: desired FPS (webcam only).
    """

    def __init__(self, source: int | str,
                 width: int = 1280, height: int = 720,
                 fps: int = 30):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            # Use MJPEG codec for higher USB bandwidth
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.native_fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        print(f"[VideoSource] {source} | {self.width}×{self.height} "
              f"@ {self.native_fps:.1f} FPS | frames={self.total_frames or '∞'}")

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        return self.cap.read()

    def release(self):
        self.cap.release()

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise StopIteration
        return frame

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


# ─── Video writer ─────────────────────────────────────────────────────────────

class VideoWriter:
    """Thin wrapper around cv2.VideoWriter."""

    def __init__(self, path: str, fps: float, frame_size: tuple[int, int]):
        """
        Args:
            path       : output file path (.mp4).
            fps        : output FPS.
            frame_size : (width, height) of output frames.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        self._path   = path
        print(f"[VideoWriter] Writing to {path} @ {fps} FPS, "
              f"{frame_size[0]}×{frame_size[1]}")

    def write(self, frame: np.ndarray):
        self._writer.write(frame)

    def release(self):
        self._writer.release()
        print(f"[VideoWriter] Saved: {self._path}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


# ─── Pixel-to-m² calibration ─────────────────────────────────────────────────

class GroundPlaneCalibration:
    """
    Simple 4-point homography-based calibration from image to real-world plane.

    Usage:
        cal = GroundPlaneCalibration.from_four_points(
            image_pts=[(px1,py1), (px2,py2), (px3,py3), (px4,py4)],
            real_pts_m=[(0,0), (10,0), (10,8), (0,8)],   # metres
        )
        area_m2 = cal.pixels_to_m2(box_width_px, box_height_px)
    """

    def __init__(self, H: np.ndarray, scale: float):
        self._H     = H
        self._scale = scale          # metres/pixel at image centre

    @classmethod
    def from_four_points(cls,
                         image_pts: list[tuple[float,float]],
                         real_pts_m: list[tuple[float,float]]) -> "GroundPlaneCalibration":
        src = np.array(image_pts,  dtype=np.float32)
        dst = np.array(real_pts_m, dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        # Estimate pixel size at centre
        cx, cy = np.mean(src, axis=0)
        p1 = np.array([[[cx, cy]]], dtype=np.float32)
        p2 = np.array([[[cx + 1, cy]]], dtype=np.float32)
        r1 = cv2.perspectiveTransform(p1, H)[0][0]
        r2 = cv2.perspectiveTransform(p2, H)[0][0]
        scale = float(np.linalg.norm(r2 - r1))   # m/pixel
        return cls(H, scale)

    def pixels_to_m2(self, w_px: float, h_px: float) -> float:
        """Convert a rectangular region (w×h pixels) to approximate m²."""
        return (w_px * self._scale) * (h_px * self._scale)

    @property
    def pixels_per_m2(self) -> float:
        """Pixels per square metre at image centre."""
        return 1.0 / (self._scale ** 2)


# ─── Alert event logger ───────────────────────────────────────────────────────

class AlertLogger:
    """
    Logs each YELLOW/RED alert event to a CSV file.

    Columns: timestamp, frame, alert_level, score, count, density,
             velocity_var, direction_chaos, triggers
    """

    COLUMNS = ["timestamp", "frame", "alert_level", "score", "count",
               "density", "velocity_var", "direction_chaos", "triggers"]

    def __init__(self, path: str):
        self._path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(self.COLUMNS)
        print(f"[AlertLogger] Logging events to {path}")

    def log(self, snap) -> None:
        """Log a RiskSnapshot if it is YELLOW or RED."""
        from risk.risk_scorer import AlertLevel
        if snap.alert == AlertLevel.GREEN:
            return
        with open(self._path, "a", newline="") as f:
            csv.writer(f).writerow([
                f"{snap.timestamp:.3f}",
                snap.frame_idx,
                snap.alert.value,
                f"{snap.smoothed_score:.4f}",
                f"{snap.count:.1f}",
                f"{snap.max_density:.3f}",
                f"{snap.velocity_var:.3f}",
                f"{snap.direction_chaos:.3f}",
                "|".join(snap.triggers),
            ])


# ─── Logger factory ───────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO,
               log_file: Optional[str] = None) -> logging.Logger:
    logger    = logging.getLogger(name)
    logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S")

    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger


# ─── Misc ────────────────────────────────────────────────────────────────────

def letterbox(frame: np.ndarray, target: int = 640) -> tuple[np.ndarray, float, int, int]:
    """
    Resize frame to target×target with letterboxing (preserves aspect ratio).

    Returns:
        resized frame, scale, pad_left, pad_top
    """
    H, W = frame.shape[:2]
    scale = target / max(H, W)
    nW, nH = int(W * scale), int(H * scale)
    resized = cv2.resize(frame, (nW, nH))

    canvas = np.zeros((target, target, 3), dtype=np.uint8)
    pad_top  = (target - nH) // 2
    pad_left = (target - nW) // 2
    canvas[pad_top:pad_top+nH, pad_left:pad_left+nW] = resized
    return canvas, scale, pad_left, pad_top


def count_parameters(model) -> str:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Total: {total:,} | Trainable: {train:,}"
