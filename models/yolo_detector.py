"""
models/yolo_detector.py
Wraps Ultralytics YOLO26 for real-time person detection (NMS-free).

YOLO26's default one-to-one head produces end-to-end predictions
without NMS, which avoids suppressing overlapping detections in
dense crowds.

Usage:
    detector = YOLODetector()
    boxes, confs, count = detector.detect(frame)
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import YOLOConfig, yolo_cfg


class YOLODetector:
    """
    Real-time person detector using YOLO26 (NMS-free, end-to-end).

    Returns bounding boxes in [x1, y1, x2, y2] pixel coords,
    confidence scores, and people count per frame.
    """

    def __init__(self, cfg: YOLOConfig = yolo_cfg):
        self.cfg = cfg
        self.device = cfg.device if torch.cuda.is_available() else "cpu"

        print(f"[YOLODetector] Loading weights: {cfg.weights}")
        self.model = YOLO(cfg.weights)
        self.model.to(self.device)

        # Warm-up pass so first real frame isn't slow
        self._warmup()
        print(f"[YOLODetector] Ready on {self.device}"
              f" | FP16={cfg.half and self.device=='cuda'}")

    # ─── Public API ───────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """
        Run inference on a single BGR frame.

        Args:
            frame: H×W×3 numpy array (BGR, uint8).

        Returns:
            boxes: (N, 4) float32 — [x1, y1, x2, y2] in pixel coords.
            confs: (N,)   float32 — confidence scores.
            count: int    — number of detected persons.
        """
        processed_frame = self._preprocess_frame(frame)
        results = self.model.predict(
            source      = processed_frame,
            conf        = self.cfg.conf_thresh,
            imgsz       = self.cfg.input_size,
            classes     = self.cfg.classes,
            max_det     = self.cfg.max_det,
            half        = self.cfg.half and self.device == "cuda",
            device      = self.device,
            verbose     = False,
        )

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), 0

        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = result.boxes.conf.cpu().numpy().astype(np.float32)

        return boxes, confs, len(boxes)

    def detect_batch(self, frames: list[np.ndarray]) -> list[tuple]:
        """
        Run inference on a batch of frames (multi-camera use case).
        Returns a list of (boxes, confs, count) tuples.
        """
        processed_frames = [self._preprocess_frame(f) for f in frames]
        results = self.model.predict(
            source  = processed_frames,
            conf    = self.cfg.conf_thresh,
            imgsz   = self.cfg.input_size,
            classes = self.cfg.classes,
            max_det = self.cfg.max_det,
            half    = self.cfg.half and self.device == "cuda",
            device  = self.device,
            verbose = False,
        )

        output = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                output.append((np.empty((0,4), dtype=np.float32),
                               np.empty(0, dtype=np.float32), 0))
            else:
                b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                c = r.boxes.conf.cpu().numpy().astype(np.float32)
                output.append((b, c, len(b)))
        return output

    # ─── Internal helpers ─────────────────────────────────────────────────────

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply CLAHE and sharpening if enhancement is enabled."""
        if not getattr(self.cfg, "enhance", False):
            return frame
            
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Slight sharpening to help with small details
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        # Blend original and sharpened (70% enhanced, 30% sharpened)
        return cv2.addWeighted(enhanced, 0.7, sharpened, 0.3, 0)

    def _warmup(self, n: int = 2):
        """Run N dummy forward passes to initialise CUDA kernels."""
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(n):
            self.model.predict(
                source=dummy, imgsz=self.cfg.input_size,
                classes=self.cfg.classes, verbose=False,
                device=self.device,
                half=self.cfg.half and self.device == "cuda",
            )
