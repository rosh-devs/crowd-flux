"""
tracking/tracker.py
Multi-object tracker built on ByteTrack via the supervision library.

Extends ByteTrack with:
  - Per-track velocity & direction history
  - Velocity variance computation (panic indicator)
  - Direction reversal detection

If supervision is not available, falls back to a lightweight
Kalman-filter SORT implementation.
"""

from __future__ import annotations

import numpy as np
from collections import deque
from dataclasses import dataclass, field

from config import TrackingConfig, tracking_cfg


# ─── Track state dataclass ────────────────────────────────────────────────────

@dataclass
class TrackState:
    track_id: int
    # Position history: deque of (cx, cy) centre points
    positions: deque = field(default_factory=lambda: deque(maxlen=30))
    # Velocity history: deque of (vx, vy) pixel/frame
    velocities: deque = field(default_factory=lambda: deque(maxlen=20))
    # Direction history: deque of unit vectors
    directions: deque = field(default_factory=lambda: deque(maxlen=20))
    age: int = 0          # frames alive
    lost: int = 0         # frames missing

    @property
    def speed(self) -> float:
        """Current speed in pixels/frame."""
        if len(self.velocities) == 0:
            return 0.0
        vx, vy = self.velocities[-1]
        return float(np.sqrt(vx**2 + vy**2))

    @property
    def speed_variance(self) -> float:
        """Variance of speed over recent history."""
        if len(self.velocities) < 3:
            return 0.0
        speeds = [np.sqrt(vx**2 + vy**2) for vx, vy in self.velocities]
        return float(np.var(speeds))

    def direction_reversal_score(self) -> float:
        """
        Fraction of consecutive direction-pair dot products that are negative
        (i.e. track reversed direction).  Range [0, 1].
        """
        if len(self.directions) < 3:
            return 0.0
        dirs = list(self.directions)
        reversals = sum(
            1 for a, b in zip(dirs, dirs[1:])
            if np.dot(a, b) < -0.3   # angle > ~107°
        )
        return reversals / max(len(dirs) - 1, 1)


# ─── Main tracker class ───────────────────────────────────────────────────────

class StampedeTracker:
    """
    Wraps ByteTrack (via supervision or fallback SORT) and maintains
    velocity / direction state per track for panic detection.

    Usage:
        tracker = StampedeTracker()
        result  = tracker.update(boxes, confs, frame)
        # result.tracks     — list[TrackState]
        # result.boxes_xyxy — (N,4) float32
        # result.track_ids  — (N,) int32
    """

    def __init__(self, cfg: TrackingConfig = tracking_cfg):
        self.cfg     = cfg
        self._states: dict[int, TrackState] = {}

        # Try supervision + ByteTrack first
        try:
            import supervision as sv
            self._bytetrack = sv.ByteTrack(
                track_activation_threshold = cfg.track_thresh,
                lost_track_buffer          = cfg.track_buffer,
                minimum_matching_threshold = cfg.match_thresh,
                frame_rate                 = cfg.frame_rate,
            )
            self._backend = "supervision"
            print("[Tracker] Using supervision ByteTrack backend.")
        except ImportError:
            self._bytetrack = _FallbackSORTTracker(cfg)
            self._backend = "fallback-SORT"
            print("[Tracker] supervision not found — using fallback SORT.")

    # ─── Public API ───────────────────────────────────────────────────────────

    def update(self, boxes: np.ndarray, confs: np.ndarray,
               frame: np.ndarray) -> "TrackerResult":
        """
        Args:
            boxes : (N, 4) float32 — [x1, y1, x2, y2].
            confs : (N,)   float32 — detection confidences.
            frame : H×W×3 BGR frame (used by some backends for visual info).

        Returns:
            TrackerResult with track IDs, boxes, and TrackState objects.
        """
        if self._backend == "supervision":
            track_boxes, track_ids = self._update_supervision(boxes, confs, frame)
        else:
            track_boxes, track_ids = self._bytetrack.update(boxes, confs)

        # Filter by minimum box area
        valid = []
        for box, tid in zip(track_boxes, track_ids):
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area >= self.cfg.min_box_area:
                valid.append((box, tid))

        if valid:
            track_boxes, track_ids = zip(*valid)
            track_boxes = np.array(track_boxes, dtype=np.float32)
            track_ids   = np.array(track_ids, dtype=np.int32)
        else:
            track_boxes = np.empty((0, 4), dtype=np.float32)
            track_ids   = np.empty(0, dtype=np.int32)

        # Update velocity & direction state
        states = []
        for box, tid in zip(track_boxes, track_ids):
            state = self._update_state(int(tid), box)
            states.append(state)

        return TrackerResult(boxes_xyxy=track_boxes,
                             track_ids=track_ids,
                             tracks=states)

    # ─── Crowd-level statistics ───────────────────────────────────────────────

    def crowd_velocity_variance(self) -> float:
        """Population-level speed variance across all active tracks."""
        speeds = [s.speed for s in self._states.values() if s.age > 3]
        if len(speeds) < 2:
            return 0.0
        return float(np.var(speeds))

    def direction_chaos_fraction(self) -> float:
        """Fraction of tracks showing reversal behaviour."""
        active = [s for s in self._states.values() if s.age > 5]
        if not active:
            return 0.0
        chaotic = sum(1 for s in active if s.direction_reversal_score() > 0.3)
        return chaotic / len(active)

    def active_track_count(self) -> int:
        return len(self._states)

    # ─── Internal helpers ─────────────────────────────────────────────────────

    def _update_supervision(self, boxes, confs, frame):
        import supervision as sv

        if len(boxes) == 0:
            return np.empty((0,4), dtype=np.float32), np.empty(0, dtype=np.int32)

        det = sv.Detections(
            xyxy       = boxes,
            confidence = confs,
            class_id   = np.zeros(len(boxes), dtype=int),
        )
        tracked = self._bytetrack.update_with_detections(det)

        if len(tracked) == 0:
            return np.empty((0,4), dtype=np.float32), np.empty(0, dtype=np.int32)

        return (tracked.xyxy.astype(np.float32),
                tracked.tracker_id.astype(np.int32))

    def _update_state(self, tid: int, box: np.ndarray) -> TrackState:
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2

        if tid not in self._states:
            self._states[tid] = TrackState(track_id=tid)

        state = self._states[tid]

        if state.positions:
            prev_cx, prev_cy = state.positions[-1]
            vx = cx - prev_cx
            vy = cy - prev_cy
            state.velocities.append((vx, vy))

            speed = np.sqrt(vx**2 + vy**2)
            if speed > 1e-3:
                state.directions.append((vx / speed, vy / speed))

        state.positions.append((cx, cy))
        state.age += 1
        state.lost = 0
        return state

    def _cleanup_lost(self, active_ids: set[int], max_lost: int = 30):
        """Remove tracks not seen for > max_lost frames."""
        to_remove = []
        for tid, state in self._states.items():
            if tid not in active_ids:
                state.lost += 1
                if state.lost > max_lost:
                    to_remove.append(tid)
        for tid in to_remove:
            del self._states[tid]


# ─── Result container ─────────────────────────────────────────────────────────

@dataclass
class TrackerResult:
    boxes_xyxy: np.ndarray    # (N, 4) float32
    track_ids:  np.ndarray    # (N,)   int32
    tracks:     list[TrackState]


# ─── Fallback SORT tracker ────────────────────────────────────────────────────
# Minimal Kalman-filter IOU tracker when supervision is unavailable.

class _FallbackSORTTracker:
    """Lightweight SORT-like IOU tracker (no Kalman — positional only)."""

    def __init__(self, cfg: TrackingConfig):
        self.cfg       = cfg
        self._next_id  = 1
        self._tracks: dict[int, dict] = {}   # id → {box, age, lost}

    def update(self, boxes: np.ndarray, confs: np.ndarray):
        if len(boxes) == 0:
            for t in self._tracks.values():
                t["lost"] += 1
            self._prune()
            return np.empty((0,4), dtype=np.float32), np.empty(0, dtype=np.int32)

        # Compute IOU between detections and existing tracks
        track_ids  = list(self._tracks.keys())
        track_boxes = np.array([self._tracks[tid]["box"] for tid in track_ids]) \
                      if track_ids else np.empty((0,4))

        iou_mat = _iou_matrix(boxes, track_boxes)  # (D, T)

        matched_det  = set()
        matched_trk  = set()
        assignments  = {}   # track_id → box

        if iou_mat.size > 0:
            # Greedy matching
            for _ in range(min(len(boxes), len(track_ids))):
                if iou_mat.size == 0:
                    break
                d, t = np.unravel_index(iou_mat.argmax(), iou_mat.shape)
                if iou_mat[d, t] < self.cfg.match_thresh:
                    break
                tid = track_ids[t]
                assignments[tid] = boxes[d]
                matched_det.add(d)
                matched_trk.add(t)
                iou_mat[d, :] = -1
                iou_mat[:, t] = -1

        # Update matched tracks
        for tid, box in assignments.items():
            self._tracks[tid]["box"]  = box
            self._tracks[tid]["age"] += 1
            self._tracks[tid]["lost"] = 0

        # Mark unmatched tracks as lost
        for i, tid in enumerate(track_ids):
            if i not in matched_trk:
                self._tracks[tid]["lost"] += 1

        # Create new tracks for unmatched detections
        for d, box in enumerate(boxes):
            if d not in matched_det and confs[d] >= self.cfg.track_thresh:
                self._tracks[self._next_id] = {"box": box, "age": 1, "lost": 0}
                self._next_id += 1

        self._prune()

        out_boxes, out_ids = [], []
        for tid, t in self._tracks.items():
            if t["lost"] == 0:
                out_boxes.append(t["box"])
                out_ids.append(tid)

        if not out_boxes:
            return np.empty((0,4), dtype=np.float32), np.empty(0, dtype=np.int32)
        return (np.array(out_boxes, dtype=np.float32),
                np.array(out_ids,   dtype=np.int32))

    def _prune(self):
        dead = [tid for tid, t in self._tracks.items()
                if t["lost"] > self.cfg.track_buffer]
        for tid in dead:
            del self._tracks[tid]


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IOU between (D,4) and (T,4) boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    ax1, ay1, ax2, ay2 = a[:,0], a[:,1], a[:,2], a[:,3]
    bx1, by1, bx2, by2 = b[:,0], b[:,1], b[:,2], b[:,3]

    inter_x1 = np.maximum(ax1[:,None], bx1[None,:])
    inter_y1 = np.maximum(ay1[:,None], by1[None,:])
    inter_x2 = np.minimum(ax2[:,None], bx2[None,:])
    inter_y2 = np.minimum(ay2[:,None], by2[None,:])

    inter_w = np.maximum(0, inter_x2 - inter_x1)
    inter_h = np.maximum(0, inter_y2 - inter_y1)
    inter   = inter_w * inter_h

    area_a  = (ax2 - ax1) * (ay2 - ay1)
    area_b  = (bx2 - bx1) * (by2 - by1)
    union   = area_a[:,None] + area_b[None,:] - inter

    return inter / np.maximum(union, 1e-6)
