"""
visualization/dashboard.py
Real-time OpenCV dashboard for the stampede prediction system.

Layout (16:9 frame):
┌────────────────────────────────────┬────────────┐
│  Main video with overlays          │  Side panel│
│  · density heatmap (alpha blend)   │  · Alert   │
│  · bounding boxes                  │  · Stats   │
│  · track trails                    │  · Chart   │
│  · count label                     │  · Triggers│
└────────────────────────────────────┴────────────┘
"""

from __future__ import annotations

import cv2
import numpy as np
from collections import deque
from typing import Optional

from tracking.tracker import TrackerResult, TrackState
from risk.risk_scorer import RiskSnapshot, AlertLevel, alert_color, alert_text
from config import VizConfig, viz_cfg


# BGR colour constants
_WHITE  = (255, 255, 255)
_BLACK  = (0, 0, 0)
_GRAY   = (100, 100, 100)
_DARK   = (20, 20, 30)


class Dashboard:
    """
    Composites all visual layers into a single annotated frame and
    renders a side-panel dashboard.

    Usage:
        dash = Dashboard()
        out  = dash.render(frame, density_vis, track_result, snap, frame_idx)
        cv2.imshow("Stampede", out)
    """

    def __init__(self, cfg: VizConfig = viz_cfg):
        self.cfg = cfg
        self._risk_history: deque[float] = deque(maxlen=120)
        self._alert_history: deque[AlertLevel] = deque(maxlen=120)
        # Per-track colour (consistent across frames)
        self._track_colors: dict[int, tuple] = {}
        self._trail_history: dict[int, deque] = {}
        self._fps_deque: deque[float] = deque(maxlen=30)
        self._last_ts: Optional[float] = None

    # ─── Main render entry point ──────────────────────────────────────────────

    def render(self,
               frame:       np.ndarray,
               density_vis: np.ndarray,
               track_result: TrackerResult,
               snap:        RiskSnapshot,
               frame_idx:   int) -> np.ndarray:
        """
        Build the full annotated output frame.

        Args:
            frame       : original BGR frame.
            density_vis : colourised density heatmap (same size as frame).
            track_result: ByteTrack output with IDs and states.
            snap        : risk snapshot for this frame.
            frame_idx   : current frame number.

        Returns:
            Composite BGR image for display / writing.
        """
        import time
        now = time.time()
        if self._last_ts:
            self._fps_deque.append(1.0 / max(now - self._last_ts, 1e-6))
        self._last_ts = now

        self._risk_history.append(snap.smoothed_score)
        self._alert_history.append(snap.alert)

        # ── Step 1: blend heatmap onto frame ──
        canvas = self._blend_heatmap(frame, density_vis)

        # ── Step 2: draw bounding boxes ──
        if self.cfg.show_boxes:
            canvas = self._draw_boxes(canvas, track_result, snap)

        # ── Step 3: draw track trails ──
        if self.cfg.show_tracks:
            canvas = self._draw_trails(canvas, track_result)

        # ── Step 4: top-left HUD ──
        canvas = self._draw_hud(canvas, snap, frame_idx)

        # ── Step 5: alert banner (RED only) ──
        if snap.alert == AlertLevel.RED:
            canvas = self._draw_alert_banner(canvas, snap)

        if not self.cfg.show_dashboard:
            return canvas

        # ── Step 6: side panel ──
        panel = self._build_panel(snap, frame_idx)
        # Resize panel to match frame height
        panel = cv2.resize(panel, (self.cfg.dashboard_width, canvas.shape[0]))

        return np.hstack([canvas, panel])

    # ─── Layer renderers ─────────────────────────────────────────────────────

    def _blend_heatmap(self, frame: np.ndarray,
                       density_vis: np.ndarray) -> np.ndarray:
        if not self.cfg.show_heatmap or density_vis is None:
            return frame.copy()
        if density_vis.shape[:2] != frame.shape[:2]:
            density_vis = cv2.resize(density_vis, (frame.shape[1], frame.shape[0]))
        return cv2.addWeighted(frame, 1.0 - self.cfg.heatmap_alpha,
                               density_vis, self.cfg.heatmap_alpha, 0)

    def _draw_boxes(self, canvas: np.ndarray,
                    result: TrackerResult,
                    snap: RiskSnapshot) -> np.ndarray:
        color = alert_color(snap.alert)
        for box, tid in zip(result.boxes_xyxy, result.track_ids):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            label = f"#{int(tid)}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.35, 1)
            cv2.rectangle(canvas, (x1, y1 - th - 4), (x1 + tw + 2, y1),
                          color, -1)
            cv2.putText(canvas, label, (x1 + 1, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, _BLACK, 1,
                        cv2.LINE_AA)
        return canvas

    def _draw_trails(self, canvas: np.ndarray,
                     result: TrackerResult) -> np.ndarray:
        for state in result.tracks:
            tid   = state.track_id
            color = self._track_color(tid)

            if tid not in self._trail_history:
                self._trail_history[tid] = deque(
                    maxlen=self.cfg.track_tail_length)
            if state.positions:
                self._trail_history[tid].append(state.positions[-1])

            pts = list(self._trail_history[tid])
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                c = tuple(int(ch * alpha) for ch in color)
                cv2.line(canvas, (int(pts[i-1][0]), int(pts[i-1][1])),
                         (int(pts[i][0]),   int(pts[i][1])),
                         c, 1, cv2.LINE_AA)
        return canvas

    def _draw_hud(self, canvas: np.ndarray,
                  snap: RiskSnapshot, frame_idx: int) -> np.ndarray:
        """Top-left HUD: count, FPS, score."""
        fps = np.mean(self._fps_deque) if self._fps_deque else 0
        lines = [
            f"Frame : {frame_idx}",
            f"FPS   : {fps:.1f}",
            f"Count : {int(snap.count)}",
            f"Density: {snap.max_density:.2f}/m2",
            f"Score : {snap.smoothed_score:.3f}",
        ]
        x, y = 8, 18
        for line in lines:
            cv2.putText(canvas, line, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _BLACK, 3, cv2.LINE_AA)
            cv2.putText(canvas, line, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA)
            y += 18
        return canvas

    def _draw_alert_banner(self, canvas: np.ndarray,
                           snap: RiskSnapshot) -> np.ndarray:
        """Full-width flashing RED banner at the top."""
        H, W = canvas.shape[:2]
        banner_h = 40
        cv2.rectangle(canvas, (0, 0), (W, banner_h), (0, 0, 200), -1)
        text  = f"⚠  {alert_text(snap.alert)}  |  score={snap.smoothed_score:.2f}"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
        tx = (W - tw) // 2
        cv2.putText(canvas, text, (tx, 28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, _WHITE, 2, cv2.LINE_AA)
        return canvas

    # ─── Side panel builder ───────────────────────────────────────────────────

    def _build_panel(self, snap: RiskSnapshot, frame_idx: int) -> np.ndarray:
        W = self.cfg.dashboard_width
        H = 720  # will be resized to match actual frame height
        panel = np.full((H, W, 3), 18, dtype=np.uint8)

        y = 0
        y = self._panel_header(panel, snap, y, W)
        y = self._panel_stats(panel, snap, y, W)
        y = self._panel_chart(panel, y, W)
        y = self._panel_factors(panel, snap, y, W)
        y = self._panel_triggers(panel, snap, y, W)
        return panel

    def _panel_header(self, panel, snap, y, W):
        color = alert_color(snap.alert)
        cv2.rectangle(panel, (0, y), (W, y + 60), color, -1)

        level_text = snap.alert.value
        cv2.putText(panel, level_text, (10, y + 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, _BLACK, 3, cv2.LINE_AA)
        cv2.putText(panel, level_text, (10, y + 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, _WHITE, 1, cv2.LINE_AA)

        sub = alert_text(snap.alert)
        cv2.putText(panel, sub, (10, y + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, _BLACK, 2, cv2.LINE_AA)
        return y + 68

    def _panel_stats(self, panel, snap, y, W):
        stats = [
            ("People Count",   f"{int(snap.count)}"),
            ("Peak Density",   f"{snap.max_density:.2f} /m\xb2"),
            ("Risk Score",     f"{snap.smoothed_score:.3f}"),
            ("Velocity Var",   f"{snap.velocity_var:.1f}"),
            ("Dir Chaos",      f"{snap.direction_chaos:.2f}"),
        ]
        cv2.putText(panel, "LIVE STATS", (10, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 180, 255), 1, cv2.LINE_AA)
        y += 20
        for label, val in stats:
            cv2.putText(panel, label, (10, y + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(val, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(panel, val, (W - tw - 8, y + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, _WHITE, 1, cv2.LINE_AA)
            cv2.line(panel, (10, y + 17), (W - 10, y + 17),
                     (40, 40, 50), 1)
            y += 22
        return y + 5

    def _panel_chart(self, panel, y, W):
        """Draw rolling risk-score sparkline."""
        chart_h = 80
        cv2.putText(panel, "RISK TREND", (10, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 180, 255), 1, cv2.LINE_AA)
        y += 16

        chart_rect = (5, y, W - 5, y + chart_h)
        cv2.rectangle(panel, chart_rect[:2], chart_rect[2:], (35, 35, 45), -1)
        cv2.rectangle(panel, chart_rect[:2], chart_rect[2:], (60, 60, 80), 1)

        # Draw threshold lines
        def score_to_y(s):
            return int(y + chart_h - (s / 2.0) * chart_h)

        # Threshold lines
        for thresh, col in [(0.60, (0,200,80)), (1.20, (0,0,220))]:
            ty = score_to_y(thresh)
            cv2.line(panel, (5, ty), (W - 5, ty), col, 1)

        # Plot sparkline
        history = list(self._risk_history)
        if len(history) > 1:
            xs = np.linspace(5, W - 5, len(history)).astype(int)
            pts = [(int(xs[i]), score_to_y(min(history[i], 2.0)))
                   for i in range(len(history))]
            for i in range(1, len(pts)):
                a_level = list(self._alert_history)[i] \
                          if i < len(self._alert_history) else AlertLevel.GREEN
                col = alert_color(a_level)
                cv2.line(panel, pts[i-1], pts[i], col, 2, cv2.LINE_AA)

        y += chart_h + 8
        return y

    def _panel_factors(self, panel, snap, y, W):
        """Stacked bar for factor contributions."""
        cv2.putText(panel, "RISK FACTORS", (10, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 180, 255), 1, cv2.LINE_AA)
        y += 18

        factors = [
            ("Count",    snap.count_factor,    (0, 180, 255)),
            ("Density",  snap.density_factor,  (0, 130, 255)),
            ("Velocity", snap.velocity_factor, (130, 80, 255)),
        ]
        bar_w = W - 90

        for label, val, col in factors:
            cv2.putText(panel, label, (10, y + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA)
            # Background bar
            cv2.rectangle(panel, (85, y), (85 + bar_w, y + 12),
                          (40, 40, 50), -1)
            # Filled bar (clamped to 2.0 max)
            fill = int(bar_w * min(val, 2.0) / 2.0)
            cv2.rectangle(panel, (85, y), (85 + fill, y + 12), col, -1)
            # Value text
            cv2.putText(panel, f"{val:.2f}", (85 + fill + 3, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, _WHITE, 1, cv2.LINE_AA)
            y += 18
        return y + 5

    def _panel_triggers(self, panel, snap, y, W):
        """Show active secondary triggers."""
        cv2.putText(panel, "ACTIVE TRIGGERS", (10, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 180, 255), 1, cv2.LINE_AA)
        y += 18
        if not snap.triggers:
            cv2.putText(panel, "None", (10, y + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 80), 1, cv2.LINE_AA)
            y += 16
        else:
            for t in snap.triggers:
                cv2.putText(panel, f"! {t}", (10, y + 11),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 80, 255), 1, cv2.LINE_AA)
                y += 16
        return y + 5

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _track_color(self, tid: int) -> tuple[int,int,int]:
        if tid not in self._track_colors:
            rng = np.random.RandomState(tid * 31 % 256)
            h   = int(rng.randint(0, 180))
            hsv = np.array([[[h, 200, 220]]], dtype=np.uint8)
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            self._track_colors[tid] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
        return self._track_colors[tid]
