"""
risk/risk_scorer.py
Composite risk score engine for stampede prediction.

Formula:
    risk = w_count   * (count / capacity)
         + w_density * (max_local_density / density_fluid_thresh)
         + w_velocity * (velocity_variance / sigma_var²)

Alert levels:
    GREEN  : risk < 0.60
    YELLOW : 0.60 ≤ risk < 1.20
    RED    : risk ≥ 1.20  OR any secondary trigger fires
"""

from __future__ import annotations

import time
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from config import RiskConfig, risk_cfg


class AlertLevel(Enum):
    GREEN  = "GREEN"
    YELLOW = "YELLOW"
    RED    = "RED"


# ─── Per-frame risk snapshot ─────────────────────────────────────────────────

@dataclass
class RiskSnapshot:
    timestamp:       float
    frame_idx:       int
    # Raw inputs
    count:           float
    max_density:     float      # people/m²
    velocity_var:    float      # crowd speed variance
    direction_chaos: float      # fraction of chaotic tracks [0,1]
    # Factor contributions
    count_factor:    float
    density_factor:  float
    velocity_factor: float
    # Composite score & alert
    raw_score:       float
    smoothed_score:  float
    alert:           AlertLevel
    is_dense_mode:   bool  = False
    # Triggered secondary conditions
    triggers:        list[str] = field(default_factory=list)

    @property
    def is_alert(self) -> bool:
        return self.alert == AlertLevel.RED

    def summary(self) -> str:
        mode_tag = " [DENSE]" if self.is_dense_mode else ""
        return (f"[{self.alert.value:6s}]{mode_tag} score={self.smoothed_score:.3f} "
                f"| count={self.count:.0f} | density={self.max_density:.2f}/m² "
                f"| vel_var={self.velocity_var:.1f} "
                f"| chaos={self.direction_chaos:.2f}")


# ─── Main risk scorer ────────────────────────────────────────────────────────

class RiskScorer:
    """
    Maintains a rolling window of risk scores and computes
    smoothed composite risk each frame.

    Usage:
        scorer = RiskScorer()
        snap = scorer.score(
            count=150,
            max_density=4.5,
            velocity_var=22.0,
            direction_chaos=0.12,
            yolo_count=148,
            frame_idx=100,
        )
        print(snap.summary())
    """

    def __init__(self, cfg: RiskConfig = risk_cfg):
        self.cfg    = cfg
        self._history: deque[float] = deque(maxlen=cfg.smoothing_window)
        self._count_history: deque[float] = deque(maxlen=cfg.growth_window_frames)
        self._density_history: deque[float] = deque(maxlen=cfg.smoothing_window)
        self._frame_idx = 0

    # ─── Main scoring entry point ─────────────────────────────────────────────

    def score(self, *,
              count:           float,
              max_density:     float,
              velocity_var:    float,
              direction_chaos: float,
              yolo_count:      int   = 0,
              frame_idx:       int   = 0,
              is_dense_mode:   bool  = False) -> RiskSnapshot:
        """
        Args:
            count         : crowd count (CSRNet or YOLO, whichever is higher).
            max_density   : peak local crowd density in people/m².
            velocity_var  : population-level speed variance (pixels²/frame²).
            direction_chaos: fraction of tracks showing direction reversal.
            yolo_count    : raw YOLO person detection count.
            frame_idx     : current frame number.

        Returns:
            RiskSnapshot with full diagnostics.
        """
        self._frame_idx = frame_idx
        self._count_history.append(count)
        self._density_history.append(max_density)

        # ── Factor calculation (4-factor formula) ──
        count_factor    = self._count_factor(count)
        density_factor  = self._density_factor(max_density)
        velocity_factor = self._velocity_factor(velocity_var)
        chaos_factor    = min(direction_chaos / max(self.cfg.direction_chaos_frac, 1e-6), 2.0)

        raw = (self.cfg.weight_count    * count_factor
             + self.cfg.weight_density  * density_factor
             + self.cfg.weight_velocity * velocity_factor
             + self.cfg.weight_chaos    * chaos_factor)

        self._history.append(raw)
        smoothed = float(np.mean(self._history))

        # ── Secondary trigger checks ──
        triggers = []
        if self._density_spike_triggered():
            triggers.append("density_spike (rapid increase)")
        if self._count_growth_triggered():
            triggers.append("rapid_count_growth")
        if direction_chaos >= self.cfg.direction_chaos_frac:
            triggers.append(f"direction_chaos ({direction_chaos:.2f})")

        # ── Alert level ──
        # Density floor: density > 4/m² guarantees at minimum YELLOW
        density_floor = max_density >= self.cfg.density_medium_thresh

        if smoothed >= self.cfg.thresh_warn or len(triggers) >= 2:
            # RED requires either high composite score OR 2+ triggers
            alert = AlertLevel.RED
        elif smoothed >= self.cfg.thresh_safe or density_floor or len(triggers) >= 1:
            # YELLOW for moderate score, high density floor, or single trigger
            alert = AlertLevel.YELLOW
        else:
            alert = AlertLevel.GREEN

        return RiskSnapshot(
            timestamp       = time.time(),
            frame_idx       = frame_idx,
            count           = count,
            max_density     = max_density,
            velocity_var    = velocity_var,
            direction_chaos = direction_chaos,
            count_factor    = count_factor,
            density_factor  = density_factor,
            velocity_factor = velocity_factor,
            raw_score       = raw,
            smoothed_score  = smoothed,
            alert           = alert,
            is_dense_mode   = is_dense_mode,
            triggers        = triggers,
        )

    # ─── History helpers ──────────────────────────────────────────────────────

    def trend(self) -> float:
        """
        Linear trend of recent risk scores.
        Positive = worsening, negative = improving.
        Returns slope per frame.
        """
        h = list(self._history)
        if len(h) < 5:
            return 0.0
        x = np.arange(len(h), dtype=float)
        slope = np.polyfit(x, h, 1)[0]
        return float(slope)

    def reset(self):
        self._history.clear()
        self._count_history.clear()
        self._density_history.clear()

    # ─── Factor computations ─────────────────────────────────────────────────

    def _count_factor(self, count: float) -> float:
        """Normalised count relative to venue capacity."""
        return min(count / max(self.cfg.venue_capacity, 1), 2.0)

    def _density_factor(self, density: float) -> float:
        """Normalised density relative to fluid-motion threshold."""
        return min(density / max(self.cfg.density_fluid_thresh, 1e-6), 2.0)

    def _velocity_factor(self, velocity_var: float) -> float:
        """Normalised velocity variance relative to calibrated sigma."""
        sigma2 = self.cfg.velocity_sigma ** 2
        return min(velocity_var / max(sigma2, 1e-6), 2.0)

    def _count_growth_triggered(self) -> bool:
        """
        Returns True if crowd count grew by more than growth_rate in the
        last growth_window_frames frames.
        """
        h = list(self._count_history)
        if len(h) < 10:
            return False
        old = np.mean(h[:5])
        new = np.mean(h[-5:])
        if old < 1:
            return False
        return (new - old) / old >= self.cfg.count_growth_rate

    def _density_spike_triggered(self) -> bool:
        """
        Returns True if density increased rapidly (rate-of-change),
        not just because it is high in absolute terms.
        """
        h = list(self._density_history)
        if len(h) < 5:
            return False
        old = np.mean(h[:3])
        new = np.mean(h[-3:])
        return (new - old) > self.cfg.density_spike_rate


# ─── Alert renderer (colour + text) ──────────────────────────────────────────

ALERT_COLORS = {
    AlertLevel.GREEN:  (0, 200, 80),
    AlertLevel.YELLOW: (0, 180, 255),
    AlertLevel.RED:    (0, 0, 255),
}

ALERT_TEXT = {
    AlertLevel.GREEN:  "SAFE — Normal crowd flow",
    AlertLevel.YELLOW: "CAUTION — Monitor closely",
    AlertLevel.RED:    "ALERT — STAMPEDE RISK",
}


def alert_color(level: AlertLevel) -> tuple[int, int, int]:
    return ALERT_COLORS[level]


def alert_text(level: AlertLevel) -> str:
    return ALERT_TEXT[level]
