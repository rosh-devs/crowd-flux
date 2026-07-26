"""
main.py — Stampede Prediction System — Main Pipeline

Orchestrates the full inference pipeline:
    VideoSource → YOLOv11 → ByteTrack → CSRNet → RiskScorer → Dashboard

Usage:
    # Webcam
    python main.py --source 0

    # Video file
    python main.py --source path/to/crowd.mp4

    # RTSP stream
    python main.py --source rtsp://192.168.1.10:554/stream

    # Run headless (no display), save output video
    python main.py --source crowd.mp4 --no-show --save

    # Override alert thresholds
    python main.py --source 0 --capacity 300 --thresh-warn 1.0

    # Use CPU only (no GPU)
    python main.py --source 0 --device cpu
"""

import argparse
import sys
import signal
import time
from pathlib import Path

import cv2
import numpy as np

# ── Project imports ──────────────────────────────────────────────────────────
from config import (yolo_cfg, csrnet_cfg, tracking_cfg,
                    risk_cfg, viz_cfg, fallback_cfg, OUTPUT_DIR)
from models.yolo_detector   import YOLODetector
from models.csrnet_inference import CSRNetInference
from tracking.tracker        import StampedeTracker
from risk.risk_scorer        import RiskScorer
from visualization.dashboard import Dashboard
from utils.helpers           import (VideoSource, VideoWriter,
                                     AlertLogger, FPSCounter, get_logger)


logger = get_logger("Stampede")


# ─── Signal handler for clean shutdown ───────────────────────────────────────

_RUNNING = True

def _sigint_handler(sig, frame):
    global _RUNNING
    logger.info("Interrupt received — shutting down...")
    _RUNNING = False

signal.signal(signal.SIGINT,  _sigint_handler)
signal.signal(signal.SIGTERM, _sigint_handler)


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run(args):
    global _RUNNING

    # ── Patch configs from CLI args ──
    if args.device:
        yolo_cfg.device   = args.device
        csrnet_cfg.device = args.device

    if args.capacity:
        risk_cfg.venue_capacity = args.capacity

    if args.thresh_warn:
        risk_cfg.thresh_warn = args.thresh_warn

    if not args.show_heatmap:
        viz_cfg.show_heatmap = False

    viz_cfg.show_dashboard = not args.no_dashboard

    # ── Initialise components ──
    logger.info("Initialising models...")
    detector = YOLODetector(yolo_cfg)
    csrnet   = CSRNetInference(csrnet_cfg)
    tracker  = StampedeTracker(tracking_cfg)
    scorer   = RiskScorer(risk_cfg)
    dash     = Dashboard(viz_cfg)
    fps_ctr  = FPSCounter(window=30)

    # ── Alert event logger ──
    alert_log_path = str(OUTPUT_DIR / "alert_events.csv")
    alert_logger   = AlertLogger(alert_log_path)

    # ── Open video source ──
    try:
        source = VideoSource(
            args.source,
            width=args.width, height=args.height)
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)

    # ── Video writer ──
    writer = None
    if args.save or viz_cfg.save_output:
        ts       = time.strftime("%Y%m%d_%H%M%S")
        out_path = str(OUTPUT_DIR / f"stampede_{ts}.mp4")
        # We don't know output width until first frame; defer creation.

    # ── Window ──
    if not args.no_show:
        cv2.namedWindow(viz_cfg.window_name, cv2.WINDOW_NORMAL)

    # ─── Main loop ───────────────────────────────────────────────────────────
    frame_idx  = 0
    first_frame = True

    logger.info(f"Pipeline running | source={args.source}")
    logger.info("Press Q to quit.\n")

    while _RUNNING:
        ok, frame = source.read()
        if not ok:
            logger.info("End of stream.")
            break

        frame_idx += 1
        fps_ctr.tick()

        # ── 1. Detection ──────────────────────────────────────────────────
        boxes, confs, yolo_count = detector.detect(frame)

        # ── 2. Tracking ───────────────────────────────────────────────────
        track_result = tracker.update(boxes, confs, frame)

        # ── 3. Density estimation ─────────────────────────────────────────
        csr_out      = csrnet.infer(frame)
        csr_count    = csr_out["count"]
        density_map  = csr_out["density_map"]
        density_vis  = csr_out["density_vis"]

        # ── 3a. Dense-scene fallback ──────────────────────────────────────
        #  When YOLO is overwhelmed (low detections) but CSRNet says the
        #  scene is dense, switch to density-only risk estimation.
        is_dense_mode = (yolo_count < fallback_cfg.yolo_low_thresh and
                         csr_count  > fallback_cfg.csrnet_high_thresh)

        pixels_per_m = getattr(args, "pixels_per_m", 30.0)

        if is_dense_mode:
            # Derive all signals from CSRNet density map
            effective_count = csr_count
            max_density = csrnet.global_density_per_m2(
                density_map, pixels_per_m=pixels_per_m)
            density_change = csrnet.temporal_density_change(density_map)
            # Use density temporal change as a proxy for crowd chaos
            dir_chaos = min(
                density_change / fallback_cfg.density_change_chaos_thresh, 1.0)
            vel_var = tracker.crowd_velocity_variance()  # may be low / 0

            if frame_idx % 30 == 0:
                logger.info(f"  [DENSE MODE] YOLO={yolo_count} CSRNet={csr_count:.0f}"
                            f" | density_change={density_change:.3f}")
        else:
            # Normal mode: use whichever count is higher
            effective_count = max(yolo_count, csr_count)
            max_density = csrnet.max_local_density(
                density_map,
                patch_size_m=1.0,
                pixels_per_m=pixels_per_m,
            )
            vel_var   = tracker.crowd_velocity_variance()
            dir_chaos = tracker.direction_chaos_fraction()
            # Still track temporal changes for future transitions
            csrnet.temporal_density_change(density_map)

        # ── 4. Risk scoring ───────────────────────────────────────────────

        snap = scorer.score(
            count           = effective_count,
            max_density     = max_density,
            velocity_var    = vel_var,
            direction_chaos = dir_chaos,
            yolo_count      = yolo_count,
            frame_idx       = frame_idx,
            is_dense_mode   = is_dense_mode,
        )

        # ── 5. Log alerts ─────────────────────────────────────────────────
        alert_logger.log(snap)

        if snap.is_alert:
            logger.warning(
                f"  ALERT frame={frame_idx:6d} | {snap.summary()}")
        elif frame_idx % 30 == 0:
            logger.info(f"  frame={frame_idx:6d} | {snap.summary()}"
                        f" | FPS={fps_ctr.fps:.1f}")

        # ── 6. Dashboard render ───────────────────────────────────────────
        out_frame = dash.render(frame, density_vis, track_result,
                                snap, frame_idx)

        # ── 7. Display ────────────────────────────────────────────────────
        if not args.no_show:
            cv2.imshow(viz_cfg.window_name, out_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                logger.info("User quit.")
                break
            # Toggle overlays with keys
            if key == ord("h"):
                viz_cfg.show_heatmap  = not viz_cfg.show_heatmap
            if key == ord("t"):
                viz_cfg.show_tracks   = not viz_cfg.show_tracks
            if key == ord("b"):
                viz_cfg.show_boxes    = not viz_cfg.show_boxes
            if key == ord("d"):
                viz_cfg.show_dashboard = not viz_cfg.show_dashboard

        # ── 8. Write output video ─────────────────────────────────────────
        if args.save or viz_cfg.save_output:
            if writer is None:
                out_h, out_w = out_frame.shape[:2]
                writer = VideoWriter(out_path, viz_cfg.output_fps,
                                     (out_w, out_h))
            writer.write(out_frame)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    source.release()
    if writer:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    logger.info(f"Done. Processed {frame_idx} frames.")
    logger.info(f"Alert log: {alert_log_path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stampede Prediction System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Source
    p.add_argument("--source",   default="0",
                   help="Video source: webcam index, file path, or RTSP URL")
    p.add_argument("--width",    type=int,   default=1280,
                   help="Capture width (webcam only)")
    p.add_argument("--height",   type=int,   default=720,
                   help="Capture height (webcam only)")

    # Display
    p.add_argument("--no-show",      action="store_true",
                   help="Disable OpenCV window")
    p.add_argument("--no-dashboard", action="store_true",
                   help="Disable side-panel dashboard")
    p.add_argument("--no-heatmap",   dest="show_heatmap",
                   action="store_false", default=True,
                   help="Disable density heatmap overlay")

    # Output
    p.add_argument("--save",    action="store_true",
                   help="Save annotated video to output/")

    # Model settings
    p.add_argument("--device",  type=str,   default=None,
                   help="Inference device: cuda or cpu")
    p.add_argument("--conf",    type=float, default=None,
                   help="YOLO confidence threshold")
    p.add_argument("--stride",  type=int,   default=None,
                   help="CSRNet inference stride (frames)")

    # Risk / alert settings
    p.add_argument("--capacity",    type=int,   default=None,
                   help="Venue capacity for count normalisation")
    p.add_argument("--thresh-warn", type=float, default=None,
                   help="Risk score threshold for RED alert")
    p.add_argument("--pixels-per-m", type=float, default=30.0,
                   help="Camera calibration: pixels per metre")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Apply quick overrides
    if args.conf:
        yolo_cfg.conf_thresh = args.conf
    if args.stride:
        csrnet_cfg.inference_stride = args.stride

    # Convert source to int if it's a digit string
    if isinstance(args.source, str) and args.source.isdigit():
        args.source = int(args.source)

    run(args)