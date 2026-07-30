# User Manual: Stampede Prediction System

Welcome to the User Manual for the **Stampede Prediction System**. This guide provides a detailed overview of how to operate, configure, and interpret the outputs of the real-time crowd monitoring and risk prediction application.

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Getting Started](#2-getting-started)
3. [Running the Application](#3-running-the-application)
4. [Command Line Arguments](#4-command-line-arguments)
5. [Keyboard Controls](#5-keyboard-controls)
6. [Interpreting the Dashboard](#6-interpreting-the-dashboard)
7. [Alert Systems and Logs](#7-alert-systems-and-logs)

---

## 1. Introduction
The Stampede Prediction System uses deep learning to monitor crowd dynamics. It analyzes video feeds using **YOLO** (for individual detection), **CSRNet** (for density estimation), and **ByteTrack** (for tracking movements). By calculating a composite risk score based on density, velocity, and chaos, it predicts potential stampede conditions before they happen.

## 2. Getting Started
Before running the system, ensure your environment is set up.
1. Place the required weights in the `weights/` directory (e.g., `yolo26x.pt` or `yolo11x.pt` and `csrnet_best.pth`).
2. Verify all dependencies are installed. The project uses `uv` for dependency management:
   ```bash
   uv sync
   ```

## 3. Running the Application
The core pipeline is initiated through `main.py`. The system automatically opens the configured video source, processes each frame, and outputs the result with visual overlays.

**Basic Usage:**
```bash
# To run on webcam 0
python main.py --source 0

# To run on a video file
python main.py --source my_video.mp4
```

## 4. Command Line Arguments
You can override default settings directly from the terminal. 

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--source` | Video source: webcam index (`0`), file path, or RTSP URL | `0` (webcam index 0) |
| `--width` | Capture width (webcam only) | `1280` |
| `--height` | Capture height (webcam only) | `720` |
| `--no-show` | Disable the OpenCV visualization window completely | Disabled |
| `--no-dashboard` | Disable the side-panel dashboard overlay | Disabled |
| `--no-heatmap` | Disable the density heatmap overlay | Disabled |
| `--save` | Save the annotated output video to the `output/` directory | Disabled |
| `--device` | Choose the inference device (`cuda` or `cpu`) | Reads from `config.py` |
| `--capacity` | Target venue capacity to normalise crowd counts against | Reads from `config.py` |
| `--thresh-warn`| Risk score threshold above which a RED alert is triggered | Reads from `config.py` |
| `--conf` | Confidence threshold for the YOLO detector | `0.15` (from config) |

**Example:**
To analyze an RTSP camera feed on the CPU without displaying the UI but saving the output:
```bash
python main.py --source rtsp://10.0.0.1/feed --device cpu --no-show --save
```

## 5. Keyboard Controls
When the visualizer window is running (i.e. `--no-show` is not used), you can use the following keyboard shortcuts on the active window:

- **`q` or `ESC`**: Quit the application and shut down the pipeline cleanly.
- **`h`**: Toggle the **Heatmap** overlay on/off.
- **`t`**: Toggle the tracking **Trails** on/off.
- **`b`**: Toggle the YOLO bounding **Boxes** on/off.
- **`d`**: Toggle the side-panel **Dashboard** on/off.

## 6. Interpreting the Dashboard
The system renders a comprehensive dashboard overlay to explain the crowd dynamics in real-time. The dashboard reveals metrics like:

- **Crowd Count:** The number of people detected. Uses YOLO counts by default but intelligently falls back to CSRNet count during extreme crowd density.
- **Maximum Density:** The highest number of people per square meter in the scene.
- **Velocity Variance:** Spikes when people move erratically or at wildly varying speeds.
- **Direction Chaos:** A percentage indicating what fraction of the crowd is moving in chaotic or reverse directions.
- **Overall Risk Score:** A composite numerical float representing the immediate danger level.

### Smart Fallback (Dense Mode)
When the system detects massive crowds where individual YOLO boxes fail to detect individuals accurately, it switches into **[DENSE MODE]**. In this mode, metrics like chaos are derived directly from changes in the CSRNet heatmap instead of ByteTrack objects.

## 7. Alert Systems and Logs
Based on the derived Risk Score, the system dictates three levels of alerts:

1. **GREEN (Low Risk):** Typical crowd flow. Risk score is comfortably below the warning threshold.
2. **YELLOW (Warning):** Crowd density is rising, or there is abnormal velocity/chaos detected. Staff should remain vigilant.
3. **RED (Critical Alert):** The risk score has breached the predefined threshold (`--thresh-warn`). High likelihood of stampede.

All alerts and periodic status summaries are logged to a CSV file explicitly:
`output/alert_events.csv`

System behaviors and informational prints are additionally logged to the terminal window in real-time.
