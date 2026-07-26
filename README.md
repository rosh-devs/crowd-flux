# Stampede Prediction System

An advanced, real-time computer vision pipeline designed to monitor crowd density and predict potential stampede risks. The system leverages state-of-the-art Deep Learning models to analyze video feeds and provide actionable risk scores to prevent crowd disasters.

## 🚀 Features

- **Hybrid Detection:** Combines **YOLO26 NMS-Free** for precise individual person tracking and **CSRNet** for accurate crowd density estimation in highly congested scenes.
- **Robust Tracking:** Uses **ByteTrack** to monitor crowd velocity variance and direction chaos.
- **Smart Fallback Mechanism:** Automatically relies on CSRNet for density estimation when YOLO struggles in extremely dense scenarios.
- **Risk Scoring Engine:** Computes a composite risk score based on crowd count, maximum density, velocity variance, and direction chaos.
- **Real-Time Dashboard:** Annotated video output with bounding boxes, density heatmaps, track trails, and a metrics side-panel.
- **Event Logging:** Logs alerts (GREEN, YELLOW, RED) based on configured capacity and thresholds.
- **Hardware Acceleration:** Supports GPU (CUDA) and CPU inference.

## 📁 Project Structure

```text
├── config.py             # Central configuration (thresholds, paths, model settings)
├── main.py               # Main inference pipeline orchestrator
├── data/                 # Datasets and annotations
├── logs/                 # System execution logs
├── models/               # YOLO and CSRNet model wrappers
├── output/               # Saved output videos and alert event logs
├── risk/                 # Risk scoring logic and calculations
├── tracking/             # ByteTrack-based crowd object tracking
├── training/             # Scripts for model training (e.g., CSRNet)
├── utils/                # Helper utilities (video reading, FPS counter, logging)
├── visualization/        # Dashboard rendering and heatmap overlays
├── weights/              # Pre-trained model weights (e.g. YOLO, CSRNet)
```

## 🛠️ Prerequisites

This project utilizes Python and relies on robust computer vision libraries. It is recommended to use `uv` for dependency management:

- Python 3.10+
- `uv` package manager (optional but recommended due to the `uv.lock` file)

### Installation

1. Close the repository or navigate to the project root.
2. Ensure you have the required pre-trained weights in the `weights/` directory:
   - `yolo26x.pt` (or equivalent YOLO11 weights depending on your setup)
   - `csrnet_best.pth`
3. Install dependencies:
   ```bash
   uv sync
   ```
   *Alternatively, activate your virtual environment and install via pip if a `requirements.txt` is present.*

## 💻 Usage

Run the main pipeline using `main.py`. The script accepts various video sources, including webcams, local files, and RTSP streams.

**Run with Webcam (Default):**
```bash
python main.py --source 0
```

**Run with a Video File:**
```bash
python main.py --source path/to/crowd.mp4
```

**Run with an RTSP Stream:**
```bash
python main.py --source rtsp://192.168.1.10:554/stream
```

**Headless Mode (No Display, Save Output to `output/`):**
```bash
python main.py --source crowd.mp4 --no-show --save
```

**Override Risk Alert Thresholds:**
```bash
python main.py --source 0 --capacity 300 --thresh-warn 1.0
```

**Force CPU Inference:**
```bash
python main.py --source 0 --device cpu
```

## ⚙️ Configuration

Global configurations are stored in `config.py`. You can tweak the following:
- Risk weighting (`weight_count`, `weight_density`, `weight_velocity`, `weight_chaos`).
- Alert thresholds (`thresh_safe`, `thresh_warn`).
- Target venue capacity (`venue_capacity`).
- YOLO confidence and CSRNet inference stride thresholds.

For a detailed explanation of operations, refer to the [User Manual](USER_MANUAL.md).
