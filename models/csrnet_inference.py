"""
models/csrnet_inference.py
Inference wrapper around CSRNet.

Features:
  - FP16 half-precision on CUDA
  - Configurable stride: runs every N frames, interpolates between
  - Returns density map (H/8 × W/8) and integrated crowd count
  - Scales map back to original frame resolution for overlay
"""

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms

from models.csrnet_arch import CSRNet
from config import CSRNetConfig, csrnet_cfg


_IMG_MEAN = [0.485, 0.456, 0.406]
_IMG_STD  = [0.229, 0.224, 0.225]

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
])


class CSRNetInference:
    """
    Runs CSRNet on video frames to produce a crowd density map.

    The density map is produced at 1/8 the input resolution.
    We upsample it back to the original frame size for overlay.

    To keep the pipeline near 30 FPS, inference runs every
    cfg.inference_stride frames; in-between frames reuse the last map.
    """

    def __init__(self, cfg: CSRNetConfig = csrnet_cfg):
        self.cfg    = cfg
        self.device = cfg.device if torch.cuda.is_available() else "cpu"
        self.half   = cfg.half and self.device == "cuda"

        self.model = CSRNet(load_weights=False).to(self.device)

        if cfg.weights and torch.cuda.is_available() or \
                not torch.cuda.is_available():
            self._load_checkpoint(cfg.weights)

        self.model.eval()
        if self.half:
            self.model.half()

        # Frame-stride state
        self._frame_idx    = 0
        self._last_map_raw = None   # raw density map tensor
        self._last_map_vis = None   # uint8 heatmap for overlay
        self._last_count   = 0.0

        self._warmup()
        print(f"[CSRNet] Ready on {self.device} | FP16={self.half} "
              f"| stride={cfg.inference_stride}")

    # ─── Public API ───────────────────────────────────────────────────────────

    def infer(self, frame: np.ndarray) -> dict:
        """
        Args:
            frame: BGR uint8 numpy array (any resolution).

        Returns dict with:
            density_map  : (H/8, W/8) float32 numpy — raw density values
            density_vis  : (H, W, 3) uint8  numpy — colourised heatmap
            count        : float — integrated crowd count from density
            frame_h, frame_w : original frame dimensions
        """
        self._frame_idx += 1
        run_inference = (self._frame_idx % self.cfg.inference_stride == 0
                         or self._last_map_raw is None)

        if run_inference:
            density_raw, count = self._run_model(frame)
            vis = self._colorise(density_raw, frame.shape[:2])
            self._last_map_raw = density_raw
            self._last_map_vis = vis
            self._last_count   = count
        else:
            density_raw = self._last_map_raw
            vis         = self._last_map_vis
            count       = self._last_count

        return {
            "density_map": density_raw,
            "density_vis": vis,
            "count":       count,
            "frame_h":     frame.shape[0],
            "frame_w":     frame.shape[1],
        }

    def density_at_region(self, density_map: np.ndarray,
                          box: tuple[int,int,int,int],
                          pixels_per_m2: float = 100.0) -> float:
        """
        Estimate people/m² within a bounding box region.

        Args:
            density_map : raw density map from infer().
            box         : (x1, y1, x2, y2) in original pixel coords.
            pixels_per_m2: calibration — pixels² per real-world m².

        Returns:
            density in people/m².
        """
        H_d, W_d = density_map.shape
        h_orig, w_orig = (self.cfg.input_size[0], self.cfg.input_size[1])

        # Scale box to density map coords
        sx = W_d / w_orig
        sy = H_d / h_orig

        x1, y1, x2, y2 = box
        dx1 = int(x1 * sx); dy1 = int(y1 * sy)
        dx2 = int(x2 * sx); dy2 = int(y2 * sy)
        dx2 = max(dx2, dx1 + 1)
        dy2 = max(dy2, dy1 + 1)

        region = density_map[dy1:dy2, dx1:dx2]
        count_in_region = float(region.sum())

        # Area in real-world m²
        area_pixels = (x2 - x1) * (y2 - y1)
        area_m2 = max(area_pixels / pixels_per_m2, 1e-6)

        return count_in_region / area_m2

    def max_local_density(self, density_map: np.ndarray,
                          patch_size_m: float = 1.0,
                          pixels_per_m: float = 30.0) -> float:
        """
        Scan the density map with a sliding window of 1m² equivalent
        and return the peak local density (people/m²).
        """
        patch_px = int(patch_size_m * pixels_per_m / 8)  # /8 for downsampled map
        patch_px = max(patch_px, 2)

        H, W = density_map.shape
        if H < patch_px or W < patch_px:
            total = float(density_map.sum())
            area  = max((H * W) / (pixels_per_m / 8) ** 2, 1e-6)
            return total / area

        # Use 2D sliding sum for efficiency (integral image)
        tensor = torch.from_numpy(density_map).unsqueeze(0).unsqueeze(0)
        kernel = torch.ones(1, 1, patch_px, patch_px)
        sums   = F.conv2d(tensor, kernel, padding=0).squeeze().numpy()

        patch_area_m2 = patch_size_m ** 2
        max_density = float(sums.max()) / patch_area_m2
        return max_density

    def global_density_per_m2(self, density_map: np.ndarray,
                               pixels_per_m: float = 30.0) -> float:
        """
        Compute scene-wide average density in people/m².

        Args:
            density_map : raw density map from infer() (H/8, W/8).
            pixels_per_m: camera calibration — pixels per metre.

        Returns:
            Global density in people/m².
        """
        total_count = float(density_map.sum())
        # Map is at 1/8 resolution, so scale pixel area accordingly
        scale = pixels_per_m / 8.0
        H, W = density_map.shape
        area_m2 = max((H * W) / (scale ** 2), 1e-6)
        return total_count / area_m2

    def hotspot_peaks(self, density_map: np.ndarray,
                      threshold_people: float = 3.0,
                      pixels_per_m: float = 30.0) -> list[dict]:
        """
        Find local density peaks (hotspots) exceeding a threshold.

        Returns a list of dicts with keys:
            'center_y', 'center_x' (in density map coords),
            'density_per_m2', 'count'
        """
        from scipy.ndimage import label, center_of_mass

        # Compute per-cell density in people/m²
        scale = pixels_per_m / 8.0
        cell_area_m2 = max(1.0 / (scale ** 2), 1e-6)
        density_per_m2 = density_map / cell_area_m2

        mask = density_per_m2 > threshold_people
        if not mask.any():
            return []

        labeled, n_features = label(mask)
        peaks = []
        for i in range(1, n_features + 1):
            region = density_map[labeled == i]
            cy, cx = center_of_mass(mask, labeled, i)
            peaks.append({
                'center_y': float(cy),
                'center_x': float(cx),
                'density_per_m2': float(region.sum() / max(region.size * cell_area_m2, 1e-6)),
                'count': float(region.sum()),
            })

        # Sort by density descending
        peaks.sort(key=lambda p: p['density_per_m2'], reverse=True)
        return peaks

    def temporal_density_change(self, density_map: np.ndarray) -> float:
        """
        Compute relative change between current and previous density map.

        Returns:
            Fractional change ∈ [0, ∞). 0 = no change, 0.15 = 15% change.
            Returns 0.0 on the first call.
        """
        if not hasattr(self, '_prev_density_map') or self._prev_density_map is None:
            self._prev_density_map = density_map.copy()
            return 0.0

        prev_sum = float(self._prev_density_map.sum())
        curr_sum = float(density_map.sum())

        if prev_sum < 1e-3:
            self._prev_density_map = density_map.copy()
            return 0.0

        # Pixel-wise absolute difference normalised by previous total
        pixel_change = float(np.abs(density_map - self._prev_density_map).sum())
        change_ratio = pixel_change / max(prev_sum, 1e-6)

        self._prev_density_map = density_map.copy()
        return change_ratio

    # ─── Internal helpers ─────────────────────────────────────────────────────

    @torch.inference_mode()
    def _run_model(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Resize → preprocess → forward → integrate."""
        if self.cfg.input_size is not None:
            H_in, W_in = self.cfg.input_size
            resized = cv2.resize(frame, (W_in, H_in))
        else:
            # maintain aspect ratio, just pad to multiple of 8 (required for VGG layers)
            H, W = frame.shape[:2]
            H_new, W_new = (H // 8) * 8, (W // 8) * 8
            resized = cv2.resize(frame, (W_new, H_new))
            
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        tensor = _transform(rgb).unsqueeze(0).to(self.device)
        if self.half:
            tensor = tensor.half()

        density_tensor = self.model(tensor)  # (1, 1, H/8, W/8)
        density_tensor = density_tensor.float().squeeze()  # (H/8, W/8)

        density_np = density_tensor.cpu().numpy()
        density_np = np.maximum(density_np, 0)  # clip negatives

        count = float(density_np.sum()) / self.cfg.scale_factor
        return density_np, count

    @staticmethod
    def _colorise(density: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
        """
        Convert a float density map to a JET colourmap image the same
        size as the original frame.
        """
        if density.max() > 0:
            normalised = (density / density.max() * 255).astype(np.uint8)
        else:
            normalised = np.zeros_like(density, dtype=np.uint8)

        H, W = target_hw
        upsampled = cv2.resize(normalised, (W, H),
                               interpolation=cv2.INTER_LINEAR)
        coloured = cv2.applyColorMap(upsampled, cv2.COLORMAP_JET)
        return coloured  # BGR uint8

    def _load_checkpoint(self, path: str):
        try:
            state = torch.load(path, map_location=self.device)
            if "model_state_dict" in state:
                state = state["model_state_dict"]
            elif "state_dict" in state:
                state = state["state_dict"]
            self.model.load_state_dict(state)
            print(f"[CSRNet] Loaded checkpoint: {path}")
        except FileNotFoundError:
            print(f"[CSRNet] WARNING: No checkpoint at {path}. "
                  "Running with random weights — train first!")
        except Exception as e:
            print(f"[CSRNet] WARNING: Could not load checkpoint — {e}")

    def _warmup(self, n: int = 2):
        input_size = self.cfg.input_size if self.cfg.input_size else (640, 640)
        dummy = np.zeros((*input_size, 3), dtype=np.uint8)
        for _ in range(n):
            self._run_model(dummy)
