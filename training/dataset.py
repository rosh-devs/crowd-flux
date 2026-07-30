"""
training/dataset.py
PyTorch Dataset for crowd counting / density estimation.

Supports:
  - ShanghaiTech Part A & B
  - UCF-QNRF (same structure)
  - NWPU-Crowd

Expected directory layout (ShanghaiTech example):
    data/ShanghaiTech/
    ├── part_A/
    │   ├── train_data/
    │   │   ├── images/   ← .jpg files
    │   │   └── ground_truth/  ← .mat files
    │   └── test_data/
    └── part_B/
        ├── train_data/
        └── test_data/

Ground truth .mat files contain a struct with field 'image_info':
    mat['image_info'][0][0][0][0][0] → (N, 2) array of (x, y) head centres.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models.csrnet_arch import GaussianDensityMap
from config import train_cfg, csrnet_cfg


# ImageNet normalisation
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

_to_tensor  = transforms.ToTensor()
_normalise  = transforms.Normalize(mean=_MEAN, std=_STD)


class CrowdDataset(Dataset):
    """
    Dataset for crowd density estimation.

    Args:
        root        : path to dataset root (must contain 'images/' and
                      'ground_truth/' sub-directories).
        split       : 'train' or 'test'.
        crop_size   : random crop size during training (0 = no crop).
        random_flip : horizontal flip augmentation.
        sigma       : Gaussian kernel sigma for density-map generation.
        scale_factor: multiply density map so loss is not near zero.
    """

    def __init__(self,
                 root:         str,
                 split:        str   = "train",
                 crop_size:    int   = 512,
                 random_flip:  bool  = True,
                 sigma:        float = 15.0,
                 scale_factor: float = 100.0):
        self.root         = Path(root) / f"{split}_data"
        self.split        = split
        self.crop_size    = crop_size
        self.random_flip  = random_flip and split == "train"
        self.scale_factor = scale_factor
        self.density_gen  = GaussianDensityMap(sigma=sigma)

        self.img_dir = self.root / "images"
        self.gt_dir  = self.root / "ground_truth"

        self.image_paths = sorted(self.img_dir.glob("*.jpg"))
        if not self.image_paths:
            self.image_paths = sorted(self.img_dir.glob("*.png"))

        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"No images found in {self.img_dir}. "
                "Check your dataset path and structure.")

        print(f"[Dataset] {split}: {len(self.image_paths)} images "
              f"from {self.root}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        gt_path  = self.gt_dir / f"GT_{img_path.stem}.mat"

        # ── Load image ──
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        # ── Load annotations ──
        points = self._load_gt(str(gt_path), H, W)

        # ── Augmentation: random crop ──
        if self.split == "train" and self.crop_size > 0:
            img, points, H, W = self._random_crop(img, points, H, W)

        # ── Augmentation: random flip ──
        if self.random_flip and random.random() > 0.5:
            img    = np.fliplr(img).copy()
            points = [(W - x - 1, y) for x, y in points]

        # ── Generate density map at 1/8 resolution ──
        dH, dW = H // 8, W // 8
        density = self.density_gen(points, (dH, dW))   # (1, dH, dW)
        density = density * self.scale_factor

        # ── Convert image to tensor ──
        img_t = _normalise(_to_tensor(img))             # (3, H, W)

        return {
            "image":    img_t,
            "density":  density,   # (1, H/8, W/8) float32
            "count":    torch.tensor(len(points), dtype=torch.float32),
            "path":     str(img_path),
        }

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _load_gt(self, path: str, H: int, W: int) -> list[tuple[float,float]]:
        """Parse ShanghaiTech-style .mat ground truth."""
        try:
            mat  = sio.loadmat(path)
            data = mat["image_info"][0][0][0][0][0]   # (N, 2): x, y
            pts  = []
            for (x, y) in data:
                # Clamp to image bounds
                x = float(np.clip(x, 0, W - 1))
                y = float(np.clip(y, 0, H - 1))
                pts.append((x, y))
            return pts
        except Exception as e:
            print(f"WARNING: Could not load GT from {path}: {e}")
            return []

    def _random_crop(self, img, points, H, W):
        cs = min(self.crop_size, H, W)
        x0 = random.randint(0, W - cs)
        y0 = random.randint(0, H - cs)
        img = img[y0:y0+cs, x0:x0+cs]
        pts = [(x - x0, y - y0) for x, y in points
               if x0 <= x < x0 + cs and y0 <= y < y0 + cs]
        return img, pts, cs, cs


def build_dataloaders(cfg=train_cfg) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders."""
    train_ds = CrowdDataset(
        root=cfg.data_root, split="train",
        crop_size=cfg.crop_size, random_flip=cfg.random_flip,
        sigma=csrnet_cfg.sigma, scale_factor=csrnet_cfg.scale_factor,
    )
    val_ds = CrowdDataset(
        root=cfg.data_root, split="test",
        crop_size=0, random_flip=False,
        sigma=csrnet_cfg.sigma, scale_factor=csrnet_cfg.scale_factor,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=cfg.num_workers,
                              pin_memory=True)
    return train_loader, val_loader


def collate_variable_size(batch):
    """
    Custom collate for variable-size images (no crop → different sizes).
    Returns a list of per-sample dicts instead of stacked tensors.
    """
    return batch
