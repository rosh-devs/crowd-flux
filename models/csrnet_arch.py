"""
models/csrnet_arch.py
CSRNet architecture: VGG-16 front-end + dilated-convolution back-end.

Reference:
    Li et al., "CSRNet: Dilated Convolutional Neural Networks for
    Understanding the Highly Congested Scenes", CVPR 2018.

Network summary:
    Front-end : first 10 conv layers of VGG-16 (pool-1 to pool-3 inclusive)
    Back-end  : 6 dilated 3×3 conv blocks with rates [1,1,2,2,4,4]
    Output    : 1/8 resolution density map (H/8 × W/8 × 1)
"""

import torch
import torch.nn as nn
from torchvision import models


class CSRNet(nn.Module):
    """
    CSRNet for crowd density estimation.

    Input : (B, 3, H, W)  — normalised RGB image.
    Output: (B, 1, H/8, W/8) — density map; sum ≈ crowd count.
    """

    def __init__(self, load_weights: bool = False):
        super().__init__()
        self.seen = 0
        self.frontend_feat = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
                              512, 512, 512]
        self.backend_feat  = [512, 512, 512, 256, 128, 64]

        self.frontend = make_layers(self.frontend_feat)
        self.backend  = make_layers(self.backend_feat, in_channels=512,
                                    dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        if load_weights:
            self._load_vgg_weights()

    # ─── Forward ──────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)    # → B × 512 × H/8 × W/8
        x = self.backend(x)     # → B × 64  × H/8 × W/8
        x = self.output_layer(x)  # → B × 1   × H/8 × W/8
        return x

    # ─── Pre-trained VGG initialisation ───────────────────────────────────────

    def _load_vgg_weights(self):
        """
        Copy the first 10 conv layers from an ImageNet-pretrained VGG-16
        into the front-end of CSRNet.
        """
        vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        vgg_features = list(vgg16.features.children())

        # VGG-16 layers that correspond to our frontend_feat spec
        # (stop after pool-3 = first 23 modules)
        frontend_layers = [l for l in vgg_features
                           if isinstance(l, (nn.Conv2d, nn.ReLU, nn.MaxPool2d))]
        our_layers      = list(self.frontend.children())

        for src, dst in zip(frontend_layers, our_layers):
            if isinstance(src, nn.Conv2d) and isinstance(dst, nn.Conv2d):
                dst.weight.data.copy_(src.weight.data)
                dst.bias.data.copy_(src.bias.data)

        print("[CSRNet] VGG-16 front-end weights loaded.")


# ─── Layer builder ────────────────────────────────────────────────────────────

def make_layers(cfg: list,
                in_channels: int = 3,
                batch_norm: bool = False,
                dilation: bool = False) -> nn.Sequential:
    """
    Build a Sequential of Conv→(BN)→ReLU blocks from a VGG-style config list.

    When dilation=True each conv block uses dilated convolutions with
    increasing dilation rates: [1, 1, 2, 2, 4, 4, ...].
    """
    layers: list[nn.Module] = []
    dilation_rates = [1, 1, 2, 2, 4, 4, 8, 8]   # pre-defined schedule
    d_idx = 0

    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            rate    = dilation_rates[d_idx % len(dilation_rates)] if dilation else 1
            padding = rate  # keep spatial size constant

            conv = nn.Conv2d(in_channels, v,
                             kernel_size=3, padding=padding,
                             dilation=rate)
            if batch_norm:
                layers += [conv, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv, nn.ReLU(inplace=True)]

            in_channels = v
            if dilation:
                d_idx += 1

    return nn.Sequential(*layers)


# ─── Gaussian density map generator ──────────────────────────────────────────

class GaussianDensityMap:
    """
    Converts a list of (x, y) head-centre annotations into a density map
    by placing fixed-size Gaussian kernels at each point.

    Usage:
        gen = GaussianDensityMap(sigma=15, kernel_size=31)
        density = gen(head_points, output_size=(H, W))
    """

    def __init__(self, sigma: float = 15.0, kernel_size: int = 31):
        self.sigma = sigma
        self.kernel_size = kernel_size
        # Pre-build kernel once
        self._kernel = self._gauss_kernel(kernel_size, sigma)

    def __call__(self, points: list[tuple[float, float]],
                 output_size: tuple[int, int]) -> torch.Tensor:
        """
        Args:
            points      : list of (x, y) head-centre pixel coords.
            output_size : (H, W) of the density map to generate.
        Returns:
            density: (1, H, W) float tensor whose sum ≈ len(points).
        """
        H, W = output_size
        density = torch.zeros(H, W)

        k  = self.kernel_size
        hk = k // 2

        for (px, py) in points:
            cx, cy = int(round(px)), int(round(py))

            # Compute valid crop bounds
            x1 = max(cx - hk, 0);   x2 = min(cx + hk + 1, W)
            y1 = max(cy - hk, 0);   y2 = min(cy + hk + 1, H)

            # Corresponding kernel region
            kx1 = hk - (cx - x1);  kx2 = kx1 + (x2 - x1)
            ky1 = hk - (cy - y1);  ky2 = ky1 + (y2 - y1)

            density[y1:y2, x1:x2] += self._kernel[ky1:ky2, kx1:kx2]

        return density.unsqueeze(0)  # (1, H, W)

    @staticmethod
    def _gauss_kernel(size: int, sigma: float) -> torch.Tensor:
        """Create a normalised 2-D Gaussian kernel."""
        coords = torch.arange(size).float() - size // 2
        g      = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        kernel = g.unsqueeze(0) * g.unsqueeze(1)
        return kernel / kernel.sum()
