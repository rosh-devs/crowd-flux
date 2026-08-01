"""
training/train_csrnet.py
Full training loop for CSRNet on ShanghaiTech / UCF-QNRF / NWPU datasets.

Usage:
    python training/train_csrnet.py

Features:
  - Loads ImageNet-pretrained VGG-16 front-end
  - MSE loss on density maps
  - SGD with StepLR decay
  - MAE validation every val_interval epochs
  - Checkpoint saving (best MAE + periodic)
  - TensorBoard logging

Hardware:
    RTX 4050 training ShanghaiTech A: ~1–2 hrs for 200 epochs at batch=4
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from models.csrnet_arch import CSRNet
from training.dataset import build_dataloaders
from config import train_cfg, csrnet_cfg


# ─── Training utilities ───────────────────────────────────────────────────────

class AverageMeter:
    """Track running mean of a metric."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer,
                    epoch: int, mae: float, path: str, is_best: bool = False):
    state = {
        "epoch":            epoch,
        "mae":              mae,
        "model_state_dict": model.state_dict(),
        "optimizer":        optimizer.state_dict(),
    }
    torch.save(state, path)
    if is_best:
        best_path = str(Path(path).parent / "csrnet_best.pth")
        torch.save(state, best_path)
        print(f"  → New best checkpoint saved: MAE={mae:.2f}")


# ─── Training epoch ───────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device,
                epoch, cfg, writer=None) -> float:
    model.train()
    losses = AverageMeter()

    for batch_idx, batch in enumerate(loader):
        images  = batch["image"].to(device)
        density = batch["density"].to(device)

        optimizer.zero_grad()
        pred    = model(images)
        loss    = criterion(pred, density)
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), images.size(0))

        if (batch_idx + 1) % cfg.log_interval == 0:
            print(f"  Epoch {epoch:03d} [{batch_idx+1:4d}/{len(loader)}] "
                  f"Loss: {losses.avg:.4f}")

    if writer:
        writer.add_scalar("Loss/train", losses.avg, epoch)
    return losses.avg


# ─── Validation epoch ─────────────────────────────────────────────────────────

@torch.inference_mode()
def validate(model, loader, device, scale_factor: float) -> tuple[float, float]:
    """
    Compute MAE and MSE on the validation set.

    Returns:
        mae, mse
    """
    model.eval()
    mae_sum = mse_sum = 0.0
    count = 0

    for batch in loader:
        # Variable-size val: batch may be a list
        if isinstance(batch, list):
            sample = batch[0]
            image  = sample["image"].unsqueeze(0).to(device)
            gt_cnt = float(sample["count"])
        else:
            image  = batch["image"].to(device)
            gt_cnt = batch["count"].item()

        pred_map  = model(image)
        pred_cnt  = float(pred_map.sum()) / scale_factor

        err = abs(pred_cnt - gt_cnt)
        mae_sum += err
        mse_sum += err ** 2
        count   += 1

    mae = mae_sum / max(count, 1)
    mse = mse_sum / max(count, 1)
    return mae, mse


# ─── Main training function ───────────────────────────────────────────────────

def train(cfg=train_cfg, csrnet_config=csrnet_cfg):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"CSRNet Training | Device: {device}")
    print(f"Data: {cfg.data_root} | Epochs: {cfg.epochs} | BS: {cfg.batch_size}")
    print(f"{'='*60}\n")

    # ── Model ──
    model = CSRNet(load_weights=True).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Optimiser: VGG front-end uses lr/10, back-end uses full lr ──
    frontend_params = list(model.frontend.parameters())
    backend_params  = (list(model.backend.parameters()) +
                       list(model.output_layer.parameters()))

    optimizer = optim.SGD([
        {"params": frontend_params, "lr": cfg.lr * 0.1},
        {"params": backend_params,  "lr": cfg.lr},
    ], momentum=0.9, weight_decay=cfg.weight_decay)

    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma)

    criterion = nn.MSELoss(reduction="sum")

    # ── Data ──
    train_loader, val_loader = build_dataloaders(cfg)

    # ── Logging ──
    writer = SummaryWriter(log_dir=str(Path(cfg.checkpoint_dir) / ".." / "logs"))

    best_mae  = float("inf")
    ckpt_dir  = Path(cfg.checkpoint_dir)

    # ── Training loop ──
    for epoch in range(1, cfg.epochs + 1):
        t0   = time.time()
        loss = train_epoch(model, train_loader, criterion, optimizer,
                           device, epoch, cfg, writer)
        scheduler.step()
        elapsed = time.time() - t0

        # Validate every val_interval epochs
        if epoch % cfg.val_interval == 0 or epoch == cfg.epochs:
            mae, mse = validate(val_loader, model, device,
                                csrnet_config.scale_factor)
            is_best  = mae < best_mae
            best_mae = min(mae, best_mae)

            print(f"Epoch {epoch:03d}/{cfg.epochs} | "
                  f"Loss={loss:.4f} | MAE={mae:.2f} | MSE={mse:.2f} | "
                  f"Best={best_mae:.2f} | {elapsed:.1f}s")

            writer.add_scalar("Metric/MAE", mae, epoch)
            writer.add_scalar("Metric/MSE", mse, epoch)

            ckpt_path = str(ckpt_dir / f"csrnet_epoch{epoch:03d}.pth")
            save_checkpoint(model, optimizer, epoch, mae,
                            ckpt_path, is_best=is_best)
        else:
            print(f"Epoch {epoch:03d}/{cfg.epochs} | "
                  f"Loss={loss:.4f} | {elapsed:.1f}s")

    writer.close()
    print(f"\nTraining complete. Best MAE: {best_mae:.2f}")
    print(f"Best checkpoint: {ckpt_dir / 'csrnet_best.pth'}")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CSRNet")
    parser.add_argument("--data",    type=str, default=None,
                        help="Override data root path")
    parser.add_argument("--epochs",  type=int, default=None)
    parser.add_argument("--bs",      type=int, default=None,
                        help="Batch size")
    parser.add_argument("--device",  type=str, default=None)
    args = parser.parse_args()

    if args.data:    train_cfg.data_root  = args.data
    if args.epochs:  train_cfg.epochs     = args.epochs
    if args.bs:      train_cfg.batch_size = args.bs
    if args.device:  train_cfg.device     = args.device

    train()
