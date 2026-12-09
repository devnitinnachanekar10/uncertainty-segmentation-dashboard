from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class DoubleConvDropout(nn.Module):
    """Two Conv2d-BatchNorm-ReLU blocks with spatial Dropout2d for MC sampling."""

    def __init__(self, in_ch: int, out_ch: int, drop_p: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=drop_p),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MCDropoutUNet(nn.Module):
    """2D U-Net with Monte Carlo Dropout in encoder, bottleneck, and decoder."""

    def __init__(self, in_channels: int = 2, out_channels: int = 1, base_ch: int = 32, drop_p: float = 0.25) -> None:
        super().__init__()
        self.enc1 = DoubleConvDropout(in_channels, base_ch, drop_p=drop_p * 0.5)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConvDropout(base_ch, base_ch * 2, drop_p=drop_p * 0.75)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConvDropout(base_ch * 2, base_ch * 4, drop_p=drop_p)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConvDropout(base_ch * 4, base_ch * 8, drop_p=drop_p)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConvDropout(base_ch * 8, base_ch * 4, drop_p=drop_p)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConvDropout(base_ch * 4, base_ch * 2, drop_p=drop_p * 0.75)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = DoubleConvDropout(base_ch * 2, base_ch, drop_p=drop_p * 0.5)

        self.out_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        if d3.shape[-2:] != e3.shape[-2:]:
            d3 = F.interpolate(d3, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out_conv(d1)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
    """Combined soft Dice loss and BCEWithLogitsLoss."""
    probs = torch.sigmoid(logits)
    probs_flat = probs.view(probs.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    intersection = (probs_flat * targets_flat).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + smooth)
    dice_loss = 1.0 - dice.mean()
    bce_loss = F.binary_cross_entropy_with_logits(logits, targets)
    return 0.6 * dice_loss + 0.4 * bce_loss


def dice_coefficient(pred_mask: np.ndarray, gt_mask: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute binary Dice coefficient between two arrays."""
    p = (pred_mask > 0.5).astype(np.float32).ravel()
    g = (gt_mask > 0.5).astype(np.float32).ravel()
    inter = float(np.sum(p * g))
    denom = float(np.sum(p) + np.sum(g))
    if denom == 0.0:
        return 1.0
    return (2.0 * inter + smooth) / (denom + smooth)


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute binary Intersection over Union (IoU) score."""
    p = (pred_mask > 0.5).astype(np.float32).ravel()
    g = (gt_mask > 0.5).astype(np.float32).ravel()
    inter = float(np.sum(p * g))
    union = float(np.sum(np.maximum(p, g)))
    if union == 0.0:
        return 1.0
    return (inter + smooth) / (union + smooth)


def _enable_mc_dropout(model: nn.Module) -> None:
    """Keep BatchNorm in eval mode while enabling Dropout layers for MC sampling."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


@torch.no_grad()
def predict_with_mc_dropout(
    model: MCDropoutUNet,
    slice_chw: np.ndarray,
    mc_passes: int = 15,
    prob_threshold: float = 0.5,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Run stochastic MC dropout passes (>=10) and return mask and uncertainty map."""
    if mc_passes < 1:
        raise ValueError("mc_passes must be >= 1")

    dev = torch.device(device)
    _enable_mc_dropout(model.to(dev))

    x = torch.from_numpy(slice_chw).unsqueeze(0).to(dev)
    samples = []
    for _ in range(mc_passes):
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
        samples.append(probs)

    stack = np.stack(samples, axis=0)
    mean_prob = np.mean(stack, axis=0).astype(np.float32)
    std_map = np.std(stack, axis=0).astype(np.float32)

    eps = 1e-6
    p_clip = np.clip(mean_prob, eps, 1.0 - eps)
    entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
    uncertainty_map = np.clip(entropy, 0.0, 1.0).astype(np.float32)
    pred_mask = (mean_prob >= prob_threshold).astype(np.uint8)

    return {
        "mean_prob": mean_prob,
        "pred_mask": pred_mask,
        "uncertainty": uncertainty_map,
        "std_map": std_map,
    }


def train_unet(
    train_images: np.ndarray,
    train_masks: np.ndarray,
    val_images: np.ndarray,
    val_masks: np.ndarray,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    base_ch: int = 32,
    drop_p: float = 0.25,
    device: str | torch.device | None = None,
) -> tuple[MCDropoutUNet, list[dict[str, float]]]:
    """Train MCDropoutUNet on >=200 samples and track validation Dice."""
    if len(train_images) < 200:
        raise ValueError(
            f"Assignment requires training on at least 200 samples; got {len(train_images)}."
        )

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    in_ch = train_images.shape[1]

    model = MCDropoutUNet(in_channels=in_ch, out_channels=1, base_ch=base_ch, drop_p=drop_p).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.from_numpy(train_images).float(),
        torch.from_numpy(train_masks).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(dev), by.to(dev)
            optimizer.zero_grad()
            logits = model(bx)
            loss = soft_dice_loss(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)

        avg_loss = running_loss / len(train_ds)

        model.eval()
        val_dices = []
        with torch.no_grad():
            vx = torch.from_numpy(val_images).float().to(dev)
            v_probs = torch.sigmoid(model(vx)).cpu().numpy()[:, 0]
            for idx in range(len(val_images)):
                val_dices.append(dice_coefficient(v_probs[idx], val_masks[idx, 0]))

        mean_val_dice = float(np.mean(val_dices))
        history.append({"epoch": float(epoch), "loss": avg_loss, "val_dice": mean_val_dice})

    return model.cpu(), history
