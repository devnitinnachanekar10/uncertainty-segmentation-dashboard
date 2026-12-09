from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from dataset import generate_synthetic_multimodal_slices
from model import dice_coefficient, iou_score, predict_with_mc_dropout, train_unet


def main() -> None:
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    images, masks = generate_synthetic_multimodal_slices(
        num_slices=300, img_size=(128, 128), seed=42
    )

    train_x, train_y = images[:220], masks[:220]
    val_x, val_y = images[220:240], masks[220:240]
    test_x, test_y = images[240:], masks[240:]

    print(f"Training slices: {len(train_x)} | Validation slices: {len(val_x)} | Held-out test slices: {len(test_x)}")

    model, history = train_unet(
        train_images=train_x,
        train_masks=train_y,
        val_images=val_x,
        val_masks=val_y,
        epochs=18,
        batch_size=16,
        lr=1.5e-3,
        base_ch=32,
        drop_p=0.25,
    )

    print(f"Final Train Loss: {history[-1]['loss']:.4f} | Final Val Dice: {history[-1]['val_dice']:.4f}")

    test_dices = []
    test_ious = []
    mean_uncertainties = []
    for i in range(len(test_x)):
        out = predict_with_mc_dropout(model, test_x[i], mc_passes=15, prob_threshold=0.5)
        test_dices.append(dice_coefficient(out["pred_mask"], test_y[i, 0]))
        test_ious.append(iou_score(out["pred_mask"], test_y[i, 0]))
        mean_uncertainties.append(float(np.mean(out["uncertainty"])))

    print(f"Held-out Test Dice (15 MC passes): {np.mean(test_dices):.4f}")
    print(f"Held-out Test IoU  (15 MC passes): {np.mean(test_ious):.4f}")
    print(f"Mean Slice Uncertainty:             {np.mean(mean_uncertainties):.4f}")

    ckpt_path = artifacts_dir / "mc_unet_checkpoint.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": test_x.shape[1],
            "base_ch": 32,
            "drop_p": 0.25,
            "test_dice": float(np.mean(test_dices)),
            "test_iou": float(np.mean(test_ious)),
        },
        ckpt_path,
    )
    np.savez_compressed(artifacts_dir / "test_slices.npz", images=test_x, masks=test_y)
    print(f"Saved checkpoint to {ckpt_path} and test slices to {artifacts_dir / 'test_slices.npz'}")


if __name__ == "__main__":
    main()
