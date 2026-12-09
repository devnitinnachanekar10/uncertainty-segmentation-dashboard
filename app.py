from __future__ import annotations

from pathlib import Path
import tempfile
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from dataset import generate_synthetic_multimodal_slices, load_volume_as_slices
from model import MCDropoutUNet, dice_coefficient, iou_score, predict_with_mc_dropout


st.set_page_config(
    page_title="Medical Image Segmentation & Uncertainty Dashboard",
    layout="wide",
)


@st.cache_resource
def load_model_from_checkpoint(ckpt_path: str) -> tuple[MCDropoutUNet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = MCDropoutUNet(
        in_channels=ckpt.get("in_channels", 2),
        out_channels=1,
        base_ch=ckpt.get("base_ch", 32),
        drop_p=ckpt.get("drop_p", 0.25),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt


def render_dashboard_figure(
    orig_2d: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None,
    uncertainty: np.ndarray,
    unc_threshold: float,
    highlight_low_conf: bool,
) -> plt.Figure:
    cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 4.2))
    fig.patch.set_facecolor("white")

    low_conf_region = uncertainty >= unc_threshold

    ax0 = axes[0]
    ax0.imshow(orig_2d, cmap="gray", vmin=0.0, vmax=1.0)
    if highlight_low_conf and np.any(low_conf_region):
        hl = np.zeros((*low_conf_region.shape, 4), dtype=np.float32)
        hl[low_conf_region] = [1.0, 0.9, 0.0, 0.45]
        ax0.imshow(hl)
    ax0.set_title("Original Slice", fontsize=11, fontweight="bold")
    ax0.axis("off")

    ax1 = axes[1]
    ax1.imshow(pred_mask, cmap="Blues", vmin=0, vmax=1)
    if highlight_low_conf and np.any(low_conf_region):
        hl_pred = np.zeros((*low_conf_region.shape, 4), dtype=np.float32)
        hl_pred[low_conf_region] = [1.0, 0.15, 0.15, 0.45]
        ax1.imshow(hl_pred)
    ax1.set_title("Predicted Mask", fontsize=11, fontweight="bold")
    ax1.axis("off")

    panel_idx = 2
    if gt_mask is not None:
        ax_gt = axes[panel_idx]
        ax_gt.imshow(gt_mask, cmap="Greens", vmin=0, vmax=1)
        ax_gt.set_title("Ground Truth", fontsize=11, fontweight="bold")
        ax_gt.axis("off")
        panel_idx += 1

    ax_unc = axes[panel_idx]
    im = ax_unc.imshow(uncertainty, cmap="inferno", vmin=0.0, vmax=1.0)
    if highlight_low_conf and np.any(low_conf_region):
        contour_overlay = np.zeros((*low_conf_region.shape, 4), dtype=np.float32)
        contour_overlay[low_conf_region] = [0.0, 1.0, 0.9, 0.35]
        ax_unc.imshow(contour_overlay)
    ax_unc.set_title(f"Uncertainty (T >= {unc_threshold:.2f})", fontsize=11, fontweight="bold")
    ax_unc.axis("off")
    plt.colorbar(im, ax=ax_unc, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig


def main() -> None:
    st.title("Multimodal Medical Image Segmentation & Uncertainty Dashboard")
    st.caption(
        "Interactive review of 2D segmentation predictions, ground truth, and Monte Carlo dropout uncertainty maps."
    )

    ckpt_path = Path("artifacts/mc_unet_checkpoint.pt")
    default_test_path = Path("artifacts/test_slices.npz")

    with st.sidebar:
        st.header("1. Data & Model")
        data_source = st.radio(
            "Slice Source",
            options=["Held-out Test Set (.npz)", "Upload Volume / Slice", "On-the-fly Synthetic Volume"],
        )

        uploaded_img = None
        uploaded_mask = None
        if data_source == "Upload Volume / Slice":
            uploaded_img = st.file_uploader(
                "Upload Image (.npz, .nii, .nii.gz, .png, .jpg)",
                type=["npz", "nii", "gz", "png", "jpg", "jpeg"],
            )
            uploaded_mask = st.file_uploader(
                "Optional Ground Truth Mask (.npz, .nii, .nii.gz, .png)",
                type=["npz", "nii", "gz", "png", "jpg", "jpeg"],
            )

        st.header("2. Uncertainty & Thresholding")
        mc_passes = st.slider("MC Dropout Forward Passes", min_value=10, max_value=30, value=15, step=1)
        prob_threshold = st.slider("Mask Probability Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
        unc_threshold = st.slider("Uncertainty Alert Threshold", min_value=0.05, max_value=0.95, value=0.35, step=0.05)
        highlight_low_conf = st.checkbox("Highlight Low-Confidence Regions", value=True)

    if ckpt_path.exists():
        model, ckpt_info = load_model_from_checkpoint(str(ckpt_path))
        st.sidebar.success(
            f"Loaded checkpoint | Held-out Test Dice: {ckpt_info.get('test_dice', 0.0):.4f}"
        )
    else:
        st.sidebar.warning("No checkpoint found yet. Run `python train_eval.py` first; using untrained MC-Dropout U-Net.")
        model = MCDropoutUNet(in_channels=2, out_channels=1, base_ch=32, drop_p=0.25)

    masks: np.ndarray | None = None
    if data_source == "Held-out Test Set (.npz)" and default_test_path.exists():
        data = np.load(default_test_path)
        images = data["images"].astype(np.float32)
        masks = data["masks"].astype(np.float32) if "masks" in data else None
    elif data_source == "Upload Volume / Slice" and uploaded_img is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / uploaded_img.name
            img_file.write_bytes(uploaded_img.getbuffer())

            msk_file: Path | None = None
            if uploaded_mask is not None:
                msk_file = Path(tmpdir) / uploaded_mask.name
                msk_file.write_bytes(uploaded_mask.getbuffer())

            images, masks = load_volume_as_slices(img_file, img_size=(128, 128), mask_path=msk_file)
    else:
        images, masks = generate_synthetic_multimodal_slices(num_slices=40, img_size=(128, 128), seed=99)

    expected_ch = model.enc1.block[0].in_channels
    if images.shape[1] != expected_ch:
        if images.shape[1] == 1 and expected_ch == 2:
            images = np.repeat(images, 2, axis=1)
        elif images.shape[1] > expected_ch:
            images = images[:, :expected_ch]
        else:
            pad = np.zeros((images.shape[0], expected_ch - images.shape[1], images.shape[2], images.shape[3]), dtype=np.float32)
            images = np.concatenate([images, pad], axis=1)

    num_slices = images.shape[0]
    slice_idx = st.slider("Select Slice Index", min_value=0, max_value=max(0, num_slices - 1), value=0, step=1)

    num_mod = images.shape[1]
    mod_idx = st.selectbox("Display Modality Channel", options=list(range(num_mod)), format_func=lambda c: f"Channel {c}")

    mc_out = predict_with_mc_dropout(
        model=model,
        slice_chw=images[slice_idx],
        mc_passes=mc_passes,
        prob_threshold=prob_threshold,
    )

    pred_mask = mc_out["pred_mask"]
    uncertainty = mc_out["uncertainty"]
    gt_2d = masks[slice_idx, 0] if masks is not None else None

    low_conf_mask = uncertainty >= unc_threshold
    low_conf_pct = float(np.mean(low_conf_mask)) * 100.0
    mean_unc = float(np.mean(uncertainty))
    max_unc = float(np.max(uncertainty))

    m1, m2, m3, m4 = st.columns(4)
    if gt_2d is not None:
        slc_dice = dice_coefficient(pred_mask, gt_2d)
        slc_iou = iou_score(pred_mask, gt_2d)
        m1.metric("Slice Dice", f"{slc_dice:.4f}")
        m2.metric("Slice IoU", f"{slc_iou:.4f}")
    else:
        m1.metric("Predicted Area (%)", f"{float(np.mean(pred_mask)) * 100.0:.2f}%")
        m2.metric("Mean Prob (FG)", f"{float(np.mean(mc_out['mean_prob'][pred_mask > 0])) if np.any(pred_mask > 0) else 0.0:.3f}")

    m3.metric("Mean Uncertainty", f"{mean_unc:.4f}")
    m4.metric("Low-Confidence Area", f"{low_conf_pct:.2f}%", delta=f"Max: {max_unc:.3f}", delta_color="off")

    if low_conf_pct > 5.0:
        st.warning(
            f"Clinical Review Flag: {low_conf_pct:.2f}% of slice pixels exceed uncertainty threshold {unc_threshold:.2f}."
        )
    else:
        st.info(
            f"Low-confidence area is {low_conf_pct:.2f}% at uncertainty threshold {unc_threshold:.2f}."
        )

    fig = render_dashboard_figure(
        orig_2d=images[slice_idx, mod_idx],
        pred_mask=pred_mask,
        gt_mask=gt_2d,
        uncertainty=uncertainty,
        unc_threshold=unc_threshold,
        highlight_low_conf=highlight_low_conf,
    )
    st.pyplot(fig, clear_figure=True)


if __name__ == "__main__":
    main()
