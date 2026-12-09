from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

try:
    import nibabel as nib  # type: ignore
except ImportError:
    nib = None


def normalize_slice(slc: np.ndarray) -> np.ndarray:
    """Normalize a 2D slice to [0.0, 1.0] float32 safely."""
    arr = slc.astype(np.float32)
    p_low, p_high = np.percentile(arr, [1.0, 99.0])
    if p_high > p_low:
        arr = np.clip((arr - p_low) / (p_high - p_low), 0.0, 1.0)
    else:
        max_v = float(np.max(arr))
        arr = arr / max_v if max_v > 0 else np.zeros_like(arr)
    return arr.astype(np.float32)


def resize_2d(arr: np.ndarray, size: tuple[int, int] = (128, 128), is_mask: bool = False) -> np.ndarray:
    """Resize a 2D slice or mask to (height, width)."""
    target_h, target_w = size
    if arr.shape == (target_h, target_w):
        return arr.astype(np.float32)

    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    if is_mask:
        pil_img = Image.fromarray((arr > 0.5).astype(np.uint8) * 255, mode="L")
        resized = pil_img.resize((target_w, target_h), resample=resample)
        return (np.asarray(resized, dtype=np.float32) > 127.0).astype(np.float32)

    norm = normalize_slice(arr)
    pil_img = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L")
    resized = pil_img.resize((target_w, target_h), resample=resample)
    return (np.asarray(resized, dtype=np.float32) / 255.0).astype(np.float32)


def generate_synthetic_multimodal_slices(
    num_slices: int = 300,
    img_size: tuple[int, int] = (128, 128),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2-channel pseudo-multimodal 2D slices and binary lesion masks."""
    rng = np.random.default_rng(seed)
    h, w = img_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy - h / 2.0) / (h / 2.0)
    xn = (xx - w / 2.0) / (w / 2.0)

    images = np.zeros((num_slices, 2, h, w), dtype=np.float32)
    masks = np.zeros((num_slices, 1, h, w), dtype=np.float32)

    for i in range(num_slices):
        phase = (i / max(1, num_slices - 1)) * np.pi
        brain_mask = (xn ** 2 + yn ** 2) <= (0.72 + 0.12 * np.sin(phase)) ** 2
        bg_flair = (0.35 + 0.15 * np.exp(-((xn ** 2 + yn ** 2) / 0.8))) * brain_mask
        bg_t1 = (0.45 - 0.12 * np.exp(-((xn ** 2 + yn ** 2) / 0.9))) * brain_mask

        cx = rng.uniform(-0.28, 0.28)
        cy = rng.uniform(-0.28, 0.28)
        rx = rng.uniform(0.09, 0.22)
        ry = rng.uniform(0.08, 0.20)
        angle = rng.uniform(0, 2 * np.pi)
        theta = np.arctan2(yn - cy, xn - cx)
        ripple = 1.0 + 0.14 * np.sin(3.0 * theta + angle) + 0.08 * np.cos(4.0 * theta - angle)

        dx = xn - cx
        dy = yn - cy
        rot_x = dx * np.cos(angle) + dy * np.sin(angle)
        rot_y = -dx * np.sin(angle) + dy * np.cos(angle)
        lesion = ((rot_x / (rx * ripple)) ** 2 + (rot_y / (ry * ripple)) ** 2) <= 1.0
        lesion = lesion & brain_mask

        if rng.random() < 0.35:
            sx = cx + rng.uniform(-0.18, 0.18)
            sy = cy + rng.uniform(-0.18, 0.18)
            sat = ((xn - sx) / 0.07) ** 2 + ((yn - sy) / 0.07) ** 2 <= 1.0
            lesion = lesion | (sat & brain_mask)

        flair_ch = bg_flair + lesion.astype(np.float32) * rng.uniform(0.32, 0.50)
        t1_ch = bg_t1 + lesion.astype(np.float32) * rng.uniform(0.22, 0.42)

        flair_ch = np.clip(flair_ch + rng.normal(0.0, 0.04, size=(h, w)), 0.0, 1.0)
        t1_ch = np.clip(t1_ch + rng.normal(0.0, 0.04, size=(h, w)), 0.0, 1.0)

        images[i, 0] = normalize_slice(flair_ch)
        images[i, 1] = normalize_slice(t1_ch)
        masks[i, 0] = lesion.astype(np.float32)

    return images, masks


def load_volume_as_slices(
    path: str | Path,
    img_size: tuple[int, int] = (128, 128),
    mask_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load a volumetric dataset (.npz or .nii/.nii.gz) or 2D image into standardized slices."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    if p.suffix == ".npz":
        data = np.load(p)
        if "images" not in data:
            raise KeyError("Expected 'images' array inside .npz archive.")
        raw_imgs = data["images"]
        raw_masks = data["masks"] if "masks" in data else None

        if raw_imgs.ndim == 3:
            raw_imgs = raw_imgs[:, None, :, :]
        elif raw_imgs.ndim != 4:
            raise ValueError(f"Unsupported .npz images shape: {raw_imgs.shape}")

        n_slices, n_ch, _, _ = raw_imgs.shape
        out_imgs = np.zeros((n_slices, n_ch, img_size[0], img_size[1]), dtype=np.float32)
        for i in range(n_slices):
            for c in range(n_ch):
                out_imgs[i, c] = resize_2d(raw_imgs[i, c], img_size, is_mask=False)

        out_masks = None
        if raw_masks is not None:
            if raw_masks.ndim == 3:
                raw_masks = raw_masks[:, None, :, :]
            out_masks = np.zeros((raw_masks.shape[0], 1, img_size[0], img_size[1]), dtype=np.float32)
            for i in range(raw_masks.shape[0]):
                out_masks[i, 0] = resize_2d(raw_masks[i, 0], img_size, is_mask=True)

        return out_imgs, out_masks

    if p.name.endswith((".nii", ".nii.gz")):
        if nib is None:
            raise ImportError("Install 'nibabel' to load NIfTI (.nii / .nii.gz) volumes.")
        vol = nib.load(str(p)).get_fdata().astype(np.float32)
        if vol.ndim == 3:
            vol = np.moveaxis(vol, -1, 0)
            out_imgs = np.zeros((vol.shape[0], 2, img_size[0], img_size[1]), dtype=np.float32)
            for i in range(vol.shape[0]):
                slc = resize_2d(vol[i], img_size, is_mask=False)
                out_imgs[i, 0] = slc
                out_imgs[i, 1] = slc
        elif vol.ndim == 4:
            vol = np.moveaxis(vol, 2, 0)
            n_s, _, _, n_m = vol.shape
            out_imgs = np.zeros((n_s, n_m, img_size[0], img_size[1]), dtype=np.float32)
            for i in range(n_s):
                for m in range(n_m):
                    out_imgs[i, m] = resize_2d(vol[i, :, :, m], img_size, is_mask=False)
        else:
            raise ValueError(f"Unsupported NIfTI volume shape: {vol.shape}")

        out_masks = None
        if mask_path is not None:
            m_vol = nib.load(str(mask_path)).get_fdata().astype(np.float32)
            if m_vol.ndim == 3:
                m_vol = np.moveaxis(m_vol, -1, 0)
            out_masks = np.zeros((m_vol.shape[0], 1, img_size[0], img_size[1]), dtype=np.float32)
            for i in range(m_vol.shape[0]):
                out_masks[i, 0] = resize_2d(m_vol[i], img_size, is_mask=True)

        return out_imgs, out_masks

    pil_gray = Image.open(p).convert("L")
    slc = resize_2d(np.asarray(pil_gray, dtype=np.float32), img_size, is_mask=False)
    out_imgs = np.stack([slc, slc], axis=0)[None, ...]
    out_masks = None
    if mask_path is not None:
        m_pil = Image.open(Path(mask_path)).convert("L")
        m_slc = resize_2d(np.asarray(m_pil, dtype=np.float32), img_size, is_mask=True)
        out_masks = m_slc[None, None, ...]
    return out_imgs, out_masks
