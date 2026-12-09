# Multimodal Medical Image Segmentation Dashboard with Uncertainty Visualization

An interactive Streamlit and PyTorch dashboard for 2D medical image slice segmentation and epistemic uncertainty quantification using a Monte Carlo Dropout U-Net.

## Repository Structure

* `dataset.py` — Slice loading (`.npz`, `.nii`/`.nii.gz`, or 2D images), intensity normalization, resizing, and synthetic multimodal slice generation.
* `model.py` — 2D `MCDropoutUNet` architecture with spatial dropout, combined soft Dice + BCE loss, Dice/IoU metrics, and stochastic Monte Carlo dropout inference.
* `train_eval.py` — Trains on 240 training/validation slices (220 train + 20 validation) and evaluates on 60 held-out test slices using 15 Monte Carlo forward passes.
* `app.py` — Interactive Streamlit dashboard displaying original slice, predicted mask, ground truth (when available), and uncertainty heatmap with threshold sliders and low-confidence region highlighting.

## Installation

Install the required dependencies:

```bash
pip install torch torchvision numpy matplotlib streamlit pillow scipy
