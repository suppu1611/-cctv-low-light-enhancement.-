"""
zerodce_infer.py
------------------
Inference helpers for the Zero-DCE model: loading trained weights once
and running enhancement on individual OpenCV (BGR, uint8) frames.

This module intentionally does no training-related work - it exists
purely to load a checkpoint produced elsewhere and run it forward.
"""

import cv2
import numpy as np
import torch

from zerodce_model import DCENet, EXPECTED_PARAM_COUNT, apply_curves, count_parameters


def select_device():
    """Auto-select the inference device: MPS on Apple Silicon, else CPU (no CUDA branch - this project targets a Mac dev environment)."""
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def load_model(weights_path, device=None):
    """
    Load a trained DCE-Net from `weights_path`, move it to the target
    device, call .eval(), and return the model.

    device=None (default) auto-selects Apple Silicon's MPS backend
    when available, falling back to CPU otherwise. The resolved device
    is stored as `model.device` so callers - which also need to pass a
    device into enhance_frame() - don't have to duplicate the
    selection logic.

    Call this ONCE per program run and reuse the returned model for
    every frame - reloading weights from disk per frame would be
    needlessly slow and is never necessary since the model is static
    at inference time.

    Raises a clear error (rather than a confusing shape-mismatch deep
    inside load_state_dict) if the checkpoint's parameter count doesn't
    match this file's architecture - a quick sanity check that the
    weights actually belong to this DCE-Net definition.
    """
    if device is None:
        device = select_device()
    elif isinstance(device, str):
        device = torch.device(device)

    model = DCENet()
    param_count = count_parameters(model)
    if param_count != EXPECTED_PARAM_COUNT:
        raise RuntimeError(
            f"DCENet architecture has {param_count} parameters, expected {EXPECTED_PARAM_COUNT} - "
            f"the model definition in zerodce_model.py has drifted from the training-time architecture."
        )

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    model.device = device
    return model


def enhance_frame(model, frame, device):
    """
    Run Zero-DCE inference on a single OpenCV BGR uint8 frame and
    return the enhanced BGR uint8 frame.

    Steps: BGR->RGB, scale to [0,1] float32, HWC->CHW, add batch dim,
    forward pass under torch.no_grad() (inference only - no gradients
    needed or wanted), apply the predicted curves, clamp to [0,1]
    (numerical safety - guards the same float-rounding-at-the-boundary
    risk handled elsewhere in this pipeline, e.g. retinex.py and
    enhance.py's gamma LUT), scale back to [0,255], CHW->HWC, RGB->BGR,
    cast to uint8.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    batch = torch.from_numpy(chw).unsqueeze(0).to(device)

    with torch.no_grad():
        curves = model(batch)
        enhanced = apply_curves(batch, curves)

    enhanced = torch.clamp(enhanced, 0.0, 1.0)
    enhanced_hwc = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
    enhanced_uint8 = np.clip(enhanced_hwc * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(enhanced_uint8, cv2.COLOR_RGB2BGR)
