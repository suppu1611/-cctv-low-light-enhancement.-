"""
metrics.py
----------
Objective image-quality metrics used to evaluate the enhancement
pipeline:

  - No-reference metrics (brightness, contrast, entropy, NIQE-style
    naturalness): these need only the image itself, so they can be
    computed on both the original (dark) frame and the enhanced frame
    to show a before/after comparison.

  - Reference metrics (PSNR, SSIM): these need a ground-truth frame to
    compare against, so they can only be computed when one is
    available (e.g. a well-lit shot of the same scene).

NIQE limitation
----------------
Genuine NIQE (Mittal, Soundararajan & Bovik, 2013) scores an image by
extracting MSCN/AGGD natural-scene-statistics features and measuring
their Mahalanobis distance to a multivariate Gaussian model that was
FITTED OFFLINE ON A LARGE CORPUS OF PRISTINE (undistorted) PHOTOS. That
pretrained model is normally shipped as a `modelparameters.mat` file.

Before writing compute_niqe(), we checked what was actually
installable in this project's environment:
  - `pyiqa` resolves without conflicts, but `pip install --dry-run
    pyiqa` shows it would pull in ~90 packages, including
    torch-2.13.0, torchvision-0.28.0, transformers-5.14.1,
    tensorboard, datasets, pandas, and numba - several GB of ML
    dependencies just to compute one metric. It would also downgrade
    numpy (2.5.1 -> 2.4.6) and install opencv-python-headless
    alongside the project's existing opencv-python, which both provide
    the `cv2` module and can silently shadow one another. On top of
    the install itself, pyiqa's NIQE also downloads pretrained model
    weights over the network on first use. Given all that, we did NOT
    install it - this is a deliberate choice, not an oversight.
  - The standalone `pip install niqe` package installs cleanly (no
    heavy dependencies), but it does NOT bundle the required
    modelparameters.mat file and its scale-fusion loop has a bug
    (`if features == None` on a numpy array) that raises at runtime on
    the second processing scale. It is not usable as-is. (We installed
    it, confirmed both problems, then uninstalled it.)

Given that, compute_niqe() below implements the same underlying
building block real NIQE is built on (MSCN coefficients + moment-based
Generalized Gaussian Distribution fitting), but instead of comparing to
a pretrained pristine-image model, it scores how far the image's own
statistics deviate from the ideal Gaussian shape (alpha ~= 2) that
natural, undistorted images tend to exhibit. Lower still means "more
natural / fewer artifacts", matching the direction of real NIQE, but
the absolute numbers are NOT comparable to published NIQE scores. This
is documented here as a known limitation for the report.
"""

import cv2
import numpy as np
from scipy.special import gamma
from skimage.measure import shannon_entropy
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Precomputed once at import time: a lookup table mapping candidate GGD
# shape parameters (alpha) to their theoretical variance/mean-abs ratio
# (rho). Used to find the alpha whose ratio best matches a set of
# sample coefficients, via the standard moment-matching method for
# Generalized Gaussian Distributions.
_GGD_ALPHA_CANDIDATES = np.arange(0.2, 10.0, 0.001)
_GGD_RHO_TABLE = (
    gamma(1.0 / _GGD_ALPHA_CANDIDATES) * gamma(3.0 / _GGD_ALPHA_CANDIDATES)
) / (gamma(2.0 / _GGD_ALPHA_CANDIDATES) ** 2)


def _to_grayscale(image):
    """Convert a BGR frame to grayscale; pass through if already single-channel."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def compute_no_reference_metrics(image):
    """
    Compute brightness, contrast, and entropy for a single image.

    - brightness: mean pixel intensity (0-255). Low-light frames score
      low here; a successful enhancement should raise this.
    - contrast: standard deviation of pixel intensity. Flat, washed-out
      frames score low; more visible detail/edges raises this.
    - entropy: Shannon entropy of the intensity histogram, in bits.
      Roughly measures how much information/detail the frame carries -
      a frame that's mostly a single dark blob has low entropy.

    Parameters
    ----------
    image : np.ndarray
        BGR (or single-channel) image, dtype uint8.

    Returns
    -------
    dict with keys "brightness", "contrast", "entropy" (all floats).
    """
    gray = _to_grayscale(image)
    gray_float = gray.astype(np.float64)

    return {
        "brightness": float(np.mean(gray_float)),
        "contrast": float(np.std(gray_float)),
        "entropy": float(shannon_entropy(gray)),
    }


def _mscn_coefficients(gray, C=1.0):
    """
    Compute Mean Subtracted Contrast Normalized (MSCN) coefficients.

    This is the core preprocessing step behind NIQE/BRISQUE: locally
    normalizing each pixel by the local mean and standard deviation
    (estimated with a Gaussian window) removes low-frequency
    brightness/contrast variation, leaving behind statistics that are
    very consistent across natural, undistorted images - and
    predictably different for noisy, blurry, or over-processed ones.
    """
    gray = gray.astype(np.float64)
    local_mean = cv2.GaussianBlur(gray, (7, 7), 7 / 6)
    local_mean_sq = local_mean * local_mean
    local_var = cv2.GaussianBlur(gray * gray, (7, 7), 7 / 6) - local_mean_sq
    local_std = np.sqrt(np.abs(local_var))
    return (gray - local_mean) / (local_std + C)


def _estimate_ggd_shape(coefficients):
    """
    Estimate the shape parameter (alpha) and variance of a zero-mean
    Generalized Gaussian Distribution fitted to `coefficients`, using
    the standard moment-matching estimator from Mittal et al.

    alpha ~= 2 corresponds to a Gaussian-like distribution, which is
    what MSCN coefficients of natural, undistorted images tend to
    follow. Values further from 2 indicate the image's local contrast
    statistics have been disrupted (by noise, blur, or artifacts).
    """
    coefficients = coefficients.flatten()
    variance = float(np.mean(coefficients ** 2))
    mean_abs = float(np.mean(np.abs(coefficients)))

    if mean_abs < 1e-8:
        # Degenerate (perfectly flat) patch - treat as ideally Gaussian.
        return 2.0, variance

    rho = variance / (mean_abs ** 2)
    best_index = int(np.argmin(np.abs(_GGD_RHO_TABLE - rho)))
    alpha = float(_GGD_ALPHA_CANDIDATES[best_index])
    return alpha, variance


def compute_niqe(image):
    """
    Compute a NIQE-style natural-scene-statistics quality score.

    APPROXIMATION - NOT the standard published NIQE metric. This does
    not use a pretrained pristine-image model (e.g. via `pyiqa`); see
    the module docstring for why. Lower values indicate statistics
    closer to a natural, undistorted image; higher values indicate more
    distortion/artifacts. Scores are only meaningful relative to each
    other (e.g. before vs. after enhancement on the same frame), not as
    absolute, corpus-calibrated NIQE scores.
    """
    gray = _to_grayscale(image)
    mscn = _mscn_coefficients(gray)
    alpha, variance = _estimate_ggd_shape(mscn)

    # Deviation from the ideal Gaussian shape (alpha = 2), scaled by
    # the coefficient magnitude so near-flat regions (variance ~ 0)
    # don't get an artificially perfect score.
    return float(abs(alpha - 2.0) * np.sqrt(variance))


def compute_local_contrast(image, patch_size=16):
    """
    Average local contrast: the standard deviation of pixel intensity
    computed independently within each non-overlapping `patch_size` x
    `patch_size` tile, then averaged across all tiles.

    This is deliberately different from compute_no_reference_metrics()'s
    "contrast" (which is the GLOBAL std dev across the whole frame).
    CLAHE operates tile-by-tile and explicitly trades away global
    contrast for local contrast (that's what "contrast LIMITED" +
    "ADAPTIVE" mean) - a frame can gain a lot of local, per-region
    contrast from CLAHE while its global std dev barely moves or even
    drops. Global std is therefore the wrong measure of whether CLAHE
    worked; this patch-based measure is.
    """
    gray = _to_grayscale(image).astype(np.float64)
    height, width = gray.shape

    local_stds = []
    for y in range(0, height - patch_size + 1, patch_size):
        for x in range(0, width - patch_size + 1, patch_size):
            patch = gray[y : y + patch_size, x : x + patch_size]
            local_stds.append(np.std(patch))

    if not local_stds:
        # Image smaller than one patch - fall back to the whole image.
        return float(np.std(gray))

    return float(np.mean(local_stds))


def compute_visible_detail_percentage(image, low=20, high=235):
    """
    Percentage of pixels whose grayscale intensity falls within
    [low, high] (default 20-235).

    Pixels crushed near-black (<20) or blown out near-white (>235)
    carry effectively no visible detail regardless of what the mean
    brightness says - a frame can have a "good" mean brightness while
    still being mostly unusable if it's bimodal (a sea of black with a
    few blown-out highlights). This metric captures that directly,
    which raw brightness mean does not.
    """
    gray = _to_grayscale(image)
    in_range = (gray >= low) & (gray <= high)
    return float(np.mean(in_range) * 100.0)


def compute_reference_metrics(enhanced, ground_truth):
    """
    Compute PSNR and SSIM between an enhanced frame and a ground-truth
    reference frame of the same scene.

    - PSNR (Peak Signal-to-Noise Ratio, dB): higher is better; measures
      pixel-level fidelity to the reference.
    - SSIM (Structural Similarity Index, 0-1): higher is better;
      measures perceptual/structural similarity rather than raw pixel
      differences.

    Parameters
    ----------
    enhanced, ground_truth : np.ndarray
        BGR images, dtype uint8, with matching dimensions.

    Returns
    -------
    dict with keys "psnr" and "ssim" (floats).
    """
    if enhanced.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: enhanced={enhanced.shape} vs ground_truth={ground_truth.shape}"
        )

    psnr = peak_signal_noise_ratio(ground_truth, enhanced, data_range=255)
    ssim = structural_similarity(
        ground_truth, enhanced, channel_axis=-1 if enhanced.ndim == 3 else None, data_range=255
    )
    return {"psnr": float(psnr), "ssim": float(ssim)}


def compute_full_no_reference_metrics(image):
    """
    Convenience wrapper bundling every no-reference metric for a single
    frame: brightness, (global) contrast, entropy, the approximate
    NIQE-style score, local contrast, and visible-detail percentage.

    Intended to be called once per sampled frame; evaluate.py averages
    the results across multiple sampled frames (mean/std) rather than
    relying on a single frame, which can be unrepresentative.
    """
    metrics = compute_no_reference_metrics(image)
    metrics["niqe_approx"] = compute_niqe(image)
    metrics["local_contrast"] = compute_local_contrast(image)
    metrics["visible_detail_pct"] = compute_visible_detail_percentage(image)
    return metrics
