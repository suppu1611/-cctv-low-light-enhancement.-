"""
retinex.py
----------
Single-Scale Retinex (SSR) — an alternative low-light enhancement method,
used here as a point of comparison against the CLAHE pipeline.

Retinex theory models an observed image I(x, y) as the product of the
scene's true reflectance R(x, y) and the illumination L(x, y) falling on
it:

    I(x, y) = R(x, y) * L(x, y)

The illumination component is what makes a scene look "dark" — the
reflectance (the actual detail/texture of the objects) is largely
independent of lighting. SSR estimates the illumination by heavily
blurring the image (a Gaussian blur acts as a low-pass filter, which is
a rough estimate of the slowly-varying illumination field) and then
recovers an enhanced version of the reflectance in the log domain:

    log(R) = log(I) - log(I * Gaussian_blur)

Working in the log domain compresses the dynamic range, which is what
gives Retinex its characteristic brightening effect on shadows without
blowing out already-bright areas.
"""

import cv2
import numpy as np


def single_scale_retinex(image, sigma=80):
    """
    Apply Single-Scale Retinex to a single BGR frame.

    Parameters
    ----------
    image : np.ndarray
        Input frame in BGR format (as read by OpenCV), dtype uint8.
    sigma : float
        Standard deviation of the Gaussian blur used to estimate the
        illumination component. Larger sigma -> smoother illumination
        estimate -> more global contrast enhancement. Typical values
        range from 15 (fine detail) to 250 (large-scale contrast).

    Returns
    -------
    np.ndarray
        Enhanced BGR frame, dtype uint8.
    """
    # Work in float64 and add a small epsilon to avoid log(0).
    image_float = image.astype(np.float64) + 1.0

    # Estimate the illumination component via Gaussian blur.
    illumination = cv2.GaussianBlur(image_float, (0, 0), sigmaX=sigma)

    # Retinex output in the log domain: log(reflectance) =
    # log(image) - log(illumination).
    retinex = np.log(image_float) - np.log(illumination)

    # Normalize each channel independently back to the 0-255 range so
    # the result can be displayed/encoded as a standard uint8 image.
    enhanced = np.zeros_like(retinex)
    for channel in range(retinex.shape[2]):
        channel_data = retinex[:, :, channel]
        min_val, max_val = channel_data.min(), channel_data.max()
        # Guard against a flat channel (min == max) to avoid divide-by-zero.
        if max_val - min_val > 1e-6:
            enhanced[:, :, channel] = (
                (channel_data - min_val) / (max_val - min_val) * 255.0
            )
        else:
            enhanced[:, :, channel] = 0.0

    # The min-max normalization above should mathematically land every
    # value in [0, 255], but floating-point rounding can still push a
    # handful of pixels a hair outside that range (e.g. 255.0000001 or
    # -0.0000001). Casting float -> uint8 does NOT clip / saturate -
    # it wraps around, so an unclipped out-of-range value here would
    # silently become a stray black or white pixel instead of erroring.
    # Clip explicitly before the cast to guarantee no wraparound.
    return np.clip(enhanced, 0, 255).astype(np.uint8)
