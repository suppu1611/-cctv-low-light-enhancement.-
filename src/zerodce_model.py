"""
zerodce_model.py
-----------------
DCE-Net architecture for Zero-Reference Deep Curve Estimation
(Zero-DCE; Li et al. 2020, "Zero-Reference Deep Curve Estimation for
Low-Light Image Enhancement").

Zero-DCE reframes low-light enhancement as image-specific curve
estimation: instead of predicting an enhanced image directly, DCE-Net
predicts a set of per-pixel quadratic curve parameters that are then
applied to the input image iteratively (see apply_curves below).

This module is INFERENCE ONLY - it defines the network architecture so
externally-trained weights can be loaded via load_state_dict(). It
contains no loss functions or training code. The architecture must
match the training-time definition exactly (layer shapes, names, and
connectivity all have to line up), or load_state_dict() will fail with
a shape-mismatch or missing/unexpected-key error.
"""

import torch
import torch.nn as nn

# Sanity-check constant: the exact parameter count this architecture
# should produce. Verified by hand from the layer shapes below (896 +
# 9248*3 + 18464*2 + 13848 = 79,416) and checked programmatically by
# zerodce_infer.load_model() against every model it loads, as a
# regression guard in case the architecture ever drifts from this spec.
EXPECTED_PARAM_COUNT = 79_416


class DCENet(nn.Module):
    """
    7-layer fully convolutional network with symmetric skip
    connections (channel-wise concatenation, not addition) between
    early and late layers - a small U-Net-like design with no
    downsampling, so the output curve maps stay at the input's full
    resolution.

        conv1: 3  -> 32   (input = x)
        conv2: 32 -> 32   (input = x1)
        conv3: 32 -> 32   (input = x2)
        conv4: 32 -> 32   (input = x3)
        conv5: 64 -> 32   (input = concat(x3, x4))
        conv6: 64 -> 32   (input = concat(x2, x5))
        conv7: 64 -> 24   (input = concat(x1, x6))

    All convs are 3x3 with padding=1, so spatial dimensions are
    preserved throughout. ReLU follows conv1-conv6; conv7's output
    passes through tanh instead, bounding the predicted curve
    parameters to [-1, 1].
    """

    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv7 = nn.Conv2d(64, 24, 3, padding=1)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], dim=1)))
        curves = torch.tanh(self.conv7(torch.cat([x1, x6], dim=1)))
        return curves


def apply_curves(x, curves, n_iter=8):
    """
    Apply DCE-Net's predicted curve parameters to an image, iteratively,
    using the Zero-DCE Light-Enhancement curve:

        LE(x) = x + A * x * (1 - x)

    applied n_iter times in sequence, each iteration consuming its own
    3-channel (R, G, B) slice of `curves`. This quadratic form is
    self-limiting (x*(1-x) -> 0 as x -> 0 or 1), which is what keeps
    the iterated result numerically well-behaved without needing an
    explicit clip after every step - see zerodce_infer.enhance_frame()
    for the final clamp applied once after all iterations.

    Parameters
    ----------
    x : torch.Tensor
        Input image batch, shape (N, 3, H, W), values in [0, 1].
    curves : torch.Tensor
        Predicted curve parameters from DCENet.forward(), shape
        (N, 24, H, W), values in [-1, 1] (post-tanh). 24 = n_iter * 3.
    n_iter : int
        Number of curve iterations (default 8, matching the 24 output
        channels = 8 groups of 3).

    Returns
    -------
    torch.Tensor
        Enhanced image batch, same shape as `x`.
    """
    for i in range(n_iter):
        a = curves[:, i * 3 : (i + 1) * 3, :, :]
        x = x + a * (x * (1 - x))
    return x


def count_parameters(model):
    """Total trainable parameter count - used to sanity-check an instantiated model against EXPECTED_PARAM_COUNT."""
    return sum(p.numel() for p in model.parameters())
