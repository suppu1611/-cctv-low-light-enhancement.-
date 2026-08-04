"""
fastdvdnet_infer.py
---------------------
Inference helpers for FastDVDnet temporal video denoising: loading
trained weights once, buffering a rolling 5-frame temporal window, and
running the model on that window to produce one denoised frame.

FastDVDnet needs 5 consecutive frames (2 before, 2 after, centered on
the frame being denoised) to do its job - it removes noise by
comparing a pixel's neighborhood across time, not just within a single
frame. See FrameBuffer below for how a single streaming pass (read one
frame, maybe emit one frame) is reconciled with that centered window.
"""

from collections import OrderedDict, deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from fastdvdnet_model import FastDVDnet


def load_model(weights_path, device=None):
    """
    Load a trained FastDVDnet from `weights_path`, move it to the
    target device, call .eval(), and return the model.

    The bundled checkpoints (models/fastdvdnet_*.pth) were saved from
    a torch.nn.DataParallel-wrapped model during training, so every key
    in the state_dict has a "module." prefix - confirmed by inspecting
    the checkpoint directly (all 162 keys prefixed). That prefix is
    stripped here before loading into this project's plain
    (non-DataParallel) FastDVDnet instance.

    device=None (default) auto-selects Apple Silicon's MPS backend
    when available, falling back to CPU otherwise. The resolved device
    is stored as `model.device`.

    Call this ONCE per program run and reuse the returned model for
    every frame - reloading weights per frame would be needlessly slow.
    """
    if device is None:
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    model = FastDVDnet(num_input_frames=5)

    raw_state_dict = torch.load(weights_path, map_location=device)
    state_dict = OrderedDict(
        (key[len("module.") :] if key.startswith("module.") else key, value)
        for key, value in raw_state_dict.items()
    )
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    model.device = device
    return model


class FrameBuffer:
    """
    Rolling window of 5 frames providing FastDVDnet's temporal context,
    fed one frame at a time as frames arrive from a video stream.

    Because the model denoises the CENTER frame of a 5-frame window (2
    frames of "past" context, 2 of "future"), a streaming loop can only
    produce frame i's output once frames i+1 and i+2 have also arrived
    - there's an inherent 2-frame latency. push() maintains a
    fixed-size sliding window (oldest frame evicted as each new one
    arrives); ready()/center_frame()/pop() let the caller know when a
    centered window is available and consume it exactly once.

    Edge handling: rather than skip the first 2 / last 2 frames of a
    video (which don't have 2 real neighbours on one side), the caller
    is expected to repeat-pad by calling push() with the first frame
    an extra CENTER_OFFSET times before real frames start (handled
    automatically by push() itself - see below) and with the last real
    frame an extra CENTER_OFFSET times after the stream ends (the
    caller's responsibility, using the same push()/ready()/pop() loop -
    see enhance.py). This way every real input frame still gets a
    denoised output, using duplicated edge frames as its missing
    context instead of being skipped.
    """

    WINDOW_SIZE = 5
    CENTER_OFFSET = WINDOW_SIZE // 2  # 2

    def __init__(self):
        self.frames = deque(maxlen=self.WINDOW_SIZE)
        self._seeded = False
        self._pushed = 0
        self._emitted = 0

    def push(self, frame):
        """
        Add one frame to the window. The very first call duplicates
        the frame CENTER_OFFSET extra times before adding it for real,
        so the window is immediately centered on frame 0 with its
        missing "past" context repeat-padded, rather than waiting for
        past frames that don't exist.
        """
        if not self._seeded:
            for _ in range(self.CENTER_OFFSET):
                self.frames.append(frame)
            self._seeded = True
        self.frames.append(frame)
        self._pushed += 1

    def ready(self):
        """True once a full 5-frame window is available AND its center hasn't been emitted yet."""
        return len(self.frames) == self.WINDOW_SIZE and self._emitted < self._pushed

    def center_frame(self):
        """The frame the current window is centered on (what the next pop() will correspond to)."""
        return self.frames[self.CENTER_OFFSET]

    def pop(self):
        """Mark the current center as consumed. Call exactly once per emission, after reading center_frame()/running denoise_frame()."""
        self._emitted += 1


def denoise_frame(model, buffer, device, noise_sigma):
    """
    Run FastDVDnet on `buffer`'s current 5-frame window and return the
    denoised center frame as BGR uint8. Does not modify `buffer` - the
    caller is responsible for calling buffer.pop() separately.

    Steps: BGR->RGB, /255 to float32, HWC->CHW per frame, concatenate
    all 5 frames on the channel axis (5*3=15 channels, matching
    FastDVDnet's expected input), add batch dim, build a constant
    noise map from `noise_sigma` (0-255 scale, divided by 255 to match
    the model's normalized input range), pad spatial dims up to a
    multiple of 4 if needed (the model has 2 downsampling stages, so
    odd-sized inputs would otherwise mismatch on the way back up -
    mirrors the padding in the original repo's temp_denoise()), run
    the forward pass under torch.no_grad(), clamp to [0,1] (the raw
    output can slightly exceed this range - verified empirically, same
    numerical-safety pattern used elsewhere in this pipeline), crop
    back to the original size, scale to [0,255], CHW->HWC, RGB->BGR,
    cast to uint8.
    """
    frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for f in buffer.frames]
    frames_chw = [np.transpose(f, (2, 0, 1)) for f in frames_rgb]
    stacked = np.concatenate(frames_chw, axis=0)  # (15, H, W)
    batch = torch.from_numpy(stacked).unsqueeze(0).to(device)  # (1, 15, H, W)

    _, _, height, width = batch.shape
    pad_h = (4 - height % 4) % 4
    pad_w = (4 - width % 4) % 4

    noise_map = torch.full((1, 1, height, width), noise_sigma / 255.0, device=device)

    if pad_h or pad_w:
        batch = F.pad(batch, (0, pad_w, 0, pad_h), mode="reflect")
        noise_map = F.pad(noise_map, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        denoised = model(batch, noise_map)

    denoised = torch.clamp(denoised, 0.0, 1.0)
    if pad_h:
        denoised = denoised[:, :, :-pad_h, :]
    if pad_w:
        denoised = denoised[:, :, :, :-pad_w]

    denoised_hwc = denoised.squeeze(0).permute(1, 2, 0).cpu().numpy()
    denoised_uint8 = np.clip(denoised_hwc * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(denoised_uint8, cv2.COLOR_RGB2BGR)
