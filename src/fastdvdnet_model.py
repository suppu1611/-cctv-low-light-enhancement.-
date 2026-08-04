"""
fastdvdnet_model.py
--------------------
FastDVDnet architecture (Tassano, Delon & Veit, "FastDVDnet: Towards
Real-Time Deep Video Denoising Without Flow Estimation", CVPR 2020).

Vendored from the model definition in the official repository
(https://github.com/m-tassano/fastdvdnet, models.py, MIT licensed) -
only the architecture classes are copied here, not the training/data-
loading/logging code from the rest of that repo, since this project
only needs inference. Layer names/shapes are kept identical to the
original so the bundled pretrained checkpoints (models/fastdvdnet_*.pth)
load via load_state_dict() without any remapping beyond stripping the
DataParallel "module." prefix (see fastdvdnet_infer.load_model).

Architecture summary: two cascaded 3-frame denoising blocks (DenBlock),
each a small U-Net (2 downsample / 2 upsample stages via strided conv
and PixelShuffle, with BatchNorm after every conv). The first stage
denoises 3 overlapping windows of a 5-frame input independently; the
second stage combines those 3 intermediate results into the final
output for the center frame. This two-stage design is what lets the
model use temporal information from neighboring frames without any
explicit motion estimation/optical flow step.
"""

import torch
import torch.nn as nn


class CvBlock(nn.Module):
    """(Conv2d => BatchNorm => ReLU) x2, channel count unchanged after the first conv."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.convblock(x)


class InputCvBlock(nn.Module):
    """
    Entry block: a grouped conv (one group per input frame, so each
    frame's [3 RGB + 1 noise-map] channels are processed independently
    at first) followed by a regular conv that mixes across frames.
    """

    def __init__(self, num_in_frames, out_ch):
        super().__init__()
        self.interm_ch = 30
        self.convblock = nn.Sequential(
            nn.Conv2d(
                num_in_frames * (3 + 1),  # 3 RGB channels + 1 noise-map channel, per input frame
                num_in_frames * self.interm_ch,
                kernel_size=3,
                padding=1,
                groups=num_in_frames,
                bias=False,
            ),
            nn.BatchNorm2d(num_in_frames * self.interm_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_in_frames * self.interm_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.convblock(x)


class DownBlock(nn.Module):
    """Stride-2 conv (downscale) followed by a CvBlock."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            CvBlock(out_ch, out_ch),
        )

    def forward(self, x):
        return self.convblock(x)


class UpBlock(nn.Module):
    """A CvBlock followed by a conv + PixelShuffle(2) (upscale)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.convblock = nn.Sequential(
            CvBlock(in_ch, in_ch),
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.convblock(x)


class OutputCvBlock(nn.Module):
    """Conv => BatchNorm => ReLU => Conv (no activation on the final conv)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.convblock(x)


class DenBlock(nn.Module):
    """
    One denoising stage: takes 3 frames + a noise map, returns one
    denoised frame (the middle of the 3). A small U-Net with 2
    downsample/upsample levels; the final output is a residual applied
    to the middle input frame (in1 - predicted_noise), not a direct
    reconstruction.
    """

    def __init__(self, num_input_frames=3):
        super().__init__()
        self.chs_lyr0 = 32
        self.chs_lyr1 = 64
        self.chs_lyr2 = 128

        self.inc = InputCvBlock(num_in_frames=num_input_frames, out_ch=self.chs_lyr0)
        self.downc0 = DownBlock(in_ch=self.chs_lyr0, out_ch=self.chs_lyr1)
        self.downc1 = DownBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr2)
        self.upc2 = UpBlock(in_ch=self.chs_lyr2, out_ch=self.chs_lyr1)
        self.upc1 = UpBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr0)
        self.outc = OutputCvBlock(in_ch=self.chs_lyr0, out_ch=3)

    def forward(self, in0, in1, in2, noise_map):
        """
        in0, in1, in2: Tensor [N, 3, H, W] in [0, 1] - 3 consecutive frames.
        noise_map: Tensor [N, 1, H, W] in [0, 1] - constant noise-sigma map.
        Returns: Tensor [N, 3, H, W] - denoised version of in1 (the middle frame).
        """
        x0 = self.inc(torch.cat((in0, noise_map, in1, noise_map, in2, noise_map), dim=1))
        x1 = self.downc0(x0)
        x2 = self.downc1(x1)
        x2 = self.upc2(x2)
        x1 = self.upc1(x1 + x2)
        x = self.outc(x0 + x1)
        return in1 - x


class FastDVDnet(nn.Module):
    """
    Full FastDVDnet model: two cascaded DenBlocks. The first stage runs
    3 times over overlapping 3-frame windows of the 5-frame input
    (frames [0,1,2], [1,2,3], [2,3,4]); the second stage combines those
    3 intermediate results into the final denoised center frame (index 2).
    """

    def __init__(self, num_input_frames=5):
        super().__init__()
        self.num_input_frames = num_input_frames
        self.temp1 = DenBlock(num_input_frames=3)
        self.temp2 = DenBlock(num_input_frames=3)

    def forward(self, x, noise_map):
        """
        x: Tensor [N, num_input_frames*3, H, W] in [0, 1] - the 5 frames
           concatenated on the channel axis (not stacked on a new dim).
        noise_map: Tensor [N, 1, H, W] in [0, 1].
        Returns: Tensor [N, 3, H, W] - the denoised center frame.
        """
        (x0, x1, x2, x3, x4) = tuple(x[:, 3 * m : 3 * m + 3, :, :] for m in range(self.num_input_frames))

        x20 = self.temp1(x0, x1, x2, noise_map)
        x21 = self.temp1(x1, x2, x3, noise_map)
        x22 = self.temp1(x2, x3, x4, noise_map)

        return self.temp2(x20, x21, x22, noise_map)
