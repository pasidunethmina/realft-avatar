# coding: utf-8
"""
SourceEncoder (once per call) and GeneratorLite (every frame).

The point of the feature pyramid: LivePortrait's generator must re-create fine
detail from warped 64 px features alone, and pays 504 GFLOPs upsampling to 256 px
with 128 channels to do it. We warp the reference's 128 and 256 px features too and
feed them in as skips, so detail is COPIED from the reference rather than
regenerated -- which is what lets the decoder be thin (README section 2).

Everything is plain 3x3 convolution: on a GPU, depthwise separable convolutions
have few FLOPs but are memory-bound and do not use the tensor cores.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ResBlock2d, SameBlock2d
from .motion import ALIGN_CORNERS


def warp_with(feature, deformation):
    """Warp `feature` by a (B, h, w, 2) flow, resampling the flow if resolutions differ.

    The flow is a field of normalised coordinates sampled on a lattice whose corner
    samples sit at -1 and +1 (the align_corners=True convention, see lite/motion.py).
    It must therefore be resampled with align_corners=True: with False the corners
    move inwards by half a pixel, which shifts and slightly shrinks the warp. That
    misaligns the 128 and 256 px features against the 64 px flow and blurs exactly
    the detail the feature pyramid exists to copy from the reference.

    With align_corners=True the upsampling of an identity flow is exact, because
    bilinear interpolation of a linear ramp is exact (checked in
    tools/check_geometry.py).
    """
    _, h_f, w_f, _ = deformation.shape
    _, _, h, w = feature.shape
    if (h_f, w_f) != (h, w):
        deformation = deformation.permute(0, 3, 1, 2)
        deformation = F.interpolate(deformation, size=(h, w), mode="bilinear", align_corners=True)
        deformation = deformation.permute(0, 2, 3, 1)
    return F.grid_sample(feature, deformation, align_corners=ALIGN_CORNERS, padding_mode="border")


class SourceEncoder(nn.Module):
    """Reference image -> feature pyramid at 256, 128 and 64 px.

    Runs once per call, so its cost does not matter for the frame rate; it is still
    small (a few ms on CPU).
    """

    def __init__(self, width=32, image_channel=3):
        super().__init__()
        self.c256 = width
        self.c128 = width * 2
        self.c64 = width * 4

        self.first = SameBlock2d(image_channel, self.c256, kernel_size=7, padding=3)
        self.down1 = SameBlock2d(self.c256, self.c128)   # applied after pooling
        self.down2 = SameBlock2d(self.c128, self.c64)

    def forward(self, source_image):
        f256 = self.first(source_image)                              # (B, w,   256, 256)
        f128 = self.down1(F.avg_pool2d(f256, 2))                     # (B, 2w,  128, 128)
        f64 = self.down2(F.avg_pool2d(f128, 2))                      # (B, 4w,   64,  64)
        return {"f256": f256, "f128": f128, "f64": f64}


class GeneratorLite(nn.Module):
    """Warped pyramid -> frame. 256x256 output, optional pixel-shuffle head to 512."""

    def __init__(self, width=32, num_bottleneck=2, upscale=1):
        super().__init__()
        c256, c128, c64 = width, width * 2, width * 4
        self.upscale = upscale

        self.bottleneck = nn.Sequential(
            *[ResBlock2d(c64) for _ in range(num_bottleneck)]
        )
        # 64 -> 128: upsampled bottleneck concatenated with the warped 128 px features
        self.up1 = SameBlock2d(c64 + c128, c128)
        # 128 -> 256: same again with the warped 256 px features
        self.up2 = SameBlock2d(c128 + c256, c256)
        self.refine = SameBlock2d(c256, c256)

        if upscale and upscale > 1:
            self.conv_img = nn.Sequential(
                nn.Conv2d(c256, 3 * (upscale ** 2), kernel_size=3, padding=1),
                nn.PixelShuffle(upscale_factor=upscale),
            )
        else:
            self.conv_img = nn.Conv2d(c256, 3, kernel_size=3, padding=1)

    def forward(self, pyramid, deformation, occlusion):
        occ64, occ128, occ256 = occlusion

        x = warp_with(pyramid["f64"], deformation) * occ64
        x = self.bottleneck(x)

        x = F.interpolate(x, scale_factor=2, mode="nearest")
        s128 = warp_with(pyramid["f128"], deformation) * occ128
        x = self.up1(torch.cat([x, s128], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="nearest")
        s256 = warp_with(pyramid["f256"], deformation) * occ256
        x = self.up2(torch.cat([x, s256], dim=1))

        x = self.refine(x)
        return torch.sigmoid(self.conv_img(x))
