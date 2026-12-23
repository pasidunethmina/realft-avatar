# coding: utf-8
"""
Basic 2D building blocks for the lightweight receiver.

Deliberately plain: 3x3 convolutions, BatchNorm, ReLU/LeakyReLU. No depthwise
separable convolutions -- on a GPU they have few FLOPs but are memory-bound and
slower than dense 3x3, which uses the tensor cores (README section 2).

`make_coordinate_grid` and `kp2gaussian` follow FOMM's definitions (FOMM/modules/util.py)
restricted to 2D, so the warp semantics match FOMM exactly.
"""

import torch
import torch.nn.functional as F
from torch import nn


def make_coordinate_grid(spatial_size, dtype=torch.float32, device=None):
    """(h, w) -> (h, w, 2) grid in [-1, 1], last dim ordered (x, y).

    The (x, y) order and the -1..1 range are what F.grid_sample expects:
    grid[..., 0] indexes width, grid[..., 1] indexes height.
    """
    h, w = spatial_size
    x = torch.arange(w, dtype=dtype, device=device)
    y = torch.arange(h, dtype=dtype, device=device)
    # same normalisation as FOMM: (2*i / (n-1)) - 1
    x = (2.0 * x / (w - 1)) - 1.0
    y = (2.0 * y / (h - 1)) - 1.0
    yy = y.view(-1, 1).repeat(1, w)
    xx = x.view(1, -1).repeat(h, 1)
    return torch.cat([xx.unsqueeze(2), yy.unsqueeze(2)], dim=2)


def kp2gaussian(kp_2d, spatial_size, kp_variance=0.01, grid=None):
    """Gaussian heatmap per keypoint.

    kp_2d: (B, K, 2) in [-1, 1], (x, y) order.
    grid:  optional (1, 1, h, w, 2) coordinate grid to reuse instead of rebuilding it.
    returns: (B, K, h, w)
    """
    if grid is None:
        grid = make_coordinate_grid(spatial_size, dtype=kp_2d.dtype, device=kp_2d.device)
        grid = grid.view(1, 1, *spatial_size, 2)
    mean = kp_2d.view(kp_2d.shape[0], kp_2d.shape[1], 1, 1, 2)
    d = (grid - mean) ** 2
    return torch.exp(-0.5 * d.sum(-1) / kp_variance)


class SameBlock2d(nn.Module):
    """conv 3x3 -> BN -> activation, resolution preserved."""

    def __init__(self, in_f, out_f, kernel_size=3, padding=1, lrelu=False):
        super().__init__()
        self.conv = nn.Conv2d(in_f, out_f, kernel_size=kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_f, affine=True)
        self.act = nn.LeakyReLU(0.2, inplace=True) if lrelu else nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DownBlock2d(nn.Module):
    """conv 3x3 -> BN -> ReLU -> 2x average pool."""

    def __init__(self, in_f, out_f, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_f, out_f, kernel_size=kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_f, affine=True)

    def forward(self, x):
        x = F.relu(self.norm(self.conv(x)), inplace=True)
        return F.avg_pool2d(x, kernel_size=2)


class UpBlock2d(nn.Module):
    """2x nearest upsample -> conv 3x3 -> BN -> ReLU."""

    def __init__(self, in_f, out_f, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_f, out_f, kernel_size=kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_f, affine=True)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return F.relu(self.norm(self.conv(x)), inplace=True)


class ResBlock2d(nn.Module):
    """Pre-activation residual block, resolution and channels preserved."""

    def __init__(self, features, kernel_size=3, padding=1):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(features, features, kernel_size=kernel_size, padding=padding)
        self.norm1 = nn.BatchNorm2d(features, affine=True)
        self.norm2 = nn.BatchNorm2d(features, affine=True)

    def forward(self, x):
        out = self.conv1(F.relu(self.norm1(x), inplace=True))
        out = self.conv2(F.relu(self.norm2(out), inplace=True))
        return out + x


class Hourglass(nn.Module):
    """Small 2D U-Net used by the dense-motion network.

    Encoder halves the resolution `num_blocks` times, decoder brings it back and
    concatenates the matching encoder feature (FOMM's Hourglass, 2D only).
    """

    def __init__(self, in_features, block_expansion=32, num_blocks=4, max_features=256):
        super().__init__()
        # Encoder: level i outputs min(max_features, block_expansion * 2^(i+1)) channels.
        down = []
        for i in range(num_blocks):
            in_f = in_features if i == 0 else min(max_features, block_expansion * (2 ** i))
            out_f = min(max_features, block_expansion * (2 ** (i + 1)))
            down.append(DownBlock2d(in_f, out_f))
        self.down_blocks = nn.ModuleList(down)

        # Decoder: every level except the deepest also receives the encoder skip,
        # hence the factor 2 on its input channels.
        up = []
        for i in reversed(range(num_blocks)):
            factor = 1 if i == num_blocks - 1 else 2
            in_f = factor * min(max_features, block_expansion * (2 ** (i + 1)))
            out_f = min(max_features, block_expansion * (2 ** i))
            up.append(UpBlock2d(in_f, out_f))
        self.up_blocks = nn.ModuleList(up)

        # final concat is with the hourglass input itself
        self.out_filters = block_expansion + in_features

    def forward(self, x):
        skips = [x]
        out = x
        for blk in self.down_blocks:
            out = blk(out)
            skips.append(out)
        # skips = [input, d0, ..., d_{n-1}]; the deepest feature starts the decoder
        out = skips.pop()
        for blk in self.up_blocks:
            out = blk(out)
            out = torch.cat([out, skips.pop()], dim=1)
        return out
