# coding: utf-8
"""Place the warp's detail to the pixel, not to the flow's 4-pixel grid.

`DenseMotion25D` predicts the flow on a 64x64 lattice. `warp_with` then
bilinearly resamples that field up to 128 and 256 px to warp the finer levels of
the reference pyramid. Bilinear resampling of a flow is smooth by construction,
so the correspondence it expresses cannot vary faster than its 4-pixel spacing,
and it blurs across exactly the places where correspondence changes abruptly:
the silhouette, the eyelid, the lip line, the frame of a pair of glasses.

That ceiling was measured (RESULTS.md 4e). The student reproduces 93% of the
teacher's high-frequency energy but places it with correlation 0.150, where the
teacher's own detail shifted a single pixel still scores 0.461 and shifted two
pixels scores 0.025. So the detail is one to two pixels out -- the scale of the
flow's own grid. Warping the reference by the predicted flow alone scores 0.050,
against 0.150 for the finished frame, so the loss happens in the warp and the
generator is faithfully rendering a poor correspondence.

Two heads, which attack it from different directions and can be used together.

`EdgeAwareUpsample` adds a learned, bounded deviation to the bilinear
resampling, in the spirit of RAFT's convex upsampling: for every output pixel,
predict nine weights over the 3x3 neighbourhood of coarse flow vectors and take
a convex combination of their offsets from the centre. A convex combination of
neighbouring correspondences is still a correspondence -- it cannot invent a
coordinate outside the neighbourhood's range -- but the weights can collapse
onto one side of an edge instead of averaging across it, which is what bilinear
cannot do. Cost is one convolution at 64 px.

It is written as `bilinear + gate * deviation` rather than as a convex
combination outright, for a reason worth recording: a pure convex upsampler
cannot be initialised to bilinear here. With `align_corners=True` the mapping
from 256 px back to the 64 px lattice has a stride of 63/255, whose sub-pixel
offset does not repeat every 4 pixels, so no periodic 9-weight pattern
reproduces bilinear exactly. Initialising the weights to the centre tap instead
starts the head at nearest-neighbour upsampling, which measured 2.95 px of error
against an identity flow -- worse than the defect being fixed. Keeping bilinear
as the base and gating the deviation to zero avoids that entirely.

`ResidualFlow` predicts a small additive correction at full resolution from the
warped reference itself. This is the part that can move a correspondence
*outside* the coarse neighbourhood, so it is deliberately bounded: a `tanh`
times a few pixels' worth of normalised coordinates. The scale matters. Left
unbounded it is free to undo the keypoint warp and relearn correspondence from
scratch, which is both unnecessary and unstable; v1's `residual_flow_scale` of
0.1 exists for the same reason.

Both are initialised to be exactly the identity, so a model that adds them
starts from the behaviour it had without them and learns only the correction.
Without that, training restarts from a randomly perturbed warp and the first
few thousand steps are spent recovering ground the model already held.

Neither head sees the target frame -- it does not exist at inference. They work
the way `DenseMotion25D` already does: the keypoints say where things should go,
and the reference's own structure says where its edges are.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAwareUpsample(nn.Module):
    """Bilinear flow upsampling plus a learned, bounded, edge-aware deviation.

    `factor` is the resolution ratio, 4 for 64 -> 256. The weights come from the
    coarse-resolution evidence the motion module already produced, so this adds
    one convolution at 64 px rather than anything at full resolution.

    At initialisation the gate is zero, so the output is exactly bilinear and a
    model that gains this head starts from the behaviour it had without it.
    """

    def __init__(self, in_channels, factor=4, hidden=64):
        super().__init__()
        self.factor = factor
        f2 = factor * factor
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            # 9 weights per output pixel, plus one gate per output pixel
            nn.Conv2d(hidden, (9 + 1) * f2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, evidence, flow, size=None):
        """evidence: (B, C, h, w). flow: (B, h, w, 2) normalised coordinates.

        Returns (B, H, W, 2) where H, W is `size` or h*factor, w*factor.
        """
        f = self.factor
        B, h, w, _ = flow.shape
        H, W = size if size is not None else (h * f, w * f)

        fl = flow.permute(0, 3, 1, 2)
        base = F.interpolate(fl, size=(H, W), mode="bilinear", align_corners=True)

        out = self.net(evidence)
        logits, gate = out[:, :9 * f * f], out[:, 9 * f * f:]
        weight = torch.softmax(logits.view(B, 1, 9, f, f, h, w), dim=2)

        # The 3x3 neighbourhood, as offsets from the centre tap, so that all
        # mass on the centre means no deviation at all.
        #
        # Replicate-pad rather than letting `unfold` zero-pad. The flow holds
        # absolute normalised coordinates, so a zero neighbour is the centre of
        # the image, not a missing one: at a corner the offset to it is a full
        # 1.0 in normalised units, which is 127 px at 256. That let the head
        # produce flow of up to 91 px at the border -- measured -- and the
        # border is the silhouette, where correspondence matters most.
        nb = F.unfold(F.pad(fl, (1, 1, 1, 1), mode="replicate"),
                      kernel_size=3).view(B, 2, 9, h, w)
        nb = nb - nb[:, :, 4:5]
        dev = (weight * nb.view(B, 2, 9, 1, 1, h, w)).sum(dim=2)

        def spread(t, c):
            t = t.permute(0, 1, 4, 2, 5, 3).reshape(B, c, h * f, w * f)
            return t if (h * f, w * f) == (H, W) else F.interpolate(
                t, size=(H, W), mode="bilinear", align_corners=True)

        dev = spread(dev, 2)
        g = spread(torch.tanh(gate).view(B, 1, f, f, h, w), 1)
        return (base + g * dev).permute(0, 2, 3, 1)


class ResidualFlow(nn.Module):
    """A bounded additive flow correction, predicted at full resolution.

    Sees the warped reference and the occlusion map: enough to notice that an
    edge in the warped image has landed off where the geometry says it should
    be. `max_shift` is in pixels, converted to the normalised coordinates
    `grid_sample` uses, so the bound means the same thing at 256 and 512.
    """

    def __init__(self, in_channels, width=32, max_shift_px=2.0, size=256):
        super().__init__()
        self.max_shift_px = max_shift_px
        self.size = size
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width, 2, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, evidence, flow):
        """evidence: (B, C, H, W). flow: (B, H, W, 2). Returns (B, H, W, 2)."""
        # normalised coordinates span 2.0 across (size - 1) pixel steps
        scale = 2.0 * self.max_shift_px / max(1, self.size - 1)
        res = torch.tanh(self.net(evidence)) * scale
        return flow + res.permute(0, 2, 3, 1)
