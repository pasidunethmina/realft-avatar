# coding: utf-8
"""
LiteRenderer: the drop-in replacement for LivePortrait's W + G.

It consumes exactly what LivePortrait's receiver already has after composing an
incoming packet -- the transformed keypoints x_s and x_d, the rotations R_s and R_d
and the scales -- so the sender, the 69-value payload (7.3 kbit/s at 7 bits) and the
whole codec/channel/lip-sync stack built on it stay untouched.

Usage in a call
---------------
    renderer = LiteRenderer(width=32)
    pyramid = renderer.encode_source(ref_image)        # once per call
    frame = renderer(pyramid, x_s, x_d, R_s, R_d, scale_s, scale_d)   # per frame

`x_s`/`x_d` are (B, 21, 3) and come straight from `transform_keypoint` and the
composition in `webrtc_conference/motion_codec.py`.
"""

import torch
from torch import nn

from .generator import GeneratorLite, SourceEncoder
from .kp import local_affine_2x2, split_kp
from .motion import DenseMotion25D


class LiteRenderer(nn.Module):
    def __init__(
        self,
        width=32,
        num_kp=21,
        compress=4,
        motion_block_expansion=32,
        motion_num_blocks=4,
        motion_max_features=256,
        num_bottleneck=2,
        upscale=1,
        grid_size=64,
    ):
        super().__init__()
        self.num_kp = num_kp
        self.width = width
        self.upscale = upscale

        self.source_encoder = SourceEncoder(width=width)
        self.dense_motion = DenseMotion25D(
            num_kp=num_kp,
            feature_channel=width * 4,
            compress=compress,
            block_expansion=motion_block_expansion,
            num_blocks=motion_num_blocks,
            max_features=motion_max_features,
            grid_size=grid_size,
        )
        self.generator = GeneratorLite(
            width=width, num_bottleneck=num_bottleneck, upscale=upscale
        )

    # ---- once per call -------------------------------------------------------

    def encode_source(self, source_image):
        """source_image: (B, 3, 256, 256) in [0, 1]. Returns the feature pyramid.

        Differentiable on purpose: training has to reach the source encoder, which
        is where the detail in the warped pyramid comes from. At inference wrap the
        call in `torch.no_grad()` yourself -- a no_grad decorator here would silently
        cut the encoder out of the backward pass during training.
        """
        return self.source_encoder(source_image)

    def prepare_call(self, source_image, x_s):
        """Everything a call pays once: the feature pyramid AND the motion reference.

        Returns a dict to pass to `forward(..., ref=)`. Use this on the receiver; it
        removes the per-frame recomputation of constants (reference compression, source
        heatmaps, source depth, coordinate grid). Inference only -- see
        DenseMotion25D.encode_reference for why training must not use it.
        """
        pyramid = self.source_encoder(source_image)
        xy_s, _, z_s, _ = split_kp(x_s, x_s)
        return {"pyramid": pyramid,
                "motion": self.dense_motion.encode_reference(pyramid["f64"], xy_s, z_s)}

    # ---- every frame --------------------------------------------------------

    def forward(self, pyramid, x_s, x_d, R_s, R_d, scale_s, scale_d,
                return_aux=False, ref=None):
        xy_s, xy_d, z_s, z_d = split_kp(x_s, x_d)
        A = local_affine_2x2(R_s, R_d, scale_s, scale_d)

        motion = self.dense_motion(pyramid["f64"], xy_s, xy_d, z_s, z_d, A,
                                   ref=ref["motion"] if ref is not None else None)
        frame = self.generator(pyramid, motion["deformation"], motion["occlusion"])

        if return_aux:
            return frame, motion
        return frame

    def render(self, source_image, x_s, x_d, R_s, R_d, scale_s, scale_d, **kw):
        """Convenience path for training and tests: encodes the source every call.

        In a real call the pyramid is computed once by `encode_source` and reused for
        every frame; this path exists because a training pair has its own source
        image each time.
        """
        pyramid = self.encode_source(source_image)
        return self.forward(pyramid, x_s, x_d, R_s, R_d, scale_s, scale_d, **kw)


def count_parameters(model):
    """(trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return train, total


def build(width=32, upscale=1, **kw):
    return LiteRenderer(width=width, upscale=upscale, **kw)
