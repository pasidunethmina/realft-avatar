# coding: utf-8
"""LiteRenderer3D: a feed-forward student for the WHOLE of GAGAvatar.

The target, and why the architecture differs from v1
----------------------------------------------------
GAGAvatar builds ~180k Gaussians from one reference and rasterises them, then a
48.7 M StyleUNet turns the 32-channel splat into RGB. This student replaces both
stages with one network: reference image in once, FLAME-driven keypoints in per
frame, RGB out.

The requirement is **2x GAGAvatar's frame rate at robust quality**. Measured on a
Quadro RTX 5000, GAGAvatar is 64.87 ms/frame at 512 px, so the budget is 32 ms.
LiteRenderer v1's shape costs 3.76 ms there (512 px, graphed, fp16), which means
the budget allows roughly **8x more computation than v1 uses**. v1 was sized for a
4 GB laptop inside a full endpoint; sizing this student the same way would leave
most of the budget unspent, and quality is the hard part here, not speed.

So the capacity goes where the quality actually fails:

**Inpainting, not warping.** At +-45 degrees of yaw the reference image does not
contain the far cheek or ear. A warp cannot produce them; they have to be
invented. v1's decoder has two residual blocks at 64 px -- a receptive field of
roughly 36 px at output scale, which is far too small to synthesise the side of a
head. Measured consequence in v1: DISTS rises 174% once yaw leaves HDTF's range
(RESULTS.md 4c).

Three changes follow:

1. **A U-Net that reaches 16 px.** Global context is what inpainting needs, and
   low-resolution stages are cheap -- a 16x16 block costs 1/256 of a 256x256 one.
2. **Occlusion as a channel, not only a mask.** v1 multiplies warped features by
   the occlusion map, so a disoccluded region arrives as zeros and is
   indistinguishable from a genuinely dark one. Here the map is also concatenated,
   so the decoder is told WHERE it must invent rather than having to infer it.
3. **Warped skips are kept.** Copying detail from the reference is what made v1
   thin and sharp, and that still holds wherever the warp is valid.

What this student is not
------------------------
It has no geometry. It inherits pose behaviour from a 3D teacher rather than
possessing it, so it can be wrong in ways GAGAvatar cannot -- it can hallucinate a
plausible but incorrect profile. Viewpoint consistency has to be evaluated, not
assumed. It also inherits the teacher's ceiling: black backgrounds, a
FLAME-limited mouth interior and smeared shoulders past 45 degrees.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ResBlock2d, SameBlock2d, kp2gaussian
from .expression import EXPRESSION_SIZE, FACE_LANDMARKS
from .flow_refine import EdgeAwareUpsample, ResidualFlow
from .generator import warp_with
from .kp import local_affine_2x2, split_kp
from .motion import DenseMotion25D


class SourceEncoder3D(nn.Module):
    """Reference image -> feature pyramid. Runs ONCE per call.

    Its cost is amortised over the whole call, so it is the one place where depth
    is free. It goes down to 32 px because the decoder's lowest stages need
    reference features to skip from.
    """

    def __init__(self, width=48, image_channel=3, blocks=2):
        super().__init__()
        c256, c128, c64, c32 = width, width * 2, width * 4, width * 6
        self.first = SameBlock2d(image_channel, c256, kernel_size=7, padding=3)
        self.down1 = nn.Sequential(SameBlock2d(c256, c128),
                                   *[ResBlock2d(c128) for _ in range(blocks - 1)])
        self.down2 = nn.Sequential(SameBlock2d(c128, c64),
                                   *[ResBlock2d(c64) for _ in range(blocks)])
        self.down3 = nn.Sequential(SameBlock2d(c64, c32),
                                   *[ResBlock2d(c32) for _ in range(blocks)])

    def forward(self, source_image):
        f256 = self.first(source_image)
        f128 = self.down1(F.avg_pool2d(f256, 2))
        f64 = self.down2(F.avg_pool2d(f128, 2))
        f32 = self.down3(F.avg_pool2d(f64, 2))
        return {"f256": f256, "f128": f128, "f64": f64, "f32": f32}


class FacialPatch(nn.Module):
    """Predict a local RGB-logit correction using continuous landmark positions."""

    def __init__(self, channels, landmark_count, size):
        super().__init__()
        self.size = size
        self.register_buffer("offsets", torch.arange(size), persistent=False)
        self.register_buffer("taper", torch.hann_window(size, periodic=False), persistent=False)
        self.layers = nn.Sequential(
            nn.Conv2d(channels + landmark_count, 16, 1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.SiLU(),
            nn.Conv2d(16, 3, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, logits, landmarks):
        batch, channels, _, width = features.shape
        out_height, out_width = logits.shape[-2:]
        normalized_x, normalized_y = landmarks.float().unbind(dim=-1)
        pixels = torch.stack(((normalized_x + 1) * ((out_width - 1) / 2),
                              (normalized_y + 1) * ((out_height - 1) / 2)), dim=-1)
        center = pixels.mean(dim=1)
        # Even origins align the decoded feature pixels with the 2× output.
        x0 = ((center[:, 0] - self.size / 2) / 2).round().long() * 2
        y0 = ((center[:, 1] - self.size / 2) / 2).round().long() * 2
        x = x0.clamp(0, out_width - self.size)[:, None] + self.offsets
        y = y0.clamp(0, out_height - self.size)[:, None] + self.offsets
        source_indices = ((y[:, ::2, None] // 2) * width + x[:, None, ::2] // 2)
        crop = features.flatten(2).gather(
            2, source_indices.reshape(batch, 1, -1).expand(-1, channels, -1))
        crop = F.interpolate(crop.reshape(batch, channels, self.size // 2, self.size // 2),
                             scale_factor=2, mode="bilinear", align_corners=False)

        dx = x[:, None, None, :] - pixels[:, :, None, None, 0]
        dy = y[:, None, :, None] - pixels[:, :, None, None, 1]
        heatmaps = torch.exp(-(dx.square() + dy.square()) / 50).to(crop.dtype)
        correction = self.layers(torch.cat([crop, heatmaps], dim=1))
        taper = self.taper[:, None] * self.taper[None, :]
        correction = (correction * taper).to(logits.dtype).flatten(2)
        target_indices = (y[:, :, None] * out_width + x[:, None, :]).reshape(batch, 1, -1)
        return logits.flatten(2).scatter_add(
            2, target_indices.expand(-1, 3, -1), correction).reshape_as(logits)


class Generator3D(nn.Module):
    """Warped pyramid + occlusion -> frame, with enough context to inpaint.

    Shape: warp at 64, encode down to 16 for context, decode back up to 256 and
    pixel-shuffle to the output resolution. Skips carry warped reference features
    at every scale, so detail is copied where the warp is valid and synthesised
    where it is not.
    """

    def __init__(self, width=48, upscale=2, ctx_blocks=4, dec_blocks=2,
                 expression_film=False, anatomical_heatmaps=False,
                 local_refine=False, reference_detail=False,
                 facial_patches=False, native_reference_detail=False, mouth_patch=False,
                 highres_landmarks=False, expression_reference_gate=False,
                 separate_face_features=False, mouth_features=False, direct_expression=False,
                 eyes_only=False, geometry_flow=False, personal_basis=False):
        super().__init__()
        c256, c128, c64, c32 = width, width * 2, width * 4, width * 6
        c16 = width * 8
        self.upscale = upscale
        self.film = None
        self.landmark_encoder = None
        if eyes_only and not direct_expression:
            raise ValueError("eyes_only requires direct_expression")
        self.eyes_only = eyes_only
        self.geometry_flow = None
        if geometry_flow:
            if not anatomical_heatmaps:
                raise ValueError("geometry_flow requires anatomical landmarks")
            # Regress one 2-D residual per projected eye or lip anchor.
            self.geometry_flow = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 32))
            self.zero_init(self.geometry_flow[-1])
        self.personal_basis = None
        if personal_basis:
            if not local_refine:
                raise ValueError("personal_basis requires local refinement")
            self.personal_basis = nn.ModuleDict({
                "reference": nn.Conv2d(c64, 16, 1),
                "motion": nn.Sequential(nn.Linear(52, 64, bias=False), nn.SiLU(),
                                        nn.Linear(64, 16, bias=False)),
                "decode": nn.Conv2d(16, c64, 1, bias=False),
            })
            self.zero_init(self.personal_basis["decode"])
        self.direct_expression = None
        if direct_expression:
            if not local_refine:
                raise ValueError("direct expression requires local refinement")
            # Reuse the eye and lip masks. Each region gets a separate feature offset.
            self.direct_expression = nn.Sequential(
                nn.Linear(14 if eyes_only else 52, 64, bias=False), nn.SiLU(),
                nn.Linear(64, (2 if eyes_only else 3) * c64, bias=False))
            self.zero_init(self.direct_expression[-1])
        self.face_refine = None
        self.detail_fusion = None
        if (facial_patches or mouth_patch or native_reference_detail) and upscale != 2:
            raise ValueError("v2.3 refinement requires 2× output")
        if (facial_patches or mouth_patch) and not anatomical_heatmaps:
            raise ValueError("facial patches require anatomical heatmaps")
        if facial_patches and mouth_patch:
            raise ValueError("choose either the mouth patch or all facial patches")
        self.mouth_patch = FacialPatch(c256, 8, 96) if mouth_patch else None
        self.facial_patches = nn.ModuleList(
            [FacialPatch(c256, 4, 64), FacialPatch(c256, 4, 64), FacialPatch(c256, 8, 96)]
        ) if facial_patches else None
        self.native_detail = nn.Conv2d(3, 3, 1, bias=False) if native_reference_detail else None
        if self.native_detail is not None:
            self.zero_init(self.native_detail)
        if local_refine and not anatomical_heatmaps:
            raise ValueError("local refinement requires anatomical heatmaps")
        if expression_film:
            self.film_channels = (c16, c32, c64)
            self.film = nn.Sequential(
                nn.Linear(EXPRESSION_SIZE, 96), nn.SiLU(),
                nn.Linear(96, 2 * sum(self.film_channels)))
            self.zero_init(self.film[-1])
        if anatomical_heatmaps:
            self.landmark_encoder = nn.Conv2d(len(FACE_LANDMARKS), c32, 1)
            self.zero_init(self.landmark_encoder)
        if local_refine:
            self.face_refine = nn.Sequential(
                nn.Conv2d(c64 + 3, 24, 1), nn.SiLU(),
                nn.Conv2d(24, 24, 3, padding=1, groups=24), nn.SiLU(),
                nn.Conv2d(24, c64, 1))
            self.zero_init(self.face_refine[-1])
        if reference_detail:
            self.detail_fusion = nn.Conv2d(3, c256, 1, bias=False)
            self.zero_init(self.detail_fusion)
            self.detail_confidence = nn.Conv2d(c256, 1, 1)

        # +1 channel at every warped scale: the occlusion map itself.
        self.in64 = SameBlock2d(c64 + 1, c64)

        # Context path. These are the cheap layers -- 32x32 and 16x16 -- and they
        # are what makes a disoccluded cheek reconstructible at all.
        self.enc32 = nn.Sequential(SameBlock2d(c64, c32),
                                   *[ResBlock2d(c32) for _ in range(2)])
        self.enc16 = nn.Sequential(SameBlock2d(c32, c16),
                                   *[ResBlock2d(c16) for _ in range(ctx_blocks)])

        self.dec32 = SameBlock2d(c16 + c32 + 1, c32)
        self.dec64 = SameBlock2d(c32 + c64 + 1, c64)
        self.bott = nn.Sequential(*[ResBlock2d(c64) for _ in range(dec_blocks)])

        self.up1 = SameBlock2d(c64 + c128 + 1, c128)
        self.highres_landmarks = None
        self.expression_reference_gate = None
        self.separate_face_features = None
        if mouth_features and separate_face_features:
            raise ValueError("Choose either mouth-only features or all facial features")
        self.active_face_branches = (2,) if mouth_features else (0, 1, 2)
        if (highres_landmarks or expression_reference_gate or separate_face_features or mouth_features) and not anatomical_heatmaps:
            raise ValueError("v3.4 expression options require anatomical heatmaps")
        if expression_reference_gate and not expression_film:
            raise ValueError("reference gating requires FLAME expression conditioning")
        if highres_landmarks:
            self.highres_landmarks = nn.Conv2d(16, c128, 1, bias=False)
            self.zero_init(self.highres_landmarks)
        if expression_reference_gate:
            self.expression_reference_gate = nn.Linear(EXPRESSION_SIZE, 3)
            self.zero_init(self.expression_reference_gate)
        if separate_face_features or mouth_features:
            self.separate_face_features = nn.ModuleList([
                nn.Sequential(nn.Conv2d(c128 + points, 12, 1), nn.SiLU(),
                              nn.Conv2d(12, 12, 3, padding=1, groups=12), nn.SiLU(),
                              nn.Conv2d(12, c128, 1, bias=False))
                for points in ((8,) if mouth_features else (4, 4, 8))
            ])
            for branch in self.separate_face_features:
                self.zero_init(branch[-1])
        self.up2 = SameBlock2d(c128 + c256 + 1, c256)
        self.refine = nn.Sequential(SameBlock2d(c256, c256),
                                    *[ResBlock2d(c256) for _ in range(dec_blocks - 1)])

        if upscale and upscale > 1:
            self.conv_img = nn.Sequential(
                nn.Conv2d(c256, 3 * (upscale ** 2), kernel_size=3, padding=1),
                nn.PixelShuffle(upscale_factor=upscale))
        else:
            self.conv_img = nn.Conv2d(c256, 3, kernel_size=3, padding=1)

    @staticmethod
    def _occ(occ, size):
        if occ.shape[-1] != size:
            occ = F.interpolate(occ, size=(size, size), mode="bilinear",
                                align_corners=True)
        return occ

    @staticmethod
    def zero_init(layer):
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    @staticmethod
    def apply_film(features, coefficients):
        scale, bias = coefficients.chunk(2, dim=1)
        return features * (1 + scale[:, :, None, None]) + bias[:, :, None, None]

    def forward(self, pyramid, deformation, occlusion, deformation_fine=None,
                expression=None, landmarks=None, blend=None):
        """`deformation_fine`, when given, is used for the 128 and 256 px warps.

        The coarse flow keeps the 64 px warp: that level feeds the context path,
        which synthesises rather than copies, and gains nothing from pixel
        accuracy. Detail is copied at 128 and 256, which is where placement to
        the pixel decides whether an eyelash lands on the eyelid.
        """
        film = None
        heatmaps = None
        if self.film is not None:
            if expression is None:
                raise ValueError("this checkpoint requires FLAME expression conditioning")
            film = self.film(expression).split([2 * c for c in self.film_channels], dim=1)
        if self.landmark_encoder is not None:
            if landmarks is None:
                raise ValueError("this checkpoint requires anatomical landmarks")
            heatmaps = kp2gaussian(landmarks[..., :2], (32, 32), kp_variance=0.008)
        fine = deformation if deformation_fine is None else deformation_fine
        if self.geometry_flow is not None:
            # Combine driving positions and the current backward warp at those positions.
            anchors = landmarks[:, :16, :2].float()
            source = F.grid_sample(fine.permute(0, 3, 1, 2).float(), anchors[:, None],
                                   align_corners=True, padding_mode="border")
            inputs = torch.cat((anchors.flatten(1), source.flatten(1)), dim=1)
            shifts = self.geometry_flow(inputs).reshape(len(anchors), 2, 16)
            # Interpolate bounded offsets with local Gaussian support. The coarse
            # context warp remains fixed. At 512 px the bound is four pixels.
            weights = kp2gaussian(anchors, (64, 64), kp_variance=.0025)
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
            offsets = torch.bmm(shifts.tanh(), weights.flatten(2)).reshape(-1, 2, 64, 64)
            delta = F.interpolate(offsets.float(), size=fine.shape[1:3], mode="bilinear",
                                  align_corners=True)
            fine = fine + delta.permute(0, 2, 3, 1) * (8 / 511)
        occ64, occ128, occ256 = occlusion
        occ32 = self._occ(occ64, 32)
        occ16 = self._occ(occ64, 16)

        w64 = warp_with(pyramid["f64"], deformation)
        x = self.in64(torch.cat([w64 * occ64, occ64], dim=1))

        s32 = warp_with(pyramid["f32"], deformation)
        e32 = self.enc32(F.avg_pool2d(x, 2))
        if heatmaps is not None:
            e32 = e32 + self.landmark_encoder(heatmaps.to(e32.dtype))
        e16 = self.enc16(F.avg_pool2d(e32, 2))
        if film is not None:
            e16 = self.apply_film(e16, film[0])

        y = F.interpolate(e16, scale_factor=2, mode="nearest")
        y = self.dec32(torch.cat([y, s32 * occ32, occ32], dim=1))
        if film is not None:
            y = self.apply_film(y, film[1])

        y = F.interpolate(y, scale_factor=2, mode="nearest")
        y = self.dec64(torch.cat([y, w64 * occ64, occ64], dim=1))
        y = self.bott(y)
        if film is not None:
            y = self.apply_film(y, film[2])
        if self.face_refine is not None:
            regions = torch.stack([part.amax(dim=1) for part in
                                   (heatmaps[:, :4], heatmaps[:, 4:8], heatmaps[:, 8:16])], dim=1)
            regions = F.interpolate(regions, size=y.shape[-2:], mode="bilinear",
                                    align_corners=True).to(y.dtype)
            if self.direct_expression is not None:
                if blend is None or blend.shape != (y.shape[0], 52):
                    raise ValueError("direct expression requires 52 ARKit channels per frame")
                # ARKit-52 begins with seven coefficients per eye.
                signals = blend[:, :14] if self.eyes_only else blend
                offsets = self.direct_expression(signals).reshape(y.shape[0], -1, y.shape[1])
                masks = regions[:, :offsets.shape[1]]
                correction = torch.bmm(offsets.transpose(1, 2), masks.flatten(2))
                y = y + correction.reshape_as(y)
            if self.personal_basis is not None:
                if blend is None or blend.shape != (y.shape[0], 52):
                    raise ValueError("personal_basis requires 52 ARKit channels per frame")
                basis = pyramid.get("personal_basis")
                if basis is None:
                    basis = self.personal_basis["reference"](pyramid["f64"])
                motion = self.personal_basis["motion"](blend)
                features = warp_with(basis, deformation) * motion[:, :, None, None]
                y = y + self.personal_basis["decode"](features) * regions.amax(dim=1, keepdim=True)
            y = y + self.face_refine(torch.cat([y, regions], dim=1)) * regions.amax(dim=1, keepdim=True)

        y = F.interpolate(y, scale_factor=2, mode="nearest")
        highres = None
        if self.highres_landmarks is not None or self.separate_face_features is not None:
            highres = kp2gaussian(landmarks[:, :16, :2].float(), (128, 128),
                                 kp_variance=.0016).to(y.dtype)

        gate = None
        if self.expression_reference_gate is not None:
            regions = torch.cat([part.amax(dim=1, keepdim=True)
                                 for part in heatmaps[:, :16].split((4, 4, 8), dim=1)], dim=1)
            gain = .5 * torch.tanh(self.expression_reference_gate(expression).float())
            # Blend each region separately. The signed gain starts at zero with
            # a usable derivative and allows the decoder to retain sharp detail.
            local_gain = (regions * gain[:, :, None, None]).sum(dim=1, keepdim=True)
            gate = 1 + local_gain.to(y.dtype) / regions.sum(dim=1, keepdim=True).clamp_min(1).to(y.dtype)

        def gated_visibility(visibility):
            if gate is None:
                return visibility
            return visibility * F.interpolate(gate, size=visibility.shape[-2:], mode="bilinear",
                                              align_corners=True)

        copy128 = gated_visibility(occ128)
        s128 = warp_with(pyramid["f128"], fine) * copy128
        y = self.up1(torch.cat([y, s128, occ128], dim=1))
        if self.highres_landmarks is not None:
            y = y + self.highres_landmarks(highres)
        if self.separate_face_features is not None:
            regions = highres.split((4, 4, 8), dim=1)
            correction = 0
            for branch, index in zip(self.separate_face_features, self.active_face_branches):
                if index is None:
                    continue
                points = regions[index]
                correction = correction + branch(torch.cat([y, points], dim=1)) * points.amax(1, keepdim=True)
            y = y + correction

        y = F.interpolate(y, scale_factor=2, mode="nearest")
        copy256 = gated_visibility(occ256)
        s256 = warp_with(pyramid["f256"], fine) * copy256
        y = self.up2(torch.cat([y, s256, occ256], dim=1))

        if self.detail_fusion is not None:
            detail = warp_with(pyramid["rgb_detail"], fine)
            confidence = torch.sigmoid(self.detail_confidence(y)) * copy256
            y = y + self.detail_fusion(detail) * confidence
        y = self.refine(y)
        logits = self.conv_img(y)
        if self.facial_patches is not None:
            for head, points in zip(self.facial_patches, landmarks[:, :16].split((4, 4, 8), dim=1)):
                logits = head(y, logits, points)
        if self.mouth_patch is not None:
            logits = self.mouth_patch(y, logits, landmarks[:, 8:16])
        if self.native_detail is not None:
            detail = warp_with(pyramid["native_rgb_detail"], fine)
            logits = logits + self.native_detail(detail) * self._occ(occ256, logits.shape[-1])
        return torch.sigmoid(logits)


# width, enc_blocks, ctx_blocks, dec_blocks, motion_block_expansion, motion_blocks
PRESETS = {
    # Roughly v1's cost, as the control: whatever the big models gain has to be
    # measured against this, not against v1 trained on different data.
    "s":  dict(width=32, enc_blocks=1, ctx_blocks=2, dec_blocks=1,
               motion_block_expansion=32, motion_num_blocks=4),
    "m":  dict(width=48, enc_blocks=2, ctx_blocks=4, dec_blocks=2,
               motion_block_expansion=48, motion_num_blocks=5),
    "l":  dict(width=64, enc_blocks=2, ctx_blocks=6, dec_blocks=2,
               motion_block_expansion=64, motion_num_blocks=5),
}


class LiteRenderer3D(nn.Module):
    """Reference + FLAME-driven keypoints -> frame.

        m = LiteRenderer3D(preset="m")
        call = m.prepare_call(ref_image, x_s)        # once
        frame = m(call["pyramid"], x_s, x_d, R_s, R_d, s_s, s_d, ref=call)
    """

    def __init__(self, preset="m", num_kp=21, upscale=2, grid_size=64,
                 flow_refine="none", max_shift_px=2.0, expression_film=False,
                 anatomical_heatmaps=False, local_refine=False, reference_detail=False,
                 facial_patches=False, native_reference_detail=False, mouth_patch=False,
                 highres_landmarks=False, expression_reference_gate=False,
                 separate_face_features=False, mouth_features=False, direct_expression=False,
                 eyes_only=False, geometry_flow=False, personal_basis=False, **over):
        """`flow_refine` chooses how the 64 px flow reaches the 256 px warp:

            none      bilinear, as before
            edge      a learned, bounded, edge-aware deviation (lite/flow_refine)
            residual  a bounded additive correction predicted at 256 px
            both      edge, then residual on top of it

        Both heads start at exactly the identity, so any of these is a strict
        superset of `none` at initialisation. See RESULTS.md 4e for why: the
        warp's correspondence is one to two pixels out, which is the flow grid's
        own spacing, and that is where the detail goes astray -- not in the
        generator, and not in the amount of detail produced.
        """
        super().__init__()
        cfg = dict(PRESETS[preset]) if preset in PRESETS else {}
        cfg.update(over)
        w = cfg.get("width", 48)
        self.preset, self.num_kp, self.upscale = preset, num_kp, upscale
        self.flow_refine = flow_refine

        self.source_encoder = SourceEncoder3D(
            width=w, blocks=cfg.get("enc_blocks", 2))
        self.dense_motion = DenseMotion25D(
            num_kp=num_kp, feature_channel=w * 4, compress=4,
            block_expansion=cfg.get("motion_block_expansion", 48),
            num_blocks=cfg.get("motion_num_blocks", 5),
            max_features=256, grid_size=grid_size)
        self.generator = Generator3D(
            width=w, upscale=upscale,
            ctx_blocks=cfg.get("ctx_blocks", 4),
            dec_blocks=cfg.get("dec_blocks", 2),
            expression_film=expression_film, anatomical_heatmaps=anatomical_heatmaps,
            local_refine=local_refine, reference_detail=reference_detail,
            facial_patches=facial_patches, native_reference_detail=native_reference_detail,
            mouth_patch=mouth_patch, highres_landmarks=highres_landmarks,
            expression_reference_gate=expression_reference_gate,
            separate_face_features=separate_face_features, mouth_features=mouth_features,
            direct_expression=direct_expression, eyes_only=eyes_only, geometry_flow=geometry_flow,
            personal_basis=personal_basis)

        # The refinement heads. Evidence for the edge-aware one is what the
        # motion module already produced at 64 px: the compressed reference
        # feature, the per-part assignment and the occlusion map. Nothing new is
        # computed at 64 px for it.
        self.fine_size = 256
        if flow_refine in ("edge", "both"):
            self.flow_up = EdgeAwareUpsample(
                in_channels=w * 4 + num_kp + 1 + 1,
                factor=self.fine_size // grid_size)
        if flow_refine in ("residual", "both"):
            # evidence at full resolution: the warped reference and occlusion
            self.flow_res = ResidualFlow(in_channels=w + 1, width=32,
                                         max_shift_px=max_shift_px,
                                         size=self.fine_size)

    def encode_source(self, source_image):
        detail = None
        if self.generator.native_detail is not None:
            if source_image.shape[-2:] != (512, 512):
                raise ValueError("native reference detail requires a 512×512 reference")
            downsampled = F.avg_pool2d(source_image, 2)
            detail = source_image - F.interpolate(
                downsampled, scale_factor=2, mode="bilinear", align_corners=False)
            source_image = downsampled
        pyramid = self.source_encoder(source_image)
        if detail is not None:
            pyramid["native_rgb_detail"] = detail
        if self.generator.detail_fusion is not None:
            pyramid["rgb_detail"] = source_image - F.avg_pool2d(
                source_image, 3, stride=1, padding=1, count_include_pad=False)
        return pyramid

    def prepare_call(self, source_image, x_s):
        pyramid = self.encode_source(source_image)
        if self.generator.personal_basis is not None:
            pyramid["personal_basis"] = self.generator.personal_basis["reference"](pyramid["f64"])
        xy_s, _, z_s, _ = split_kp(x_s, x_s)
        return {"pyramid": pyramid,
                "motion": self.dense_motion.encode_reference(pyramid["f64"], xy_s, z_s)}

    def forward(self, pyramid, x_s, x_d, R_s, R_d, scale_s, scale_d,
                return_aux=False, ref=None, expression=None, landmarks=None, blend=None):
        xy_s, xy_d, z_s, z_d = split_kp(x_s, x_d)
        A = local_affine_2x2(R_s, R_d, scale_s, scale_d)
        motion = self.dense_motion(pyramid["f64"], xy_s, xy_d, z_s, z_d, A,
                                   ref=ref["motion"] if ref is not None else None)
        fine = self.refine_flow(pyramid, motion)
        frame = self.generator(pyramid, motion["deformation"],
                               motion["occlusion"], deformation_fine=fine,
                               expression=expression, landmarks=landmarks, blend=blend)
        if return_aux:
            motion = dict(motion); motion["deformation_fine"] = fine
            return frame, motion
        return frame

    def refine_flow(self, pyramid, motion):
        """The 64 px flow, resampled to `fine_size` for the detail warps.

        Returns None when no head is configured, which makes the generator fall
        back to resampling the coarse flow itself -- identical to the behaviour
        before these heads existed.
        """
        if self.flow_refine == "none":
            return None
        flow = motion["deformation"]
        occ64 = motion["occlusion"][0]
        if self.flow_refine in ("edge", "both"):
            ev = torch.cat([pyramid["f64"], motion["mask"], occ64], dim=1)
            flow = self.flow_up(ev, flow, size=(self.fine_size, self.fine_size))
        else:
            flow = F.interpolate(
                flow.permute(0, 3, 1, 2),
                size=(self.fine_size, self.fine_size),
                mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        if self.flow_refine in ("residual", "both"):
            occ256 = self.generator._occ(motion["occlusion"][-1], self.fine_size)
            warped = warp_with(pyramid["f256"], flow)
            flow = self.flow_res(torch.cat([warped, occ256], dim=1), flow)
        return flow

    def optimize_context(self):
        """Prepare the context convolutions for FP16 autocast after loading weights."""
        if self.training:
            raise RuntimeError("Context optimization requires eval mode")
        generator = self.generator
        for stage in (generator.in64, generator.enc32, generator.enc16, generator.dec32,
                      generator.dec64, generator.bott, generator.face_refine):
            if stage is None:
                continue
            for block in stage.modules():
                if isinstance(block, SameBlock2d) and isinstance(block.norm, nn.BatchNorm2d):
                    block.conv = torch.nn.utils.fuse_conv_bn_eval(block.conv, block.norm)
                    block.norm = nn.Identity()
                if isinstance(block, nn.Conv2d):
                    block.to(dtype=torch.float16, memory_format=torch.channels_last)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def param_split(self):
        """Per-call cost vs per-frame cost. The source encoder runs once, so its
        parameters do not sit on the frame budget."""
        enc = sum(p.numel() for p in self.source_encoder.parameters())
        mot = sum(p.numel() for p in self.dense_motion.parameters())
        gen = sum(p.numel() for p in self.generator.parameters())
        # The refinement heads run per frame, so they belong in that column.
        # Summing only the three named modules silently under-reported the
        # total the moment a head was added, which is how a run can look
        # identical to its own baseline in the log while differing in fact.
        ref = sum(p.numel() for m in ("flow_up", "flow_res")
                  if hasattr(self, m)
                  for p in getattr(self, m).parameters())
        return {"source_encoder(once)": enc, "dense_motion": mot,
                "generator": gen, "flow_refine": ref,
                "per_frame": mot + gen + ref,
                "total": enc + mot + gen + ref}
