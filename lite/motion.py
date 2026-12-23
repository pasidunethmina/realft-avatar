# coding: utf-8
"""
DenseMotion25D: FOMM's dense-motion idea on a 2D grid, with the 3D information
carried in the motion description instead of in a 3D feature volume.

Why this is the big saving (README section 2): LivePortrait's dense motion runs on a
32 x 16 x 64 x 64 volume, where the mask is a 7x7x7 Conv3d (140 GFLOPs) and the
hourglass uses 3x3x3 convolutions (191 GFLOPs). The same jobs on a 64x64 grid cost
~2 GFLOPs each: the 16 depth slices disappear and the kernels shrink from 343 to
49 and from 27 to 9 taps.

What keeps the 3D behaviour:
  * the keypoints are still LivePortrait's 3D ones (only their x, y drive the grid),
  * the local rotation/scale comes from the transmitted pose (`lite/kp.py`),
  * a depth-cue channel marks which keypoints are near and which are far.

Note on `align_corners`
-----------------------
FOMM and LivePortrait build their coordinate grid with the (n-1) normalisation,
which is the align_corners=True convention, but then call grid_sample with
align_corners=False -- a half-pixel scale mismatch their trained weights absorbed.
We train from scratch, so we keep the pair consistent (ALIGN_CORNERS=True); this is
what makes the identity-warp check in tools/check_geometry.py exact rather than
merely close.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import Hourglass, make_coordinate_grid, kp2gaussian
from .kp import depth_scale

ALIGN_CORNERS = True


class DenseMotion25D(nn.Module):
    def __init__(
        self,
        num_kp=21,
        feature_channel=128,
        compress=4,
        block_expansion=32,
        num_blocks=4,
        max_features=256,
        grid_size=64,
        kp_variance=0.01,
        residual_flow_scale=0.1,
    ):
        super().__init__()
        self.num_kp = num_kp
        self.grid_size = grid_size
        self.kp_variance = kp_variance
        self.residual_flow_scale = residual_flow_scale

        self.compress = nn.Conv2d(feature_channel, compress, kernel_size=1)
        self.norm = nn.BatchNorm2d(compress, affine=True)

        # per keypoint (+ background): compressed warped feature, motion heatmap, depth cue
        in_features = (num_kp + 1) * (compress + 2)
        self.hourglass = Hourglass(
            in_features=in_features,
            block_expansion=block_expansion,
            num_blocks=num_blocks,
            max_features=max_features,
        )

        self.mask = nn.Conv2d(self.hourglass.out_filters, num_kp + 1, kernel_size=7, padding=3)
        # small correction the keypoints alone cannot express (MobilePortrait, StreamFace)
        self.residual_flow = nn.Conv2d(self.hourglass.out_filters, 2, kernel_size=7, padding=3)
        # three occlusion maps: used at 64, 128 and 256 px by the generator
        self.occlusion = nn.Conv2d(self.hourglass.out_filters, 3, kernel_size=7, padding=3)

        # The coordinate grid never changes, so build it once per (device, dtype)
        # instead of three times per frame (once in create_sparse_motions, once in each
        # kp2gaussian). Deliberately NOT a registered buffer: it is rank 5, and
        # `.to(memory_format=channels_last)` rejects anything that is not rank 4.
        self._grid_cache = {}

        self._init_identity_start()

    def coordinate_grid(self, dtype, device):
        key = (str(device), dtype)
        if key not in self._grid_cache:
            g = make_coordinate_grid((self.grid_size, self.grid_size),
                                     dtype=dtype, device=device)
            self._grid_cache[key] = g.view(1, 1, self.grid_size, self.grid_size, 2)
        return self._grid_cache[key]

    def _init_identity_start(self):
        """Start as a pure keypoint warp: zero residual flow, occlusion near 1.

        Two reasons. Training: the model begins at the geometrically correct warp
        and learns only the correction, instead of having to undo random flow and
        random masking of its own features. Testing: it makes the identity-warp
        check in tools/check_geometry.py exact for an untrained model, so the
        geometry can be verified independently of training.
        """
        nn.init.zeros_(self.residual_flow.weight)
        nn.init.zeros_(self.residual_flow.bias)
        nn.init.constant_(self.occlusion.bias, 2.0)  # sigmoid(2) ~ 0.88

    def create_sparse_motions(self, bs, xy_s, xy_d, A, dtype, device, identity=None):
        """(B, K+1, H, W, 2) candidate warps: identity for background, one per keypoint.

        For keypoint k: grid -> (grid - x_d_k) @ A + x_s_k, i.e. undo the driving
        position, apply the pose-derived local rotation/scale, land on the source
        position. Row-vector convention, see lite/kp.py.
        """
        h = w = self.grid_size
        if identity is None:
            identity = self.coordinate_grid(dtype, device)

        offset = identity - xy_d.view(bs, self.num_kp, 1, 1, 2)  # (B, K, h, w, 2)
        # (B, K, h, w, 1, 2) @ (B, 1, 1, 1, 2, 2) -> rotated/scaled offset
        offset = torch.matmul(offset.unsqueeze(-2), A.view(bs, 1, 1, 1, 2, 2)).squeeze(-2)
        driving_to_source = offset + xy_s.view(bs, self.num_kp, 1, 1, 2)

        identity = identity.expand(bs, 1, h, w, 2)
        return torch.cat([identity, driving_to_source], dim=1)  # (B, K+1, h, w, 2)

    def create_deformed_feature(self, feature, sparse_motions):
        """Warp the compressed source feature by every candidate motion."""
        bs, c, h, w = feature.shape
        k = self.num_kp + 1
        rep = feature.unsqueeze(1).expand(bs, k, c, h, w).reshape(bs * k, c, h, w)
        grid = sparse_motions.reshape(bs * k, h, w, 2)
        out = F.grid_sample(rep, grid, align_corners=ALIGN_CORNERS, padding_mode="border")
        return out.view(bs, k, c, h, w)

    def encode_reference(self, feature, xy_s, z_s):
        """Everything that depends only on the reference portrait. Call once per call.

        In a video call the reference is fixed for the whole call, so compressing f64,
        building the source heatmaps and normalising the source depth every frame is
        pure waste -- and on this model waste means kernel launches, which is what the
        frame time is actually made of.

        NOT for training: there the source changes every sample, and these tensors must
        stay attached to the graph so gradients reach the source encoder and the
        compression layer. `forward` recomputes them when no reference is passed.
        """
        f_c = F.relu(self.norm(self.compress(feature)))
        grid = self.coordinate_grid(f_c.dtype, f_c.device)
        size = (self.grid_size, self.grid_size)
        return {
            "f_c": f_c,
            "grid": grid,
            "g_s": kp2gaussian(xy_s, size, self.kp_variance, grid=grid),
            "z_s_n": depth_scale(z_s).view(xy_s.shape[0], self.num_kp, 1, 1),
            "xy_s": xy_s,
        }

    def create_cue_representations(self, xy_d, z_d, g_s, z_s_n, grid):
        """Motion heatmap and depth cue, (B, K+1, 1, h, w) each.

        heat  = g_d - g_s            where the keypoint moved from and to
        depth = g_d*z_d - g_s*z_s    which keypoints are near / far (StreamFace 2.5D)
        """
        bs = xy_d.shape[0]
        size = (self.grid_size, self.grid_size)
        g_d = kp2gaussian(xy_d, size, self.kp_variance, grid=grid)
        heat = g_d - g_s

        zd = depth_scale(z_d).view(bs, self.num_kp, 1, 1)
        depth = g_d * zd - g_s * z_s_n

        zeros = torch.zeros(bs, 1, *size, dtype=heat.dtype, device=heat.device)
        heat = torch.cat([zeros, heat], dim=1).unsqueeze(2)
        depth = torch.cat([zeros, depth], dim=1).unsqueeze(2)
        return heat, depth

    def forward(self, feature, xy_s, xy_d, z_s, z_d, A, ref=None):
        """feature: (B, C, 64, 64) source feature; keypoints as from lite/kp.py.

        `ref` is an optional reference cache from `encode_reference`, for inference.
        Without it everything is recomputed, which is what training needs.

        returns dict with
          deformation : (B, 64, 64, 2) flow for grid_sample
          occlusion   : list of 3 maps, (B, 1, 64/128/256, 64/128/256)
          mask        : (B, K+1, 64, 64) part assignment, for inspection/ablation
        """
        bs = xy_d.shape[0]
        if ref is None:
            ref = self.encode_reference(feature, xy_s, z_s)
        f = ref["f_c"]

        sparse_motion = self.create_sparse_motions(bs, ref["xy_s"], xy_d, A,
                                                   f.dtype, f.device,
                                                   identity=ref["grid"])
        deformed = self.create_deformed_feature(f, sparse_motion)          # (B,K+1,c,h,w)
        heat, depth = self.create_cue_representations(
            xy_d, z_d, ref["g_s"], ref["z_s_n"], ref["grid"])              # (B,K+1,1,h,w)

        x = torch.cat([heat, depth, deformed], dim=2)                       # (B,K+1,c+2,h,w)
        x = x.view(bs, -1, self.grid_size, self.grid_size)
        prediction = self.hourglass(x)

        mask = F.softmax(self.mask(prediction), dim=1)                      # (B,K+1,h,w)
        deformation = (sparse_motion.permute(0, 1, 4, 2, 3) * mask.unsqueeze(2)).sum(dim=1)
        deformation = deformation.permute(0, 2, 3, 1)                       # (B,h,w,2)

        res = torch.tanh(self.residual_flow(prediction)) * self.residual_flow_scale
        deformation = deformation + res.permute(0, 2, 3, 1)

        # one map per generator scale; upsampled with align_corners=True to stay
        # registered with the flow, which uses the same corner-anchored convention
        occ = torch.sigmoid(self.occlusion(prediction))                     # (B,3,h,w)
        occlusion = [
            occ[:, 0:1],
            F.interpolate(occ[:, 1:2], scale_factor=2, mode="bilinear", align_corners=True),
            F.interpolate(occ[:, 2:3], scale_factor=4, mode="bilinear", align_corners=True),
        ]

        return {"deformation": deformation, "occlusion": occlusion, "mask": mask}
