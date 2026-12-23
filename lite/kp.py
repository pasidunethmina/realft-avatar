# coding: utf-8
"""
Turning LivePortrait's keypoint state into the 2.5D motion description the
student consumes. No new bits: everything here is derived from what the sender
already transmits (69 values) plus the source portrait's own state.

Conventions
-----------
LivePortrait composes keypoints with a ROW-vector convention (see
`src/live_portrait_wrapper.py:transform_keypoint` and `webrtc_conference/motion_codec.py`):

    x = scale * (x_c @ R + exp) + t          # x_c, x: (B, K, 3), R: (B, 3, 3)

and `src/utils/camera.py:get_rotation_matrix` already returns the transposed
matrix, so `@ R` is the correct application. Coordinates are normalised to
roughly [-1, 1] with x along width and y along height, i.e. the same convention
`F.grid_sample` wants; z is depth.

Local affine map
----------------
A canonical offset d_c around a keypoint appears in source and driving space as

    d_s = s_s * d_c @ R_s        d_d = s_d * d_c @ R_d

(`exp` is a per-keypoint translation, so it does not enter the linear part.)
Eliminating d_c gives the driving -> source map in row-vector form

    d_s = d_d @ A,    A = (s_s / s_d) * R_d^T @ R_s

which is the transpose of the README's column-vector form (s_s/s_d) R_s^T R_d.
FOMM's "Jacobians" are exactly this map; here it costs no bits because the pose
is already in the payload. The 2D warp uses A's top-left 2x2 block.
"""

import torch


def local_affine_2x2(R_s, R_d, scale_s, scale_d):
    """Per-frame driving -> source linear map, 2D part, row-vector convention.

    R_s, R_d: (B, 3, 3); scale_s, scale_d: (B, 1) or (B,)
    returns:  (B, 2, 2), to be applied as `offset_row_vec @ A`
    """
    s_s = scale_s.reshape(-1, 1, 1)
    s_d = scale_d.reshape(-1, 1, 1)
    A = (s_s / s_d) * (R_d.transpose(1, 2) @ R_s)  # (B, 3, 3)
    return A[:, :2, :2].contiguous()


def split_kp(x_s, x_d):
    """(B, K, 3) keypoints -> 2D positions and depths.

    returns xy_s, xy_d: (B, K, 2);  z_s, z_d: (B, K)
    """
    return x_s[..., :2], x_d[..., :2], x_s[..., 2], x_d[..., 2]


def depth_scale(z, eps=1e-3):
    """Normalise a batch of keypoint depths to roughly [-1, 1] for use as a cue.

    LivePortrait's z is a small positive-ish number whose absolute value carries
    no useful signal for the renderer; what matters is which keypoints are nearer
    than the others. Centring per frame makes the cue invariant to the head's
    overall distance, which the scale already encodes.
    """
    z_centred = z - z.mean(dim=1, keepdim=True)
    denom = z_centred.abs().amax(dim=1, keepdim=True).clamp_min(eps)
    return z_centred / denom


def expand_affine_per_kp(A, num_kp):
    """(B, 2, 2) -> (B, K, 2, 2); the pose-derived map is shared by all keypoints.

    Kept as a separate step so a future per-keypoint variant (e.g. predicted
    local deformation) can drop in without touching the motion network.
    """
    return A.unsqueeze(1).expand(-1, num_kp, -1, -1)
