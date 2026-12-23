# coding: utf-8
"""
Receiver-side keypoint composition, device-native and CUDA-graph safe.

Why this exists. `tools/bench_receiver.py` showed the composition costing 1.2-1.5 ms per
frame -- about a quarter of the whole receiver -- for what is arithmetically a few 3x3
matrices plus one small MLP. It also blocked CUDA-graph capture outright:

    RuntimeError: Cannot copy between CPU and CUDA tensors during CUDA graph capture

Both come from `src/utils/camera.py:get_rotation_matrix`, which every frame

  * allocates `torch.ones([bs,1])` and `torch.zeros([bs,1])` on the CPU and copies them to
    the device (the illegal copy, and a synchronisation),
  * builds three 3x3 matrices by concatenating 27 small tensors,
  * multiplies them together and transposes.

`rotation_matrix` below writes the product Rz @ Ry @ Rx in closed form instead, so it is
one stack of nine terms with no host allocation and no matmul. It returns exactly what
LivePortrait returns, transpose included -- verified to float precision in
`tools/check_geometry.py`, because every trained weight and the entire codec depend on
that convention.

This module changes performance only. It is not a new formulation of the motion model.
"""

import numpy as np
import torch

PI = np.pi


def rotation_matrix(pitch, yaw, roll):
    """Degrees -> (B, 3, 3), identical to LivePortrait's `get_rotation_matrix`.

    LivePortrait composes rot = Rz @ Ry @ Rx and returns rot.permute(0, 2, 1), i.e. the
    transpose, which is why keypoints are applied as the row-vector product `x_c @ R`.
    Writing out that transposed product:

        R[0] = [ cz*cy,              sz*cy,              -sy    ]
        R[1] = [ cz*sy*sx - sz*cx,   sz*sy*sx + cz*cx,   cy*sx  ]
        R[2] = [ cz*sy*cx + sz*sx,   sz*sy*cx - cz*sx,   cy*cx  ]

    with x = pitch, y = yaw, z = roll in radians.
    """
    if pitch.ndim == 1:
        pitch = pitch.unsqueeze(1)
    if yaw.ndim == 1:
        yaw = yaw.unsqueeze(1)
    if roll.ndim == 1:
        roll = roll.unsqueeze(1)

    x = pitch.reshape(-1) / 180.0 * PI
    y = yaw.reshape(-1) / 180.0 * PI
    z = roll.reshape(-1) / 180.0 * PI

    cx, sx = torch.cos(x), torch.sin(x)
    cy, sy = torch.cos(y), torch.sin(y)
    cz, sz = torch.cos(z), torch.sin(z)

    r = torch.stack([
        cz * cy,                sz * cy,                -sy,
        cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx,
        cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx,
    ], dim=-1)
    return r.view(-1, 3, 3)


def transform_keypoint(x_c, R, exp, scale, t):
    """LivePortrait Eqn 2: s * (x_c @ R + exp) + t, with only tx, ty applied.

    x_c, exp: (B, K, 3); R: (B, 3, 3); scale: (B, 1); t: (B, 3)
    """
    kp = x_c @ R + exp
    kp = kp * scale[..., None]
    return torch.cat([kp[:, :, 0:2] + t[:, None, 0:2], kp[:, :, 2:3]], dim=2)


def compose_driving(x_c_s, R_s, exp_s, scale_s, t_s, ref, pose, t, exp):
    """One packet -> driving keypoints, as `AvatarRenderer.render` composes them.

    Relative motion against the stream's reference packet `ref`; no host allocation, so
    the whole thing is safe inside a captured CUDA graph.

    pose: (B, 4) = pitch, yaw, roll, scale   (as transmitted)
    t:    (B, 3)      exp: (B, K, 3)
    ref:  dict of R, exp, scale, t for the reference packet
    returns x_d, R_new, scale_new
    """
    pitch, yaw, roll, scale = pose[:, 0:1], pose[:, 1:2], pose[:, 2:3], pose[:, 3:4]
    R_d = rotation_matrix(pitch, yaw, roll)

    R_new = (R_d @ ref["R"].transpose(1, 2)) @ R_s
    delta_new = exp_s + (exp - ref["exp"])
    scale_new = scale_s * (scale / ref["scale"])
    t_new = t_s + (t - ref["t"])          # t_z is dropped by transform_keypoint

    x_d = transform_keypoint(x_c_s, R_new, delta_new, scale_new, t_new)
    return x_d, R_new, scale_new


def apply_stitching(stitcher, x_s, x_d):
    """LivePortrait's stitching network, graph-safe (no host allocation).

    Mirrors `LivePortraitWrapper.stitching`: the first 3K outputs are a keypoint delta and
    the last two are a global xy shift.
    """
    bs, k = x_d.shape[0], x_d.shape[1]
    feat = torch.cat([x_s.reshape(bs, -1), x_d.reshape(bs, -1)], dim=1)
    delta = stitcher(feat)
    out = x_d + delta[..., :3 * k].reshape(bs, k, 3)
    shift = delta[..., 3 * k:3 * k + 2].reshape(bs, 1, 2)
    return torch.cat([out[..., :2] + shift, out[..., 2:3]], dim=2)
