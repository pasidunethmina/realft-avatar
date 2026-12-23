# coding: utf-8
"""
Geometry checks for the lightweight receiver -- no training, no data needed.

These verify the parts that must be exactly right, independently of any learned
weights:

  1. identical keypoints give an identity warp (to float precision)
  2. shifted keypoints shift the sampling by exactly that amount
  3. the pose-derived local affine map agrees with LivePortrait's own keypoint
     equations, using LivePortrait's rotation matrices
  4. an identity warp through the generator's resampling reproduces the source
  5. forward pass shapes at 256 px and with the optional 512 head

Run:  ./lite-venv/bin/python "Lightweight model/tools/check_geometry.py"
"""

import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from lite.blocks import make_coordinate_grid                      # noqa: E402
from lite.generator import warp_with                              # noqa: E402
from lite.kp import local_affine_2x2                              # noqa: E402
from lite.model import LiteRenderer, count_parameters             # noqa: E402

# LivePortrait's own rotation matrix, so check 3 compares against the real system
LP_ROOT = "/home/pasindu/LivePortrait-encodec"
if os.path.isdir(LP_ROOT):
    sys.path.insert(0, LP_ROOT)
    from src.utils.camera import get_rotation_matrix               # noqa: E402
else:  # pragma: no cover
    get_rotation_matrix = None

PASS, FAIL = "PASS", "FAIL"
results = []


def report(name, ok, detail):
    results.append((name, ok))
    print(f"[{PASS if ok else FAIL}] {name}: {detail}")


def rand_kp(bs=2, k=21, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(bs, k, 3, generator=g) * 1.6 - 0.8)


def identity_pose(bs=2):
    R = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1)
    s = torch.ones(bs, 1)
    return R, s


# ---------------------------------------------------------------------------
# 1. identity warp
# ---------------------------------------------------------------------------
def check_identity_warp():
    torch.manual_seed(0)
    bs, grid = 2, 64
    model = LiteRenderer(width=16).eval()
    x = rand_kp(bs)
    R, s = identity_pose(bs)

    with torch.no_grad():
        feat = torch.randn(bs, model.width * 4, grid, grid)
        from lite.kp import split_kp
        xy_s, xy_d, z_s, z_d = split_kp(x, x)
        A = local_affine_2x2(R, R, s, s)
        out = model.dense_motion(feat, xy_s, xy_d, z_s, z_d, A)

    ident = make_coordinate_grid((grid, grid)).unsqueeze(0).expand(bs, grid, grid, 2)
    err = (out["deformation"] - ident).abs().max().item()
    report("identity keypoints -> identity warp", err < 1e-5, f"max |flow - grid| = {err:.2e}")


# ---------------------------------------------------------------------------
# 2. shifted keypoints shift the sampling
# ---------------------------------------------------------------------------
def check_shift():
    torch.manual_seed(0)
    bs, grid = 2, 64
    model = LiteRenderer(width=16).eval()
    x_d = rand_kp(bs)
    shift = torch.tensor([0.25, -0.125])
    x_s = x_d.clone()
    x_s[..., 0] += shift[0]
    x_s[..., 1] += shift[1]
    R, s = identity_pose(bs)

    with torch.no_grad():
        feat = torch.randn(bs, model.width * 4, grid, grid)
        from lite.kp import split_kp
        xy_s, xy_d, z_s, z_d = split_kp(x_s, x_d)
        A = local_affine_2x2(R, R, s, s)
        out = model.dense_motion(feat, xy_s, xy_d, z_s, z_d, A)

    ident = make_coordinate_grid((grid, grid)).unsqueeze(0).expand(bs, grid, grid, 2)
    # every keypoint candidate is grid+shift; the background candidate is grid.
    # The softmax mask mixes them, so the flow must lie between the two and be
    # a pure translation wherever the mask is saturated. Check the achievable
    # bound instead of asserting the mask: max deviation cannot exceed |shift|.
    delta = out["deformation"] - ident
    within = ((delta[..., 0].abs() <= abs(shift[0].item()) + 1e-5).all()
              and (delta[..., 1].abs() <= abs(shift[1].item()) + 1e-5).all())
    same_sign = (delta[..., 0].min() >= -1e-5) and (delta[..., 1].max() <= 1e-5)
    report("shifted keypoints shift the flow", bool(within and same_sign),
           f"flow offset within [0, shift]; mean = "
           f"({delta[..., 0].mean():+.4f}, {delta[..., 1].mean():+.4f}) vs shift "
           f"({shift[0]:+.4f}, {shift[1]:+.4f})")

    # With the background candidate removed from the mix the warp must be exact.
    # Emulate that by forcing all mask weight onto keypoint candidates.
    with torch.no_grad():
        sparse = model.dense_motion.create_sparse_motions(
            bs, xy_s, xy_d, A, torch.float32, torch.device("cpu"))
    kp_only = sparse[:, 1:]  # drop identity/background candidate
    err = (kp_only - (ident.unsqueeze(1) + shift.view(1, 1, 1, 1, 2))).abs().max().item()
    report("keypoint warp candidates are exact translations", err < 1e-5,
           f"max error = {err:.2e}")


# ---------------------------------------------------------------------------
# 3. pose-derived local affine map
# ---------------------------------------------------------------------------
def check_local_affine():
    if get_rotation_matrix is None:
        report("local affine vs LivePortrait equations", False, "LivePortrait repo not found")
        return
    torch.manual_seed(0)
    bs = 4
    deg = lambda v: torch.tensor(v, dtype=torch.float32).view(bs, 1)
    R_s = get_rotation_matrix(deg([5., -12., 0., 30.]), deg([10., 3., -25., 0.]), deg([0., 7., 4., -8.]))
    R_d = get_rotation_matrix(deg([-3., 20., 1., 15.]), deg([8., -6., 12., 5.]), deg([2., -4., 0., 9.]))
    s_s = torch.tensor([1.0, 0.8, 1.3, 0.95]).view(bs, 1)
    s_d = torch.tensor([1.1, 1.0, 0.7, 1.2]).view(bs, 1)

    # LivePortrait maps a canonical offset d_c into source / driving space as
    #   d_s = s_s * (d_c @ R_s)      d_d = s_d * (d_c @ R_d)
    # (transform_keypoint: kp @ rot_mat * scale; `exp` and `t` are translations
    # and so do not enter the linear part.)
    d_c = torch.randn(bs, 64, 3)
    d_s = s_s.unsqueeze(1) * torch.bmm(d_c, R_s)
    d_d = s_d.unsqueeze(1) * torch.bmm(d_c, R_d)

    # full 3x3 claim: d_s = d_d @ A, A = (s_s/s_d) R_d^T R_s
    A3 = (s_s / s_d).view(bs, 1, 1) * (R_d.transpose(1, 2) @ R_s)
    err3 = (torch.bmm(d_d, A3) - d_s).abs().max().item()
    report("3x3 pose map reproduces LivePortrait offsets", err3 < 1e-4,
           f"max error = {err3:.2e}")

    # 2x2 block: the xy -> xy part, which is what the 2D grid warps. Exact for
    # driving offsets that lie in the image plane (d_d z-component zero).
    A2 = local_affine_2x2(R_s, R_d, s_s, s_d)
    d_d_plane = d_d.clone()
    d_d_plane[..., 2] = 0.0
    lhs = torch.bmm(d_d_plane[..., :2], A2)
    rhs = torch.bmm(d_d_plane, A3)[..., :2]
    err2 = (lhs - rhs).abs().max().item()
    report("2x2 block is the in-plane part of the 3x3 map", err2 < 1e-5,
           f"max error = {err2:.2e}")

    # sanity: equal pose and scale must give the identity map
    I = local_affine_2x2(R_s, R_s, s_s, s_s)
    erri = (I - torch.eye(2).expand(bs, 2, 2)).abs().max().item()
    report("equal pose/scale -> identity affine", erri < 1e-5, f"max error = {erri:.2e}")

    # sanity: a pure roll of theta must give the 2D rotation by theta
    z = torch.zeros(1, 1)
    th = 20.0
    R_roll = get_rotation_matrix(z, z, torch.tensor([[th]]))
    A_roll = local_affine_2x2(R_roll, torch.eye(3).unsqueeze(0), torch.ones(1, 1), torch.ones(1, 1))
    c, s_ = torch.cos(torch.tensor(th * torch.pi / 180)), torch.sin(torch.tensor(th * torch.pi / 180))
    expect = torch.tensor([[[c, s_], [-s_, c]]])
    err_roll = min((A_roll - expect).abs().max().item(),
                   (A_roll - expect.transpose(1, 2)).abs().max().item())
    report("pure roll -> 2D rotation of the same angle", err_roll < 1e-4,
           f"max error = {err_roll:.2e} for {th} deg")


# ---------------------------------------------------------------------------
# 4. identity warp through the generator's resampler
# ---------------------------------------------------------------------------
def check_resample_identity():
    torch.manual_seed(0)
    img = torch.rand(1, 3, 256, 256)
    for size in (64, 128, 256):
        grid = make_coordinate_grid((size, size)).unsqueeze(0)
        out = warp_with(img, grid)
        err = (out - img).abs().max().item()
        # At 256 the flow is used as built, so only grid_sample's own rounding
        # applies. At 64 and 128 the flow is first upsampled to 256; bilinear
        # interpolation of a linear ramp is exact in exact arithmetic, so what is
        # left is float32 accumulation -- a few 1e-5, i.e. well under one 1/255
        # pixel level. A convention error would show up here as ~1e-1 (it did).
        ok = err < (1e-5 if size == 256 else 1e-4)
        report(f"identity resample at {size}px reproduces the source", ok,
               f"max |out - in| = {err:.2e}")


# ---------------------------------------------------------------------------
# 5. forward shapes
# ---------------------------------------------------------------------------
def check_warp_direction():
    """A known flow must move real pixels by the right amount AND the right way.

    grid_sample is a BACKWARD warp: out[p] = src[flow[p]]. So adding +s to the flow
    makes the output read further to the right in the source, which moves image
    content to the LEFT by s. A sign flip here would be invisible in the identity
    tests above but would mirror all motion in the finished renderer, so it is
    checked explicitly on a sharp edge.
    """
    size = 256
    img = torch.zeros(1, 1, size, size)
    img[..., size // 2:] = 1.0            # edge between column 127 and 128

    shift_norm = 0.25
    px = shift_norm * (size - 1) / 2.0    # align_corners=True: x=-1 at col 0, +1 at col W-1
    grid = make_coordinate_grid((size, size)).unsqueeze(0).clone()
    grid[..., 0] += shift_norm

    out = warp_with(img, grid)
    row = out[0, 0, size // 2]
    edge = int(torch.argmax((row > 0.5).float()).item())
    expected = size // 2 - px

    ok = abs(edge - expected) <= 1.0
    report("known flow moves pixels by the right amount and direction", ok,
           f"+{shift_norm} flow = {px:.1f} px; edge moved {size//2} -> {edge} "
           f"(expected {expected:.1f}), i.e. content shifted left")

    # and the opposite sign must move it the other way
    grid2 = make_coordinate_grid((size, size)).unsqueeze(0).clone()
    grid2[..., 0] -= shift_norm
    row2 = warp_with(img, grid2)[0, 0, size // 2]
    edge2 = int(torch.argmax((row2 > 0.5).float()).item())
    report("negative flow moves pixels the other way", abs(edge2 - (size // 2 + px)) <= 1.0,
           f"edge moved {size//2} -> {edge2} (expected {size//2 + px:.1f})")

    # vertical axis, to catch an x/y swap
    img_v = torch.zeros(1, 1, size, size)
    img_v[..., size // 2:, :] = 1.0       # horizontal edge
    grid3 = make_coordinate_grid((size, size)).unsqueeze(0).clone()
    grid3[..., 1] += shift_norm
    col = warp_with(img_v, grid3)[0, 0, :, size // 2]
    edge3 = int(torch.argmax((col > 0.5).float()).item())
    report("y component moves pixels vertically (no x/y swap)",
           abs(edge3 - (size // 2 - px)) <= 1.0,
           f"edge moved {size//2} -> {edge3} (expected {size//2 - px:.1f})")


def check_forward():
    torch.manual_seed(0)
    bs = 2
    for width, upscale, out_size in ((16, 1, 256), (32, 1, 256), (32, 2, 512)):
        model = LiteRenderer(width=width, upscale=upscale).eval()
        src = torch.rand(bs, 3, 256, 256)
        x_s, x_d = rand_kp(bs, seed=1), rand_kp(bs, seed=2)
        R, s = identity_pose(bs)
        with torch.no_grad():
            pyr = model.encode_source(src)
            frame, aux = model(pyr, x_s, x_d, R, R, s, s, return_aux=True)
        trainable, total = count_parameters(model)
        ok = (tuple(frame.shape) == (bs, 3, out_size, out_size)
              and torch.isfinite(frame).all()
              and float(frame.min()) >= 0.0 and float(frame.max()) <= 1.0
              and tuple(aux["mask"].shape) == (bs, 22, 64, 64))
        report(f"forward width={width} upscale={upscale}", bool(ok),
               f"out {tuple(frame.shape)}, range [{frame.min():.3f}, {frame.max():.3f}], "
               f"params {total/1e6:.2f} M")


# ---------------------------------------------------------------------------
# 6. mask is a valid partition
# ---------------------------------------------------------------------------
def check_mask_partition():
    torch.manual_seed(0)
    bs = 2
    model = LiteRenderer(width=16).eval()
    src = torch.rand(bs, 3, 256, 256)
    with torch.no_grad():
        pyr = model.encode_source(src)
        R, s = identity_pose(bs)
        _, aux = model(pyr, rand_kp(bs, seed=1), rand_kp(bs, seed=2), R, R, s, s, return_aux=True)
    sums = aux["mask"].sum(dim=1)
    err = (sums - 1.0).abs().max().item()
    report("part mask sums to 1 over 22 parts", err < 1e-5, f"max |sum - 1| = {err:.2e}")


def check_gradients():
    """Every parameter must receive a gradient (no dead branches)."""
    torch.manual_seed(0)
    model = LiteRenderer(width=16).train()
    src = torch.rand(1, 3, 256, 256)
    R, s = identity_pose(1)
    pyr = model.source_encoder(src)
    frame = model(pyr, rand_kp(1, seed=1), rand_kp(1, seed=2), R, R, s, s)
    frame.mean().backward()
    missing = [n for n, p in model.named_parameters()
               if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    # residual_flow is zero-initialised but must still get a gradient
    report("all parameters receive finite gradients", not missing,
           "all reached" if not missing else f"missing/non-finite: {missing[:6]}")


if __name__ == "__main__":
    print("=" * 72)
    print("Geometry and sanity checks for the lightweight receiver")
    print("=" * 72)
    check_identity_warp()
    check_shift()
    check_local_affine()
    check_resample_identity()
    check_warp_direction()
    check_forward()
    check_mask_partition()
    check_gradients()
    print("-" * 72)
    n_ok = sum(1 for _, ok in results if ok)
    print(f"{n_ok}/{len(results)} checks passed")
    sys.exit(0 if n_ok == len(results) else 1)
