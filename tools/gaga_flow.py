# coding: utf-8
"""Pass 3 of the GAGAvatar data engine: TRUE correspondence from the teacher's
geometry.

Why
---
RESULTS.md 4e located the student's defect in the warp: it places high-frequency
detail 1-2 px wrong, and the warp stage alone scores 0.050 HF correlation
against 0.150 at the output. 4f then showed that giving the warp more freedom
(a learned flow-refinement head) does not help -- the head was active, saturated
and moved the flow 1.4 px median, and placement did not improve. It had capacity
and no signal.

The signal exists and we were throwing it away. GAGAvatar is a 3D model, so the
correspondence between two views is not something to infer from pixels: it is
geometry. Distilling only the teacher's output pixels discards the structure
that produced them.

How the correspondence is read out
----------------------------------
Without writing a rasteriser, and without guessing the target projection: paint
every Gaussian with its own 2D position in the SOURCE view, then render under
the TARGET camera. The splat's 32 channels are arbitrary, so the output image IS
the dense backward flow -- for each target pixel, where in the source it came
from -- alpha-composited exactly as the appearance is. A third channel carries
1.0, so the result can be divided by its own coverage, and that coverage is the
visibility mask: it says where a correspondence exists at all.

Every Gaussian, not only the 5023 FLAME vertices. Of GAGAvatar's 180,255
Gaussians the FLAME-attached ones average 0.0063 opacity against the planes'
0.0799: the appearance is almost entirely in the static plane Gaussians, and
painting only the vertices leaves the mask empty (measured: coverage 0.00).

Two things had to be established before any of this is worth storing.

1. The SOURCE projection, which is the one part derived by hand, from
   third_party/GAGAvatar/gagavatar/libs/utils_renderer.py:

       viewmatrix V: V[:3,:3]=R, V[3,:3]=t, then columns 0 and 1 negated
       p_view = p_homog @ V -> (-(R^T p + t)_0, -(R^T p + t)_1, (R^T p + t)_2)
       ndc    = focal * p_view_xy / p_view_z,  focal_x = focal_y = 12

   Note R^T, not R: `tools/gaga_keypoints.py` uses R when it poses the
   keypoints, which is a different convention. That matters here and does not
   there, since keypoints only have to be self-consistent.

2. How precise the readout actually is. Rendering positions painted in view X
   under view X itself must return the identity grid; anything else is the
   pipeline's own error, measured with no image involved. At full kernel size
   that error is 0.72 px median, 2.03 px p90 -- as large as the defect it would
   supervise, and useless. Splatting alpha-composites overlapping Gaussians, so
   each pixel reports a weighted average of positions smeared over the kernel.

   Shrinking the kernel for the position pass alone fixes it:

       scale  coverage  median  p90
        1.00     0.51    0.72   2.03
        0.60     0.48    0.42   1.03
        0.35     0.37    0.30   0.68     <- used here
        0.20     0.11    0.23   0.52
        0.10     0.03    0.18   0.37

   0.35 keeps 73% of the coverage at 0.30 px median, four to five times inside
   the error it has to teach. Below that, coverage collapses.

The source view is the REFERENCE PHOTOGRAPH, ref.jpg, whose camera is the
tracked `transform_matrix` -- its own head rotation included. The renders
discard that rotation in favour of the sampled `global_pose`, so the reference
is NOT a canonical frontal view: the same mesh point projects 5.4 px away from
where a canonical camera would put it, and warping by the correct camera scores
10% better. `tools/gaga_keypoints.py` assumes canonical (global_pose = 0) when
it writes `kp_source`, which is a separate inconsistency, recorded in
RESULTS.md and not touched here.

What is written
---------------
`flow_gt.npz` per identity, holding for every frame a fixed number of sampled
correspondences rather than a dense field: dense 256x256 fp16 would be 21 GB
across the set, and the disk has less. Sampling is uniform over the covered
region, both coordinates normalised to [-1, 1] so the pairs are
resolution-independent:

    tgt_xy (n_frames, n_samples, 2) fp16   where to read the predicted flow
    src_xy (n_frames, n_samples, 2) fp16   what it should say there

Runs in SemFace's Python 3.11 environment, which is where the rasterizer is
built. Reads that tree, writes only under --data.

    CUDA_VISIBLE_DEVICES=0 /mnt/pasindu_drive/semface/.venv-train/bin/python \
        tools/gaga_flow.py --data /mnt/pasindu_drive/gaga_data
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

SF = "/mnt/pasindu_drive/semface"
sys.path.insert(0, SF)
sys.path.insert(0, SF + "/third_party/diff-gaussian-rasterization-32d/build/"
                       "lib.linux-x86_64-cpython-311")
os.environ.setdefault("HF_HOME", "/mnt/pasindu_drive/semface_hf")

TRACKED = "/mnt/pasindu_drive/semface_data/refiner_tracked"
KERNEL_SCALE = 0.35      # measured trade-off above
COVER_MIN = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/pasindu_drive/gaga_data")
    ap.add_argument("--splits", default="train,holdout")
    ap.add_argument("--samples", type=int, default=2048,
                    help="correspondences kept per frame")
    ap.add_argument("--size", type=int, default=256,
                    help="resolution the correspondence is read out at")
    ap.add_argument("--kernel-scale", type=float, default=KERNEL_SCALE)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from semface.render.gagavatar import GAGAvatarRenderer, N_FLAME_VERTS

    r = GAGAvatarRenderer(device="cuda:0", fp16=True)
    r.load()
    dev = r.device
    cp = r.model.cam_params
    fx, fy = float(cp["focal_x"]), float(cp["focal_y"])
    S = args.size
    print(f"focal {fx}, readout {S} px, kernel x{args.kernel_scale}, "
          f"{args.samples} samples/frame")

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, S, device=dev),
                            torch.linspace(-1, 1, S, device=dev), indexing="ij")
    grid = torch.stack([xx, yy], -1).reshape(-1, 2)          # (S*S, 2)

    def project(pts, R, t):
        v = torch.einsum("bij,bnj->bni", R.transpose(1, 2), pts) + t[:, None, :]
        z = v[..., 2].clamp_min(1e-6)
        return torch.stack([fx * -v[..., 0] / z, fy * -v[..., 1] / z], -1)

    def render_positions(state, xyz, R, src_xy):
        """Paint src_xy on every Gaussian, render under R -> flow, coverage."""
        gs = dict(state["gs"])
        gs["xyz"] = xyz
        gs["scales"] = gs["scales"] * args.kernel_scale
        col = torch.zeros_like(gs["colors"]).expand(
            xyz.shape[0], -1, -1).clone()
        col[..., 0:2] = src_xy
        col[..., 2] = 1.0
        gs["colors"] = col
        for k in ("opacities", "rotations"):
            if gs[k].shape[0] != xyz.shape[0]:
                gs[k] = gs[k].expand(xyz.shape[0], -1, -1)
        gs["scales"] = gs["scales"].expand(xyz.shape[0], -1, -1)
        cam = state["base_transform"].to(dev).float().expand(xyz.shape[0], -1, -1).clone()
        cam[:, :3, :3] = R
        out = r._render_gaussian(gs_params=gs, cam_matrix=cam,
                                 cam_params=cp)["images"].detach()
        if out.shape[-1] != S:
            out = F.interpolate(out[:, :3], size=(S, S), mode="bilinear",
                                align_corners=True)
        cover = out[:, 2:3]
        return (out[:, 0:2] / cover.clamp_min(1e-4)), cover

    rng = np.random.default_rng(0)
    t0 = time.time()
    done = 0
    for split in args.splits.split(","):
        dirs = sorted(d for d in glob.glob(os.path.join(args.data, split, "*"))
                      if os.path.isfile(os.path.join(d, "params.npz")))
        print(f"\n=== {split}: {len(dirs)} identities ===", flush=True)
        for di, d in enumerate(dirs):
            outp = os.path.join(d, "flow_gt.npz")
            if os.path.isfile(outp) and not args.force:
                continue
            aid = os.path.basename(d)
            z = dict(np.load(os.path.join(d, "params.npz")))
            tracked = torch.load(f"{TRACKED}/{split}/{aid}.pt", map_location="cpu",
                                 weights_only=False)
            av = r.build_from_tracked(tracked)
            st = av.state
            shape = st["shape"].to(dev)
            t_cam = st["base_transform"].to(dev).float()[:, :3, 3]
            R_ref = torch.as_tensor(
                np.asarray(tracked["transform_matrix"])[None, :3, :3],
                device=dev).float()

            def verts(exp, jaw, eye):
                pose = torch.cat([torch.zeros_like(jaw), jaw], -1)
                return r.flame(shape_params=shape.expand(exp.shape[0], *shape.shape[1:]),
                               pose_params=pose, expression_params=exp,
                               eye_pose_params=eye).float()

            def world(pts):
                xyz = st["gs"]["xyz"].expand(pts.shape[0], -1, -1).clone()
                xyz[:, :N_FLAME_VERTS] = pts
                return xyz

            with torch.no_grad():
                # the reference: neutral FLAME under the photograph's own camera
                nz = lambda n: torch.zeros(1, n, device=dev)
                p_ref = verts(nz(z["expression"].shape[1]), nz(3), nz(6))
                src_xy = project(world(p_ref), R_ref, t_cam)      # (1, G, 2)

                n = len(z["expression"])
                T = lambda a, sl: torch.from_numpy(
                    np.asarray(a[sl], np.float32)).to(dev)
                tg = np.zeros((n, args.samples, 2), np.float16)
                sr = np.zeros((n, args.samples, 2), np.float16)
                nvalid = np.zeros(n, np.int32)
                for lo in range(0, n, args.batch):
                    sl = slice(lo, min(lo + args.batch, n))
                    m = sl.stop - sl.start
                    pts = verts(T(z["expression"], sl), T(z["jaw_pose"], sl),
                                T(z["eye_pose"], sl))
                    R = r._emoca_to_p3d(T(z["global_pose"], sl))[:, :3, :3].float()
                    flow, cover = render_positions(
                        st, world(pts), R, src_xy.expand(m, -1, -1))
                    fl = flow.permute(0, 2, 3, 1).reshape(m, -1, 2)
                    ok = (cover.reshape(m, -1) > COVER_MIN)
                    for j in range(m):
                        idx = ok[j].nonzero().flatten()
                        nvalid[lo + j] = int(idx.numel())
                        if idx.numel() == 0:
                            continue
                        pick = idx[torch.randint(idx.numel(), (args.samples,),
                                                 device=dev)]
                        tg[lo + j] = grid[pick].cpu().numpy().astype(np.float16)
                        sr[lo + j] = fl[j, pick].cpu().numpy().astype(np.float16)

            np.savez_compressed(outp, tgt_xy=tg, src_xy=sr,
                                n_valid=nvalid, size=np.int32(S),
                                kernel_scale=np.float32(args.kernel_scale))
            done += 1
            if done % 10 == 0 or di == 0:
                el = time.time() - t0
                print(f"  [{di+1}/{len(dirs)}] {aid[:12]}  "
                      f"cover {nvalid.mean()/(S*S):.2f}  "
                      f"{el/max(done,1):.1f}s/identity  "
                      f"eta {(len(dirs)-di-1)*el/max(done,1)/60:.0f} min", flush=True)
    print(f"\ndone, {done} identities in {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
