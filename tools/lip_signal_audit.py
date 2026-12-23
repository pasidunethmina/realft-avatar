"""Does a keypoint set carry the lip motion the warp needs to transport?

Motivation. Four lip-sync fine-tunes (RESULTS.md 4o-4r) all improved mouth-opening
MAE slightly and made whole-face DISTS/LPIPS worse. They all changed the generator.
This asks the prior question: does the lip motion reach the warp at all?

Method. DenseMotion25D does not decode expression globally -- for each keypoint it
builds a local motion field and blends them with learned spatial masks. So a lip
pixel's motion is a locally-weighted combination of NEARBY keypoint displacements.
A keypoint 35 mm away contributes its own displacement, not an inference about lip
curling. Modelled here as

    displacement(p) = sum_k w_k(p) * displacement(k),   w_k Gaussian in distance

with sigma swept and the best case kept per keypoint set. This is generous -- the
real net adds learned masks and a bounded residual -- but it is the right hypothesis
class: it can only propagate motion some keypoint actually carries. The residual is
lip motion no amount of renderer training can recover, because it never arrives.

Do NOT use a global linear decode for this. Every vertex is a function of the same
109-dim expression code, so a global fit inverts the code from any 21 keypoints and
reports ~0 error -- true, and irrelevant to a local warp. That check was run first
and was degenerate; it is recorded here so it is not re-made.

Usage
    python tools/lip_signal_audit.py --drive <driving npz from video_to_kp.py>
    python tools/lip_signal_audit.py --drive a.npz --drive b.npz --add 8 16 24
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

GAGA = "/mnt/pasindu_drive/semface/third_party/GAGAvatar"
ASSET = os.path.join(GAGA, "assets/FLAME_with_eye.pt")


def posed_vertices(code):
    """FLAME vertices per frame, in mm, at the mean shape.

    Shape is set to the mean deliberately: this measures MOTION (displacement from
    the reference frame), which expression and jaw drive. CLAUDE.md section 9 item 8
    has the measured cost of the mean-shape approximation for absolute keypoints.
    """
    sys.path.insert(0, GAGA)
    from gagavatar.libs.flame_model.FLAME import FLAMEModel

    code = torch.as_tensor(code, dtype=torch.float32)
    exp, jaw, eye = code[:, :100], code[:, 100:103], code[:, 103:109]
    flame = FLAMEModel(n_shape=300, n_exp=100).eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(code), 64):
            b = min(a + 64, len(code))
            n = b - a
            pose = torch.cat([torch.zeros(n, 3), jaw[a:b]], dim=-1)
            v = flame(shape_params=torch.zeros(n, 300), pose_params=pose,
                      expression_params=exp[a:b], eye_pose_params=eye[a:b])
            out.append((v[0] if isinstance(v, (tuple, list)) else v).float().numpy())
    return np.concatenate(out, 0) * 1000.0


def lip_region(v0, faces, fidx, bary, radius_mm=20.0):
    centre = (v0[faces[fidx[48:68]]] * bary[48:68, :, None]).sum(1).mean(0)
    return np.where(np.linalg.norm(v0 - centre, axis=-1) < radius_mm)[0]


def fps_within(v0, pool, n, seed_from):
    """Farthest-point sampling inside a vertex pool, repelled by existing keypoints."""
    pool = np.asarray(pool)
    P = v0[pool]
    d = np.full(len(pool), np.inf)
    for s in seed_from:
        d = np.minimum(d, ((P - v0[s]) ** 2).sum(1))
    picked = []
    for _ in range(n):
        i = int(np.argmax(d))
        picked.append(int(pool[i]))
        d = np.minimum(d, ((P - P[i]) ** 2).sum(1))
    return np.array(picked)


def transportable(v0, D, targets, kp, sigmas=(5, 8, 10, 15, 20, 30, 50, 80)):
    """Best-case fraction of target motion a local keypoint blend can transport."""
    P, K = v0[targets], v0[kp]
    dist2 = ((P[:, None, :] - K[None, :, :]) ** 2).sum(-1)
    truth = D[:, targets]
    best = None
    for s in sigmas:
        w = np.exp(-dist2 / (2.0 * s ** 2))
        w /= np.clip(w.sum(1, keepdims=True), 1e-9, None)
        res = np.linalg.norm(np.einsum("lk,tkd->tld", w, D[:, kp]) - truth, axis=-1)
        if best is None or res.mean() < best[1]:
            best = (s, res.mean(), res.mean(1).max())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", action="append", required=True,
                    help="driving npz from video_to_kp.py; needs expression_code")
    ap.add_argument("--kp-indices", default="/mnt/pasindu_drive/gaga_data/kp_indices.json")
    ap.add_argument("--add", type=int, nargs="*", default=[8, 16, 24],
                    help="lip keypoint counts to test appending")
    ap.add_argument("--radius-mm", type=float, default=20.0)
    ap.add_argument("--emit", default="", help="write the chosen index set here")
    ap.add_argument("--emit-add", type=int, default=16, help="lip count for --emit")
    args = ap.parse_args()

    asset = torch.load(ASSET, map_location="cpu", weights_only=False)
    faces = asset["flame_model"]["f"].numpy()
    fidx = asset["lmk_embeddings"]["full_lmk_faces_idx"].numpy().reshape(-1)
    bary = asset["lmk_embeddings"]["full_lmk_bary_coords"].numpy().reshape(-1, 3)
    jaw_w = asset["flame_model"]["weights"].numpy()[:, 2]
    kp0 = np.array(json.load(open(args.kp_indices))["indices"], dtype=np.int64)

    print(f"base keypoint set: {len(kp0)} vertices from {args.kp_indices}")
    for clip in args.drive:
        z = dict(np.load(clip))
        if "expression_code" not in z:
            print(f"\n{os.path.basename(clip)}: no expression_code, skipped")
            continue
        verts = posed_vertices(z["expression_code"])
        v0 = verts[0]
        D = verts - verts[:1]
        lip = lip_region(v0, faces, fidx, bary, args.radius_mm)
        truth = np.linalg.norm(D[:, lip], axis=-1)

        lmk = (v0[faces[fidx]] * bary[:, :, None]).sum(1)
        # v0 is already in mm (posed_vertices scales), so no further conversion
        dmm = np.array([np.linalg.norm(lmk[48:68] - v0[i], axis=1).min() for i in kp0])

        print(f"\n=== {os.path.basename(clip)} : {len(verts)} frames ===")
        print(f"lip region {len(lip)} vertices within {args.radius_mm:.0f} mm of lip centre; "
              f"true motion mean {truth.mean():.2f} mm, max {truth.max():.2f} mm")
        print(f"base keypoints near the lips: {(dmm < args.radius_mm).sum()} within "
              f"{args.radius_mm:.0f} mm, closest {dmm.min():.1f} mm, "
              f"{(jaw_w[kp0] > 0.1).sum()} jaw-coupled (w>0.1)")

        sets = {f"base {len(kp0)}": kp0}
        for n in args.add:
            sets[f"base + {n} lip"] = np.concatenate([kp0, fps_within(v0, lip, n, kp0)])

        print(f"{'keypoint set':>16} {'n':>4} {'sigma':>6} {'residual mm':>12} "
              f"{'worst frame':>12} {'transported':>12}")
        for name, kp in sets.items():
            s, mean_mm, worst = transportable(v0, D, lip, kp)
            print(f"{name:>16} {len(kp):>4} {s:>6} {mean_mm:>12.2f} {worst:>12.2f} "
                  f"{100*(1-mean_mm/truth.mean()):>11.0f}%")

    if args.emit:
        # emitted from the LAST clip's geometry; the lip region is a property of the
        # template, not the clip, so any clip gives the same pool
        extra = fps_within(v0, lip, args.emit_add, kp0)
        idx = np.concatenate([kp0, extra])          # base order preserved, lips appended
        json.dump({"indices": idx.tolist(), "n_vertices": int(v0.shape[0]),
                   "base": kp0.tolist(), "lip_appended": extra.tolist()},
                  open(args.emit, "w"), indent=1)
        print(f"\nwrote {len(idx)} indices to {args.emit} "
              f"({len(kp0)} base kept in order, {len(extra)} lip appended)")


if __name__ == "__main__":
    main()
