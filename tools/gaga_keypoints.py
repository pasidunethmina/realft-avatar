# coding: utf-8
"""Pass 2 of the GAGAvatar data engine: posed 3D keypoints for each render.

Why keypoints and not the raw FLAME vector
------------------------------------------
The student warps a reference image, and a warp needs to know WHERE things moved,
not which blendshape fired. FLAME already knows: it is a mesh, so its vertices are
the correspondence, exactly. Driving the warp from posed vertices rather than from
a learned mapping of the 112-value FLAME code is what makes the student's pose
behaviour geometric rather than guessed -- which is the whole reason for going to a
3D teacher (RESULTS.md 4c).

This mirrors what LiteRenderer v1 consumed from LivePortrait (21 keypoints in a
normalised 3D space, plus a rotation), so DenseMotion25D is reused unchanged.

Choosing the 21 vertices
------------------------
Farthest-point sampling over FLAME's 5023 template vertices, seeded, so the set is
reproducible and spread over the whole head rather than clustered on the face. The
spread is deliberate: points on the sides and back carry the rotation information
that large-yaw warping depends on, and those are the poses the student exists for.

Writes `keypoints` into each identity's existing params.npz, leaving the renders
and the FLAME rows untouched. Safe to re-run.

    CUDA_VISIBLE_DEVICES=0 /mnt/pasindu_drive/semface/.venv-train/bin/python \
        tools/gaga_keypoints.py --data /mnt/pasindu_drive/gaga_data
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lite.expression import facial_landmarks

SF = "/mnt/pasindu_drive/semface"
sys.path.insert(0, SF)
sys.path.insert(0, SF + "/third_party/diff-gaussian-rasterization-32d/build/"
                       "lib.linux-x86_64-cpython-311")
os.environ.setdefault("HF_HOME", "/mnt/pasindu_drive/semface_hf")

TRACKED = "/mnt/pasindu_drive/semface_data/refiner_tracked"
N_KP = 21


def farthest_point_indices(v, n, seed=0):
    """Farthest-point sampling: start from the vertex nearest the centroid, then
    repeatedly take the vertex furthest from everything chosen so far."""
    v = np.asarray(v, np.float64)
    chosen = [int(np.argmin(((v - v.mean(0)) ** 2).sum(1)))]
    d = ((v - v[chosen[0]]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, ((v - v[i]) ** 2).sum(1))
    return np.array(sorted(chosen), dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/pasindu_drive/gaga_data")
    ap.add_argument("--splits", default="train,holdout")
    ap.add_argument("--n-kp", type=int, default=N_KP)
    ap.add_argument("--kp-indices", default="",
                    help="JSON with an explicit {'indices': [...]} vertex set, used "
                         "instead of farthest-point sampling. Needed for sets that "
                         "sampling cannot produce -- e.g. the base 21 with lip "
                         "vertices appended (RESULTS.md 4u), where farthest-point "
                         "sampling starves the mouth at every count.")
    ap.add_argument("--force", action="store_true",
                    help="recompute even where keypoints already exist")
    ap.add_argument("--face-landmarks", action="store_true", help="write v2.1 landmark sidecars")
    ap.add_argument("--limit-ids", type=int, default=0, help="limit each split for a smoke test")
    args = ap.parse_args()

    import torch
    from semface.render.gagavatar import FOCAL, GAGAvatarRenderer
    from semface.render.base import normalize_flame_params

    r = GAGAvatarRenderer(device="cuda:0", fp16=True)
    r.load()
    flame = r.flame

    # The index set is a property of FLAME's topology, so it is computed once from
    # the template and stored with the data -- the student at inference must use
    # exactly the same vertices.
    idx_path = os.path.join(args.data, "kp_indices.json")
    if args.kp_indices:
        src = json.load(open(args.kp_indices))
        kp_idx = np.array(src["indices"], dtype=np.int64)
        # Keep the data directory's own record in step with what is actually written,
        # and carry through how the set was built: train3d.py --grow-kp checks that
        # the base set is still a prefix before copying trained channels into it.
        rec = {"indices": kp_idx.tolist(),
               "n_vertices": int(flame.v_template.shape[0]),
               "source": os.path.abspath(args.kp_indices)}
        for key in ("base", "lip_appended"):
            if key in src:
                rec[key] = src[key]
        json.dump(rec, open(idx_path, "w"), indent=1)
    elif os.path.isfile(idx_path) and (args.face_landmarks or not args.force):
        kp_idx = np.array(json.load(open(idx_path))["indices"], dtype=np.int64)
    else:
        tmpl = flame.v_template.detach().cpu().numpy()
        kp_idx = farthest_point_indices(tmpl, args.n_kp)
        json.dump({"indices": kp_idx.tolist(), "n_vertices": int(tmpl.shape[0])},
                  open(idx_path, "w"), indent=1)
    print(f"{len(kp_idx)} keypoint vertices of {flame.v_template.shape[0]}")

    kp_t = torch.as_tensor(kp_idx, device=r.device)

    def posed(shape, exp, jaw, eye, glob, base):
        """FLAME vertices at the keypoint indices, in camera space.

        Same path the renderer takes: global rotation stays 0 in FLAME and goes
        into the camera instead, so the keypoints move with the head exactly as
        the rendered pixels do.
        """
        with torch.no_grad():
            pose = torch.cat([torch.zeros_like(jaw), jaw], dim=-1)
            pts = flame(shape_params=shape, pose_params=pose,
                        expression_params=exp, eye_pose_params=eye).float()
            rot = r._emoca_to_p3d(glob)[:, :3, :3].float()     # (B, 3, 3)
            cam = base.float()
            t = cam[:, :3, 3] if cam.shape[-1] == 4 else torch.zeros(
                1, 3, device=k.device)
            if args.face_landmarks:
                return facial_landmarks(flame, pts, rot, t, FOCAL), rot
            return torch.einsum("bij,bkj->bki", rot, pts[:, kp_t]) + t[:, None, :], rot

    for split in args.splits.split(","):
        dirs = sorted(glob.glob(os.path.join(args.data, split, "*")))
        dirs = [d for d in dirs if os.path.isfile(os.path.join(d, "params.npz"))]
        if args.limit_ids:
            dirs = dirs[:args.limit_ids]
        print(f"\n=== {split}: {len(dirs)} identities ===", flush=True)
        for di, d in enumerate(dirs):
            z = dict(np.load(os.path.join(d, "params.npz")))
            sidecar = os.path.join(d, "face_landmarks.npy")
            complete = os.path.isfile(sidecar) if args.face_landmarks else "keypoints" in z
            if complete and not args.force:
                continue
            aid = os.path.basename(d)
            tp = os.path.join(TRACKED, split, aid + ".pt")
            tracked = torch.load(tp, map_location="cpu", weights_only=False)
            av = r.build_from_tracked(tracked)
            st = av.state
            shape = st["shape"].to(r.device)
            base = st["base_transform"].to(r.device).float()

            n = len(z["expression"])
            kps, rots = [], []
            B = 32
            for lo in range(0, n, B):
                sl = slice(lo, min(lo + B, n))
                m = sl.stop - sl.start
                def T(a):
                    return torch.from_numpy(np.asarray(a[sl], np.float32)).to(r.device)
                k, rot = posed(shape.expand(m, *shape.shape[1:]),
                               T(z["expression"]), T(z["jaw_pose"]),
                               T(z["eye_pose"]), T(z["global_pose"]),
                               base.expand(m, *base.shape[1:]))
                kps.append(k.cpu().numpy()); rots.append(rot.cpu().numpy())
            if args.face_landmarks:
                with tempfile.NamedTemporaryFile(dir=d, suffix=".npy", delete=False) as tmp:
                    np.save(tmp, np.concatenate(kps).astype(np.float32))
                os.replace(tmp.name, sidecar)
                print(f"  [{di+1}/{len(dirs)}] {aid[:12]} facial landmarks", flush=True)
                continue
            z["keypoints"] = np.concatenate(kps).astype(np.float32)
            z["rotation"] = np.concatenate(rots).astype(np.float32)

            # The reference's own keypoints: the student's x_s. The reference is
            # the tracked image, whose FLAME code is the avatar's neutral.
            zero_e = torch.zeros(1, z["expression"].shape[1], device=r.device)
            zero_3 = torch.zeros(1, 3, device=r.device)
            zero_6 = torch.zeros(1, 6, device=r.device)
            ks, rs = posed(shape, zero_e, zero_3, zero_6, zero_3, base)
            z["kp_source"] = ks.cpu().numpy().astype(np.float32)
            z["rot_source"] = rs.cpu().numpy().astype(np.float32)

            np.savez_compressed(os.path.join(d, "params.npz"), **z)
            if (di + 1) % 20 == 0 or di == 0:
                print(f"  [{di+1}/{len(dirs)}] {aid[:12]}  "
                      f"kp {z['keypoints'].shape}", flush=True)
    print("\ndone")


if __name__ == "__main__":
    main()
