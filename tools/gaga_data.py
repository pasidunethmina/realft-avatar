# coding: utf-8
"""Render the GAGAvatar training set for the v2 student.

The v2 student distils the WHOLE of GAGAvatar -- Gaussian splat and StyleUNet
refiner together -- into one feed-forward network. That is a different target from
the teammate's `FastRefiner`, which replaces only the refiner and keeps the splat
and the FLAME tracking at inference.

Why the data has to be generated rather than collected
------------------------------------------------------
Held-out HDTF spans only -16.8 to +16.9 degrees of yaw, and LiteRenderer's error
triples past 17 degrees (RESULTS.md 4c, correlation +0.913 within a single clip).
No real dataset the project is approved to use contains the poses the model fails
on. GAGAvatar can render an identity at any pose from one reference, so the
supervision is generated instead.

Verified before writing this: the teacher's novel views hold up to about 45 degrees
and degrade past 60 (hair flattens, shoulders smear), so the default sweep stops at
45 and the extremes are sampled deliberately rather than uniformly.

Runs in the teammate's environment, writes only to the output directory
-----------------------------------------------------------------------
The rasterizer is built for Python 3.11 and lives in SemFace's tree, which belongs
to a teammate. This script imports it READ-ONLY and writes nothing there.

    CUDA_VISIBLE_DEVICES=0 /mnt/pasindu_drive/semface/.venv-train/bin/python \
        tools/gaga_data.py --out /mnt/pasindu_drive/gaga_data --samples 300

Note CUDA_VISIBLE_DEVICES, not --device cuda:N: the vendored 3DGS rasterizer
assumes the current device and dies with an illegal memory access otherwise.

Layout, one directory per identity:

    <out>/<split>/<avatar_id>/ref.jpg      the reference the avatar was built from
                             /params.npz   expression, jaw_pose, eye_pose, global_pose
                             /0000.jpg ... the teacher's render for each row

Training reads this from the project's own venv; only generation needs 3.11.
"""
import argparse
import glob
import json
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
# 122,491 real FLAME rows (expression 100, jaw 3, eye 6). The FlameSampler default
# (weights/arkit_to_flame/gagavatar_synth_pairs.npz) is NOT on this machine -- the
# files of that name here are the ArkitToFlame mapping (W, b), not driving codes.
PAIRS = SF + "/outputs/refiner/server_seed/flame_codes_v2.npz"


def parse_bands(spec):
    """'45:65,65:90' -> [(45.0, 65.0), (65.0, 90.0)] (absolute yaw, degrees)."""
    bands = []
    for part in spec.split(","):
        lo, hi = (float(v) for v in part.split(":"))
        if not 0.0 <= lo < hi <= 180.0:
            raise SystemExit(f"bad yaw band {part!r}")
        bands.append((lo, hi))
    return bands


def pose_schedule(n, rng, max_yaw, max_pitch, max_roll, bands=None):
    """Yaw angles for n samples.

    Uniform sampling would put most frames where the model already works. HDTF
    already covers +-17 degrees densely, so half the budget goes beyond it: a third
    of samples inside +-17, a third in 17-30, a third in 30-max. Pitch and roll stay
    uniform -- the measured failure is in yaw.

    `bands` overrides that split with equal shares of n over the given absolute-yaw
    bands, each sign drawn at random (v5.0: a 45-90 degree set added to the 0-45 one).
    """
    if bands is None:
        bands = [(0.0, 17.0), (17.0, 30.0), (30.0, max_yaw)]
    k = n // len(bands)
    yaw = []
    for i, (lo, hi) in enumerate(bands):
        m = n - (len(bands) - 1) * k if i == len(bands) - 1 else k
        yaw.append(rng.uniform(lo, hi, m) * rng.choice([-1.0, 1.0], m))
    yaw = rng.permutation(np.concatenate(yaw))
    pitch = rng.uniform(-max_pitch, max_pitch, n)
    roll = rng.uniform(-max_roll, max_roll, n)
    return yaw, pitch, roll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/pasindu_drive/gaga_data")
    ap.add_argument("--samples", type=int, default=300,
                    help="renders per identity")
    ap.add_argument("--avatars", type=int, default=0,
                    help="cap the number of identities (0 = all)")
    ap.add_argument("--splits", default="train,holdout")
    ap.add_argument("--size", type=int, default=512,
                    help="stored resolution. 512 is the teacher's native output; "
                         "downsampling at training time is free, upsampling is not.")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--max-yaw", type=float, default=45.0)
    ap.add_argument("--yaw-bands", default="",
                    help="absolute-yaw bands 'lo:hi,lo:hi', equal shares; overrides "
                         "the default 0-17/17-30/30-max split (e.g. 45:65,65:90)")
    ap.add_argument("--max-pitch", type=float, default=20.0)
    ap.add_argument("--max-roll", type=float, default=10.0)
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resume", action="store_true",
                    help="skip identities whose params.npz already exists")
    args = ap.parse_args()

    import cv2
    import torch
    from semface.render.gagavatar import GAGAvatarRenderer
    sys.path.insert(0, SF)
    from train.refiner.data import FlameSampler

    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)

    r = GAGAvatarRenderer(device="cuda:0", fp16=True)
    r.load()
    sampler = FlameSampler(pairs_path=args.pairs, max_yaw=0.0, max_pitch=0.0,
                           max_roll=0.0)
    print(f"sampler holds {len(sampler)} expression rows")

    from semface.render.base import matrix_to_axis_angle
    try:
        from train.refiner.data import euler_deg_to_matrix
    except ImportError:
        from semface.render.base import euler_deg_to_matrix

    t_start = time.time()
    done = 0
    for split in args.splits.split(","):
        paths = sorted(glob.glob(f"{TRACKED}/{split}/*.pt"))
        if args.avatars:
            paths = paths[:args.avatars]
        print(f"\n=== {split}: {len(paths)} identities ===", flush=True)
        for ai, p in enumerate(paths):
            aid = os.path.splitext(os.path.basename(p))[0]
            d = os.path.join(args.out, split, aid)
            if args.resume and os.path.isfile(os.path.join(d, "params.npz")):
                continue
            os.makedirs(d, exist_ok=True)
            rng = np.random.default_rng(args.seed + ai)

            tracked = torch.load(p, map_location="cpu", weights_only=False)
            av = r.build_from_tracked(tracked)

            # The reference image the avatar was built from: the student's own
            # input, so it must be stored alongside the targets.
            img = tracked["image"]
            img = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
            if img.ndim == 4:
                img = img[0]
            if img.shape[0] in (3, 4):
                img = np.transpose(img, (1, 2, 0))
            if img.dtype != np.uint8:
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(d, "ref.jpg"),
                        cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

            yaw, pitch, roll = pose_schedule(
                args.samples, rng, args.max_yaw, args.max_pitch, args.max_roll,
                parse_bands(args.yaw_bands) if args.yaw_bands else None)
            rows = {"expression": [], "jaw_pose": [], "eye_pose": [], "global_pose": [],
                    "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll}
            for i in range(args.samples):
                s = sampler.sample(rng, "train")
                g = matrix_to_axis_angle(
                    euler_deg_to_matrix(yaw[i], pitch[i], roll[i])).astype(np.float32)
                s["global_pose"] = g
                out = r.render_flame_tensor(av, s)
                a = (out.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                     * 255).astype(np.uint8)
                if args.size != a.shape[0]:
                    a = cv2.resize(a, (args.size, args.size),
                                   interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(d, f"{i:04d}.jpg"),
                            cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                for k in ("expression", "jaw_pose", "eye_pose", "global_pose"):
                    rows[k].append(s[k])
            np.savez_compressed(os.path.join(d, "params.npz"),
                                **{k: np.asarray(v, np.float32) for k, v in rows.items()})
            done += 1
            el = time.time() - t_start
            print(f"  [{ai+1}/{len(paths)}] {aid[:12]}  {args.samples} frames  "
                  f"{el/max(done,1):.1f}s/identity  elapsed {el/60:.1f} min", flush=True)

    print(f"\ndone: {done} identities, {done*args.samples} frames, "
          f"{(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
