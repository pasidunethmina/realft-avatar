# coding: utf-8
"""How fast does LiteRenderer degrade as the head turns away from its reference?

This is the measurement the project could not make until 11 Dec 2026, because no
test clip contained real head rotation:

    held-out HDTF      yaw span 33.7 deg   (-16.8 to +16.9)
    my_video.mp4       yaw span  1.5 deg   (a phone held still)
    matric_comparison  yaw span 87.3 deg   (-43.0 to +44.4)

The model warps ONE reference image, so the quantity that should drive its error is
not the absolute yaw but the distance from the reference pose. This bins every frame
of one clip by |yaw - yaw_reference| and reports the metrics per bin.

Binning WITHIN a single clip is the point. A cross-clip comparison (HDTF at 0.0638
DISTS against this clip at 0.1106) confounds rotation with identity, lighting, camera
and compression. Inside one clip those are all fixed, so the only thing varying
across the bins is how far the head has turned.

The reference frame is chosen by eye openness nearest the clip median -- NOT the
widest-eyed frame, which bakes a stare into every output (measured at 36% worse eye
LPIPS; see TRAINING.md).

Usage:
    python tools/yaw_curve.py --video matric_comparison.mp4 \
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "tools"))
LP = "/home/pasindu/LivePortrait-encodec"
if LP not in sys.path:
    sys.path.insert(0, LP)

from eval_video import eye_openness, read_crops          # noqa: E402
from evaluate import Scorer, load_student                # noqa: E402
from lite.losses import RegionLoss, Vgg19Features        # noqa: E402
from teacher_pass import Teacher                         # noqa: E402

try:
    from lite.third_party.dists import DISTS
except Exception as e:                                   # pragma: no cover
    DISTS, _DISTS_ERR = None, e
try:
    import lpips as _lpips_pkg
except Exception:                                        # pragma: no cover
    _lpips_pkg = None

# Edges in degrees of |yaw - yaw_ref|. HDTF's whole half-span is 16.9, so the
# first three bins are the regime the model was trained in and the rest are not.
EDGES = [0, 5, 10, 17, 25, 35, 50, 180]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.join(PROJ, "matric_comparison.mp4"))
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt")
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--ref-frame", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    did = device.index or 0

    model, cfg, step = load_student(args.checkpoint, device)
    teacher = Teacher(device=device)

    from src.config.crop_config import CropConfig
    from src.utils.cropper import Cropper
    ccfg = CropConfig()
    ccfg.device_id = did
    cropper_impl = Cropper(crop_cfg=ccfg, device_id=did)
    from lite.fast_landmark import check_landmark_device
    check_landmark_device(cropper_impl.human_landmark_runner)

    # LiveCropper is the deployment path: detect once, then track. Using the raw
    # Cropper would re-detect every frame and is not what a call does.
    sys.path.insert(0, os.path.join(PROJ, "webapp"))
    import server as S
    cropper = S.LiveCropper(ccfg, cropper_impl)

    print("=" * 78)
    print(f"YAW CURVE  |  {os.path.basename(args.video)}  |  "
          f"{os.path.basename(os.path.dirname(args.checkpoint))} step {step}")
    print("=" * 78)

    crops, lmks, fps = read_crops(args.video, cropper, 512,
                                  args.max_frames, args.stride)
    if len(crops) < 16:
        raise SystemExit(f"only {len(crops)} frames cropped -- no face found?")

    eyes = np.array([eye_openness(l) for l in lmks])
    ri = (args.ref_frame if args.ref_frame is not None
          else int(np.argmin(np.abs(eyes - np.median(eyes)))))
    ri = max(0, min(ri, len(crops) - 1))

    # Per-frame head pose from the teacher's own estimator.
    from src.utils.camera import get_rotation_matrix
    poses = []
    with torch.no_grad():
        for lo in range(0, len(crops), 8):
            bt = torch.stack([
                torch.from_numpy(cv2.resize(c, (256, 256))).permute(2, 0, 1).float() / 255.
                for c in crops[lo:lo + 8]]).to(device)
            o = teacher.kp_info(bt)
            poses.append(np.stack([o[k].detach().cpu().numpy().reshape(-1)
                                   for k in ("pitch", "yaw", "roll")], axis=1))
    poses = np.concatenate(poses)
    yaw = poses[:, 1]
    dyaw = np.abs(yaw - yaw[ri])

    print(f"{len(crops)} frames at {fps:.1f} fps  |  reference frame {ri} "
          f"(yaw {yaw[ri]:+.1f} deg, eye openness {eyes[ri]:.3f})")
    print(f"clip yaw {yaw.min():+.1f} to {yaw.max():+.1f} deg "
          f"(span {np.ptp(yaw):.1f})  |  |yaw - ref| up to {dyaw.max():.1f} deg")
    print(flush=True)

    # Render every frame at rate 1, lag 0 -- the best case, so the only thing
    # degrading across bins is the pose distance itself.
    ref_c = crops[ri]
    src_t = torch.from_numpy(cv2.resize(ref_c, (256, 256))).permute(2, 0, 1)[None]
    src_t = (src_t.float() / 255.).to(device)

    vgg = Vgg19Features(pretrained=True).to(device).eval()
    if DISTS is None:
        raise SystemExit(f"DISTS unavailable ({_DISTS_ERR}).")
    dists = DISTS().to(device).eval()
    lp = (None if _lpips_pkg is None
          else _lpips_pkg.LPIPS(net="alex", verbose=False).to(device).eval())
    boxes = dict(RegionLoss.DEFAULT_BOXES)
    sc = Scorer(vgg, device, dists, lp)

    with torch.no_grad():
        si = teacher.kp_info(src_t)
        x_s = teacher.transform_keypoint(si)
        R_s = get_rotation_matrix(si["pitch"], si["yaw"], si["roll"])
        sc_s = si["scale"].reshape(1, 1)
        call = model.prepare_call(src_t, x_s)

        for lo in range(0, len(crops), 8):
            batch = crops[lo:lo + 8]
            bt = torch.stack([
                torch.from_numpy(cv2.resize(c, (256, 256))).permute(2, 0, 1).float() / 255.
                for c in batch]).to(device)
            o = teacher.kp_info(bt)
            n = bt.shape[0]
            sp = {k: (v.expand(n, *v.shape[1:]) if v.shape[0] == 1 else v)
                  for k, v in si.items()}
            x_d, R_d, s_d = teacher.compose(sp, o, x_s.expand(n, *x_s.shape[1:]))

            for j in range(n):
                pred = model(call["pyramid"], x_s, x_d[j:j + 1],
                             R_s, R_d[j:j + 1], sc_s,
                             s_d[j].reshape(1, 1), ref=call)
                out = (pred[0].float().clamp(0, 1).permute(1, 2, 0)
                       .cpu().numpy() * 255).astype(np.uint8)
                real = cv2.resize(batch[j], (args.size, args.size),
                                  interpolation=cv2.INTER_AREA)
                sc.add(out, real, boxes)
            print(f"  scored {min(lo + 8, len(crops))}/{len(crops)}", flush=True)

    per = {k: np.asarray(v, dtype=np.float64) for k, v in sc.acc.items()}
    keys = [k for k in ("dists", "lpips", "eyes:dists", "mouth:dists") if k in per]

    print()
    print("Metric against distance from the reference pose")
    hdr = f"{'|yaw - ref|':>14}  {'frames':>7}  " + "".join(f"{k:>13}" for k in keys)
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (dyaw >= a) & (dyaw < b)
        if m.sum() == 0:
            continue
        label = f"{a}-{b} deg" if b < 180 else f"{a}+ deg"
        line = f"{label:>14}  {int(m.sum()):>7}  "
        line += "".join(f"{per[k][m].mean():>13.4f}" for k in keys)
        print(line + ("   <- HDTF's range ends here" if b == 17 else ""))
        rows.append({"lo": a, "hi": b, "n": int(m.sum()),
                     **{k: float(per[k][m].mean()) for k in keys}})

    print()
    for k in keys:
        r = float(np.corrcoef(dyaw, per[k])[0, 1])
        print(f"  correlation of {k:<12} with |yaw - ref|:  {r:+.3f}")

    near = dyaw < 17
    far = dyaw >= 17
    if near.sum() >= 8 and far.sum() >= 8:
        print()
        print(f"Inside HDTF's yaw range ({int(near.sum())} frames) vs outside "
              f"({int(far.sum())} frames):")
        for k in keys:
            a, b = per[k][near].mean(), per[k][far].mean()
            print(f"  {k:<12} {a:.4f} -> {b:.4f}   {100*(b-a)/a:+.1f}%")

    if args.json_out:
        json.dump({"video": args.video, "ref_frame": ri,
                   "yaw_ref": float(yaw[ri]), "bins": rows,
                   "dyaw": dyaw.tolist(),
                   **{k: per[k].tolist() for k in keys}},
                  open(args.json_out, "w"), indent=1)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
