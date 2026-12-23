# coding: utf-8
"""Evaluate the receiver on an ARBITRARY video, across extraction rate and lag.

Why this exists
---------------
Everything else in this project is measured on HDTF, which is studio footage of seated
speakers: held-out HDTF spans only **-16.8 to +16.9 degrees of yaw**. A handheld phone
video has more head motion, worse lighting and compression the training set never saw, and
it is the closest thing available to how the system will actually be used.

That matters most for the two costs this project trades quality against latency with:

* **rate**  -- running the motion extractor on every Nth frame and holding between.
* **lag**   -- running it off the render thread, so every frame's code is L frames old
               (lite/async_motion.py). This is what made a 20 fps P95 floor reachable.

Both were calibrated on HDTF. On a clip with real head motion they should cost **more**,
because holding and delay are both wrong in proportion to how fast the face is moving.
If they do not, the HDTF figures generalise; if they do, the thesis has to say so.

This is self-reenactment: one frame of the clip becomes the reference, the rest drive it,
and the rendered output is scored against the real frames. So "ground truth" here is the
speaker's own face, which is the right test for a codec.

Reference frame
---------------
Chosen by the same rule as `tools/pick_demo.py`: eye openness nearest the clip's
**median**, not the maximum. Picking the widest-eyed frame bakes a stare into every
rendered frame -- measured once at 36% worse eye LPIPS across 260 frames, from nothing but
that choice. Pass --ref-frame to override.

Usage
-----
    python tools/eval_video.py --video my_video.mp4 \
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt \
        --rates 1,2,3 --lags 0,1,2 --device cuda:0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)
sys.path.insert(0, "/home/pasindu/LivePortrait-encodec")

import cv2  # noqa: E402

from evaluate import Scorer, load_student  # noqa: E402
from motion_rate import interpolate_motion  # noqa: E402
from lite.losses import RegionLoss, Vgg19Features  # noqa: E402

try:
    # Vendored, not the pip package: lite/third_party/dists.py. The pip name
    # DISTS_pytorch is NOT installed here, and importing it silently drops the metric
    # that best tracks human judgement on this content (0.86 against MOS).
    from lite.third_party.dists import DISTS
except Exception as _e:
    DISTS = None
    _DISTS_ERR = _e
try:
    import lpips as _lpips_pkg
except Exception:
    _lpips_pkg = None


def eye_openness(lmk):
    """Mean vertical eyelid gap, normalised by inter-ocular distance.

    Scale-free, so it is comparable across frames where the head moves toward or away
    from the camera. Uses the 203-point landmark set's eye contours.
    """
    le, re = lmk[66:74], lmk[75:83]
    def gap(e):
        return float(np.abs(e[:, 1].max() - e[:, 1].min()))
    iod = float(np.linalg.norm(lmk[74] - lmk[83])) or 1.0
    return (gap(le) + gap(re)) / (2.0 * iod)


def read_crops(video, cropper, size, max_frames, stride):
    """Crop and track every frame, as webapp/server.py does for a live call."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    crops, lmks, i = [], [], 0
    while len(crops) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            r = cropper(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), size=size)
            if r is not None:
                crops.append(r[0])
                lmks.append(r[1])
        i += 1
    cap.release()
    return crops, lmks, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.join(PROJ, "my_video.mp4"))
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt")
    ap.add_argument("--rates", default="1,2,3",
                    help="Extractor runs every Nth frame; the rest hold the last code.")
    ap.add_argument("--lags", default="0,1,2",
                    help="Frames of delay on the code stream, i.e. running the extractor "
                         "off the render thread. 0 is inline.")
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--stride", type=int, default=1,
                    help="Frame stride. Keep 1: rate and lag are about CONSECUTIVE frames, "
                         "and striding would silently change what a frame of lag means.")
    ap.add_argument("--ref-frame", type=int, default=None,
                    help="Override the reference frame. Default: eye openness nearest the "
                         "clip median (see the module docstring).")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.stride != 1:
        print(f"  WARNING: --stride {args.stride} -- one frame of lag now means "
              f"{args.stride} real frames. Rate and lag results are not comparable "
              f"to the stride-1 figures elsewhere in this project.")

    rates = [int(x) for x in args.rates.split(",")]
    lags = [int(x) for x in args.lags.split(",")]
    device = torch.device(args.device)

    model, cfg, step = load_student(args.checkpoint, device)
    from src.config.crop_config import CropConfig
    from src.utils.cropper import Cropper
    from tools.teacher_pass import Teacher
    ccfg = CropConfig()
    ccfg.device_id = device.index or 0
    cropper_impl = Cropper(crop_cfg=ccfg, device_id=device.index or 0)
    from lite.fast_landmark import check_landmark_device
    check_landmark_device(cropper_impl.human_landmark_runner)

    sys.path.insert(0, os.path.join(PROJ, "webapp"))
    import server as S
    cropper = S.LiveCropper(ccfg, cropper_impl)
    teacher = Teacher(device)

    print("=" * 78)
    print(f"EVAL ON VIDEO  |  {os.path.basename(args.video)}  |  "
          f"{os.path.basename(os.path.dirname(args.checkpoint))} step {step}")
    print("=" * 78, flush=True)

    crops, lmks, fps = read_crops(args.video, cropper, 512, args.max_frames, args.stride)
    if len(crops) < 8:
        raise SystemExit(f"only {len(crops)} frames cropped -- no face found?")

    # Reference: eye openness nearest the clip median.
    eyes = np.array([eye_openness(l) for l in lmks])
    if args.ref_frame is not None:
        ri = max(0, min(args.ref_frame, len(crops) - 1))
    else:
        ri = int(np.argmin(np.abs(eyes - np.median(eyes))))
    print(f"{len(crops)} frames at {fps:.1f} fps  |  reference frame {ri} "
          f"(eye openness {eyes[ri]:.3f}, clip median {np.median(eyes):.3f}, "
          f"range {eyes.min():.3f}-{eyes.max():.3f})")

    # How much motion is in this clip? This is the whole point of using it.
    with torch.no_grad():
        poses = []
        for lo in range(0, len(crops), 8):
            bt = torch.stack([
                torch.from_numpy(cv2.resize(c, (256, 256))).permute(2, 0, 1).float() / 255.
                for c in crops[lo:lo + 8]]).to(device)
            o = teacher.kp_info(bt)
            from src.utils.camera import headpose_pred_to_degree
            poses.append(np.stack([
                headpose_pred_to_degree(o[k]).detach().cpu().numpy().reshape(-1)
                for k in ("pitch", "yaw", "roll")], axis=1))
    poses = np.concatenate(poses)
    dp = np.abs(np.diff(poses, axis=0))
    print(f"head pose: yaw {poses[:,1].min():+.1f} to {poses[:,1].max():+.1f} deg "
          f"(span {np.ptp(poses[:,1]):.1f}), pitch span {np.ptp(poses[:,0]):.1f}, "
          f"roll span {np.ptp(poses[:,2]):.1f}")
    print(f"per-frame pose change: median {np.median(dp.sum(1)):.2f} deg, "
          f"p95 {np.percentile(dp.sum(1), 95):.2f} deg")
    print("  (held-out HDTF spans -16.8 to +16.9 deg of yaw -- compare)", flush=True)

    # Reference and per-frame codes, exactly as teacher_pass composed the training data.
    ref_c = crops[ri]
    src_t = torch.from_numpy(cv2.resize(ref_c, (256, 256))).permute(2, 0, 1)[None]
    src_t = (src_t.float() / 255.).to(device)
    with torch.no_grad():
        si = teacher.kp_info(src_t)
        x_s = teacher.transform_keypoint(si)
        from src.utils.camera import get_rotation_matrix
        R_s = get_rotation_matrix(si["pitch"], si["yaw"], si["roll"])
        sc_s = si["scale"].reshape(1, 1)
        call = model.prepare_call(src_t, x_s)

        xd, Rd, sd, reals = [], [], [], []
        for lo in range(0, len(crops), 8):
            batch = crops[lo:lo + 8]
            bt = torch.stack([
                torch.from_numpy(cv2.resize(c, (256, 256))).permute(2, 0, 1).float() / 255.
                for c in batch]).to(device)
            o = teacher.kp_info(bt)
            n = bt.shape[0]
            sp = {k: (v.expand(n, *v.shape[1:]) if v.shape[0] == 1 else v)
                  for k, v in si.items()}
            a, b, c = teacher.compose(sp, o, x_s.expand(n, *x_s.shape[1:]))
            xd.append(a.cpu().numpy()); Rd.append(b.cpu().numpy())
            sd.append(c.cpu().numpy().reshape(-1))
            for cr in batch:
                reals.append(cv2.resize(cr, (args.size, args.size),
                                        interpolation=cv2.INTER_AREA))
    x_d = np.concatenate(xd).astype(np.float32)
    R_d = np.concatenate(Rd).astype(np.float32)
    sc_d = np.concatenate(sd).astype(np.float64)

    vgg = Vgg19Features(pretrained=True).to(device).eval()
    dists = None if DISTS is None else DISTS().to(device).eval()
    lp = None if _lpips_pkg is None else _lpips_pkg.LPIPS(net="alex", verbose=False
                                                          ).to(device).eval()
    if dists is None:
        raise SystemExit(f"DISTS unavailable ({_DISTS_ERR}). It is the metric that "
                         f"best tracks human judgement on this content (0.86 vs MOS), "
                         f"and every other number in this project is quoted beside it. "
                         f"Refusing to produce a table without it.")
    boxes = dict(RegionLoss.DEFAULT_BOXES)

    res = {}
    for lag in lags:
        for rate in rates:
            sc = Scorer(vgg, device, dists, lp)
            xi, Ri, si_ = interpolate_motion(x_d, R_d, sc_d, rate, "hold", lag)
            for j in range(len(reals)):
                with torch.no_grad():
                    pred = model(call["pyramid"], x_s,
                                 torch.from_numpy(xi[j])[None].float().to(device),
                                 R_s, torch.from_numpy(Ri[j])[None].float().to(device),
                                 sc_s, torch.tensor([[float(si_[j])]], device=device),
                                 ref=call)
                out = (pred[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
                out = out.astype(np.uint8)
                if out.shape[0] != args.size:
                    out = cv2.resize(out, (args.size, args.size))
                sc.add(out, reals[j], boxes)
            res[(rate, lag)] = sc.mean()
            print(f"  rate {rate} lag {lag}  done", flush=True)

    base = res[(rates[0], lags[0])]
    print()
    print("=" * 78)
    for metric in ("dists", "lpips"):
        if metric not in base:
            continue
        print(f"\n{metric.upper()}   (cost against rate {rates[0]} lag {lags[0]})")
        print(f"{'':10}" + "".join(f"{'rate ' + str(r):>16}" for r in rates))
        print("-" * (10 + 16 * len(rates)))
        for lag in lags:
            row = f"lag {lag:<6}"
            for rate in rates:
                v = res[(rate, lag)][metric]
                row += f"  {v:.4f} ({v - base[metric]:+.4f})"
            print(row)
    print()
    print("Compare the shape of this surface with the HDTF one in ARCHITECTURE_V2.md 5.5.")
    print("If lag costs MORE here, the HDTF figures understate what a real call pays.")
    print("=" * 78)

    if args.json_out:
        json.dump({"video": args.video, "fps": fps, "frames": len(reals),
                   "ref_frame": ri, "step": step,
                   "yaw_span": float(np.ptp(poses[:, 1])),
                   "pose_change_median": float(np.median(dp.sum(1))),
                   "results": {f"r{r}_l{l}": v for (r, l), v in res.items()}},
                  open(args.json_out, "w"), indent=1)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
