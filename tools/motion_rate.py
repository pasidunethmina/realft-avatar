# coding: utf-8
"""What it COSTS in quality to run the motion extractor at a reduced rate.

`tools/bench2050.py` shows what reducing the rate buys in speed, and on a laptop GPU it
buys a lot: LivePortrait's M is roughly three quarters of a bidirectional endpoint's
per-frame cost, so running it every 2nd frame is the difference between missing and
meeting a 15 fps target. This script measures the other side of that trade -- what the
interpolated frames look like -- so the decision rests on both halves.

The idea is that at 25-30 fps a face barely moves between adjacent frames, so the
keypoints for the frames M skips can be interpolated from its neighbours rather than
computed. That is an assumption about faces, not a theorem, and it is cheap to check:
render every frame both ways against the same ground truth and compare.

    cd /home/pasindu
    ./lite-venv/bin/python -I "Lightweight model/tools/motion_rate.py" \\
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2/last.pt --rates 1,2,3,4

Scored on DISTS, which correlates 0.86 with human opinion on this kind of content;
PSNR, at 0.52, would not settle anything (see TRAINING.md section 4b).

How each quantity is interpolated
---------------------------------
* **keypoints** and **scale**: linear. They live in a flat space, so linear is exact for
  constant velocity and degrades gracefully.
* **rotation**: linear on the matrix entries, then projected back to the nearest
  rotation by SVD. A linear blend of two rotation matrices is not itself a rotation --
  it shrinks slightly towards the chord -- and feeding a non-rotation into the warp
  would show up as a scale wobble. The SVD projection is the orthogonal Procrustes
  solution and costs microseconds on a 3x3.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)
sys.path.insert(0, HERE)

import cv2  # noqa: E402

from evaluate import Scorer, load_student  # noqa: E402
from lite.losses import RegionLoss, Vgg19Features  # noqa: E402

try:
    from lite.third_party.dists import DISTS
except Exception as _e:                      # pragma: no cover
    DISTS = None
    _DISTS_ERR = _e


def nearest_rotation(m):
    """Project a 3x3 matrix onto the closest rotation (orthogonal Procrustes).

    Needed because a linear blend of two rotation matrices is not a rotation: it
    contracts towards the chord between them, which the warp would read as a small
    scale change rather than the intended turn of the head.
    """
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:                 # reflection: flip the least-significant axis
        u[:, -1] *= -1
        r = u @ vt
    return r


def _apply_lag(xo, Ro, so, lag):
    """Delay an already-filled code stream by `lag` frames.

    Frame i renders with the code frame i-lag would have had; the first `lag` frames use
    the reference's own code, which is what AsyncMotion.prime() supplies synchronously.
    """
    if lag <= 0:
        return xo, Ro, so
    src = np.clip(np.arange(len(xo)) - lag, 0, None)
    return xo[src].copy(), Ro[src].copy(), so[src].copy()


def interpolate_motion(x_d, R_d, scale_d, every, mode="centred", lag=0):
    """Keep every `every`-th frame's motion; fill the rest in without running M.

    Returns arrays the same shape as the inputs, so the renderer downstream cannot tell
    which frames were computed and which were filled in -- that is the point.

    `mode` decides whether the fill is legal in a live call, and it matters a great deal:

    * ``centred`` -- blend the analysed frames on either side. **Not deployable.** It needs
      the NEXT analysed frame, so at rate 2 the renderer waits a frame (and at rate 4, three)
      before it can draw: 40 ms of added latency at 25 fps, per hop. Keep it only as the
      upper bound on what any fill could achieve.
    * ``extrapolate`` -- first-order causal. Take the velocity between the last two analysed
      frames and continue it. Zero added latency. This is what a call can actually run.
    * ``hold`` -- zero-order causal. Repeat the last analysed frame. Zero latency and zero
      arithmetic; the honest floor, and the fallback if extrapolation turns out to overshoot
      on fast motion.

    Reporting ``centred`` as the cost of half-rate extraction overstates the trade. Measure
    the mode you intend to ship.

    ``lag`` models running the extractor **off the render thread** (lite/async_motion.py).
    There, an analysis launched on frame `a` does not finish until `a + L`, so every frame
    renders with a code that is at least L frames old -- including the frames that did
    trigger an analysis. That is a different cost from skipping frames, and the two
    compose: an async endpoint is `hold` at rate L *delayed by* L. Measured on the webapp,
    async reached an analysis rate of 0.46 with the schedule disabled, i.e. L ~ 2.2 frames,
    so `--rates 2 --lag 2` is the configuration that is actually shipping.

    Without this, the +0.0023 DISTS quoted for rate-2 hold understates async, because it
    charges for the skipped frames and not for the delay.
    """
    n = len(x_d)
    if every <= 1 and lag <= 0:
        return x_d.copy(), R_d.copy(), scale_d.copy()
    if every <= 1:
        return _apply_lag(x_d.copy(), R_d.copy(), scale_d.copy(), lag)
    keys = list(range(0, n, every))
    if keys[-1] != n - 1:
        keys.append(n - 1)                   # always anchor the end

    xo = np.empty_like(x_d)
    Ro = np.empty_like(R_d)
    so = np.empty_like(scale_d)

    if lag > 0 and mode == "centred":
        raise SystemExit("--lag with --fill centred is meaningless: centred already looks "
                         "forward, which is the opposite of what lag models.")

    if mode == "centred":
        for a, b in zip(keys[:-1], keys[1:]):
            for i in range(a, b + 1):
                t = 0.0 if b == a else (i - a) / (b - a)
                xo[i] = (1 - t) * x_d[a] + t * x_d[b]
                so[i] = (1 - t) * scale_d[a] + t * scale_d[b]
                Ro[i] = nearest_rotation((1 - t) * R_d[a] + t * R_d[b])
        return xo, Ro, so

    if mode not in ("extrapolate", "hold"):
        raise ValueError(f"unknown fill mode {mode!r}")

    keyset = set(keys)
    prev_key = None          # the analysed frame before `last_key`
    last_key = None
    for i in range(n):
        if i in keyset:
            prev_key, last_key = last_key, i
            xo[i], Ro[i], so[i] = x_d[i], R_d[i], scale_d[i]
            continue
        a = last_key
        if a is None:                     # before the first analysed frame
            xo[i], Ro[i], so[i] = x_d[0], R_d[0], scale_d[0]
            continue
        if mode == "hold" or prev_key is None:
            xo[i], Ro[i], so[i] = x_d[a], R_d[a], scale_d[a]
            continue
        # first-order: continue the velocity measured over the last analysed gap
        gap = a - prev_key
        step = (i - a) / gap
        xo[i] = x_d[a] + step * (x_d[a] - x_d[prev_key])
        so[i] = scale_d[a] + step * (scale_d[a] - scale_d[prev_key])
        Ro[i] = nearest_rotation(R_d[a] + step * (R_d[a] - R_d[prev_key]))
    return _apply_lag(xo, Ro, so, lag)


def _lite_motion(path, device):
    """Build LiteMotion with the preset its checkpoint was TRAINED with.

    The preset lives at sd["args"]["preset"]. Both call sites used to guess
    ("preset" at top level, or sd["config"]["preset"]) and silently fall back to
    "wide" -- which worked only because the first two runs happened to be wide.
    The xl run then failed with a shape mismatch. Guessing is not allowed here:
    a wrong preset is either a crash or, worse, a silently different model.
    """
    import torch
    from lite.motion_lite import LiteMotion
    sd = torch.load(path, map_location=device, weights_only=False)
    preset = sd.get("args", {}).get("preset") or sd.get("config", {}).get("preset")
    if preset is None:
        raise SystemExit(f"{path}: no preset recorded in the checkpoint; refusing "
                         f"to guess one. Keys present: {sorted(sd)}")
    lm = LiteMotion(preset=preset).to(device).eval()
    lm.load_state_dict(sd["model"] if "model" in sd else sd)
    return lm, preset, sd.get("step", "?")


def _as_info(out, num_kp=21):
    """Flat motion-extractor output -> the dict Teacher.compose wants."""
    from src.utils.camera import headpose_pred_to_degree
    bs = out["kp"].shape[0]
    return {
        "pitch": headpose_pred_to_degree(out["pitch"])[:, None],
        "yaw": headpose_pred_to_degree(out["yaw"])[:, None],
        "roll": headpose_pred_to_degree(out["roll"])[:, None],
        "kp": out["kp"].view(bs, num_kp, 3),
        "exp": out["exp"].view(bs, num_kp, 3),
        "t": out["t"],
        "scale": out["scale"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2/last.pt")
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--rates", default="1,2,3,4")
    ap.add_argument("--max-videos", type=int, default=12)
    ap.add_argument("--frames-per-video", type=int, default=40,
                    help="CONSECUTIVE frames, not sampled: interpolation only means "
                         "anything on a real time sequence")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fill", default="extrapolate",
                    choices=["extrapolate", "hold", "centred"],
                    help="how the skipped frames are filled. extrapolate and hold are "
                         "causal and deployable; centred needs the next analysed frame "
                         "and is an upper bound only, not a live option")
    ap.add_argument("--lag", type=int, default=0,
                    help="Delay the filled code stream by this many frames, to model\n                         running the extractor OFF the render thread (lite/async_motion.py).\n                         There an analysis launched on frame a is not ready until a+L, so\n                         EVERY frame renders with a code at least L frames old, including\n                         the ones that triggered an analysis. Measured on the webapp the\n                         async extractor reached an analysis rate of 0.46, i.e. L~2.2,\n                         so --rates 2 --lag 2 is the shipping configuration. Not valid\n                         with --fill centred.")
    ap.add_argument("--motion", default=None,
                    help="LiteMotion checkpoint. Replaces the teacher's stored codes with "
                         "LiteMotion's, on the SAME consecutive frames and the same metric, "
                         "so distillation cost and scheduling cost are finally measured on "
                         "one basis. The source is still encoded by M, once.")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rates = [int(r) for r in args.rates.split(",")]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    boxes = dict(RegionLoss.DEFAULT_BOXES)

    split_path = os.path.join(args.data_root, "split.json")
    if not os.path.isfile(split_path):
        print(f"no {split_path}")
        return 2
    val = json.load(open(split_path))["val"][:args.max_videos]

    model, cfg, step = load_student(args.checkpoint, device)
    vgg = Vgg19Features(pretrained=True).to(device).eval()
    dists = None if DISTS is None else DISTS().to(device).eval()
    if dists is None:
        print(f"  DISTS unavailable ({_DISTS_ERR}); the remaining metrics correlate "
              f"0.52-0.80 with human judgement, so read the result cautiously.")

    lm = teach = None
    if args.motion:
        sys.path.insert(0, "/home/pasindu/LivePortrait-encodec")
        from teacher_pass import Teacher
        lm, _preset, _mstep = _lite_motion(args.motion, device)
        teach = Teacher(device=device)
        print(f"  codes from LiteMotion '{_preset}' {lm.num_params()/1e6:.2f} M "
              f"(step {_mstep}); source still encoded by M")

    print("=" * 76)
    print(f"MOTION EXTRACTOR RATE  |  {os.path.basename(os.path.dirname(args.checkpoint))}"
          f" step {step}")
    print(f"{len(val)} held-out videos, {args.frames_per_video} consecutive frames each")
    if args.lag:
        print(f"lag: {args.lag} frames -- models the extractor running OFF the render "
              f"thread, so every frame's code is at least {args.lag} frames old")
    print(f"fill mode: {args.fill}"
          + ("  (CAUSAL, deployable)" if args.fill in ("extrapolate", "hold")
             else "  (NOT deployable: needs the NEXT analysed frame, so it adds "
                  "latency -- upper bound only)"))
    print("=" * 76, flush=True)

    scorers = {r: Scorer(vgg, device, dists) for r in rates}
    kp_err = {r: [] for r in rates}
    n_frames = 0

    for vi, vid in enumerate(val):
        cd = os.path.join(args.data_root, "clips", vid)
        src_dir = os.path.join(cd, "pairs", "src0000")
        npz = os.path.join(src_dir, "motion.npz")
        if not os.path.isfile(npz):
            continue
        d = np.load(npz)
        src = cv2.cvtColor(cv2.imread(os.path.join(src_dir, "source.jpg")),
                           cv2.COLOR_BGR2RGB)
        src_t = torch.from_numpy(cv2.resize(src, (256, 256))).permute(2, 0, 1)[None]
        src_t = (src_t.float() / 255.).to(device)
        x_s = torch.from_numpy(d["x_s"])[None].to(device)
        R_s = torch.from_numpy(d["R_s"])[None].to(device)
        sc_s = torch.tensor([[float(d["scale_s"])]], device=device)
        with torch.no_grad():
            call = model.prepare_call(src_t, x_s)

        idx = d["driving_idx"]
        m = min(args.frames_per_video, len(idx))
        x_d, R_d = d["x_d"][:m], d["R_d"][:m]
        sc_d = np.asarray(d["scale_d"][:m], dtype=np.float64).reshape(-1)

        reals = []
        valid = []
        for j in range(m):
            rp = os.path.join(cd, "frames", f"{int(idx[j]):06d}.jpg")
            if not os.path.isfile(rp):
                continue
            r = cv2.cvtColor(cv2.imread(rp), cv2.COLOR_BGR2RGB)
            reals.append(cv2.resize(r, (args.size, args.size),
                                    interpolation=cv2.INTER_AREA))
            valid.append(j)
        if not valid:
            continue

        if lm is not None:
            # LiteMotion on every driving frame; M on the source only. Composed exactly as
            # teacher_pass.py composed the stored codes, so nothing but the extractor
            # changes. Done BEFORE the rate loop, so rate>1 then holds LiteMotion's codes.
            imgs = []
            for j in range(m):
                fp = os.path.join(cd, "frames", f"{int(idx[j]):06d}.jpg")
                im = cv2.cvtColor(cv2.imread(fp), cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
                imgs.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.)
            with torch.no_grad():
                si_info = _as_info({k: v.float() for k, v in teach.M(src_t).items()})
                xs_t = teach.transform_keypoint(si_info)
                outs = []
                for lo in range(0, m, 16):                 # chunked: 40 frames at 256
                    bt = torch.stack(imgs[lo:lo + 16]).to(device)
                    o = _as_info({k: v.float() for k, v in lm(bt).items()})
                    n = bt.shape[0]
                    sp = {k: (v.expand(n, *v.shape[1:]) if v.shape[0] == 1 else v)
                          for k, v in si_info.items()}
                    xd_b, Rd_b, sd_b = teach.compose(
                        sp, o, xs_t.expand(n, *xs_t.shape[1:]))
                    outs.append((xd_b.cpu().numpy(), Rd_b.cpu().numpy(),
                                 sd_b.cpu().numpy().reshape(-1)))
            x_d = np.concatenate([o[0] for o in outs]).astype(np.float32)
            R_d = np.concatenate([o[1] for o in outs]).astype(np.float32)
            sc_d = np.concatenate([o[2] for o in outs]).astype(np.float64)

        for rate in rates:
            xi, Ri, si = interpolate_motion(x_d, R_d, sc_d, rate, args.fill, args.lag)
            kp_err[rate].append(float(np.abs(xi - x_d).mean()) * args.size / 2)
            for k, j in enumerate(valid):
                with torch.no_grad():
                    pred = model(call["pyramid"], x_s,
                                 torch.from_numpy(xi[j])[None].float().to(device),
                                 R_s, torch.from_numpy(Ri[j])[None].float().to(device),
                                 sc_s, torch.tensor([[float(si[j])]], device=device),
                                 ref=call)
                out = (pred[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
                out = out.astype(np.uint8)
                if out.shape[0] != args.size:
                    out = cv2.resize(out, (args.size, args.size))
                scorers[rate].add(out, reals[k], boxes)
        n_frames += len(valid)
        print(f"  [{vi+1}/{len(val)}] {vid}  {len(valid)} frames", flush=True)

    res = {r: scorers[r].mean() for r in rates}
    base = res[rates[0]]

    print()
    print("=" * 76)
    hdr = f"{'M runs':>18} {'DISTS':>9} {'vs full':>9} {'eyes':>9} {'mouth':>9} {'kp px':>8}"
    print(hdr)
    print("-" * 76)
    for r in rates:
        v = res[r]
        label = "every frame" if r == 1 else \
            f"every {r}{ {2:'nd',3:'rd'}.get(r,'th') } frame".replace(" frame", " frame")
        dv = v.get("dists", float("nan"))
        delta = (dv - base.get("dists", dv))
        print(f"{label:>18} {dv:9.4f} {delta:+9.4f} "
              f"{v.get('eyes:dists', float('nan')):9.4f} "
              f"{v.get('mouth:dists', float('nan')):9.4f} "
              f"{np.mean(kp_err[r]):8.3f}")
    print("=" * 76)
    print("DISTS: lower is better. 'vs full' is the cost of interpolating, in DISTS.")
    print("'kp px': mean keypoint error from interpolation, in pixels at "
          f"{args.size} px.")
    print()
    print("Read this against tools/bench2050.py on the target machine: that one says")
    print("what each rate BUYS in frames per second, this one says what it COSTS.")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "frames": n_frames,
                       "rates": {str(r): res[r] for r in rates},
                       "kp_err_px": {str(r): float(np.mean(kp_err[r])) for r in rates}},
                      f, indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
