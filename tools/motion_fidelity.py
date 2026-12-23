"""Measure motion fidelity: does the render move as much as the real face did?

Why this exists
---------------
Per-frame perceptual metrics -- DISTS, LPIPS, VGG, PSNR -- cannot tell an accurate
render from a damped one. A model that hedges (renders something near-neutral and
barely moves) avoids large errors and so scores well, while a model that attempts the
real expression and sometimes overshoots is punished for trying. Averaged over a clip
the hedging model wins the number and loses the viewer.

Measured on `my_video_fixed.mp4`, 260 frames (UPGRADE_PLAN.md 6.6):

    per-frame LPIPS      mean    median     p90
    ours                0.1207  0.1195   0.1573
    LivePortrait        0.1373  0.1210   0.2335

Tied on a typical frame. Our whole mean advantage is the teacher's tail, and the
teacher is in fact better on 36% of frames. Meanwhile:

    frame-to-frame motion, as a fraction of the real face
                     teacher          ours
                 phone   HDTF   phone   HDTF
    whole        0.45x  0.40x   0.75x  0.82x
    eyes         1.26x  1.29x   0.76x  0.77x
    mouth        0.83x  1.00x   0.58x  0.72x

Eye motion lands at 0.76x and 0.77x on two clips from different distributions. No
per-frame metric charges for that, so this script does. (HDTF = demo_mceachin.mp4,
in distribution; phone = my_video_fixed.mp4, out of it.)

This is the acceptance test for the 6.6 motion-fidelity objective. Target the eye and
mouth ratios at 0.9-1.1x with whole-frame LPIPS not regressing more than ~0.005. A run
that improves LPIPS while the ratios stay near 0.6x has made the model worse and the
metric better.

Input
-----
A comparison video from `render_video.py --compare`: three panels side by side,
`truth | teacher | ours`. Pass `--panels truth,ours` for a two-panel file. The leftmost
panel must be the real frame -- every ratio is relative to it, so self-reenactment is
required for this measurement to mean anything.

Two measurements, deliberately separate
---------------------------------------
`step`/`jitter` are pixel statistics over region boxes: cheap, every frame, catches
damping. `eye open`/`lip open` are landmark ratios: slow, sampled, and catch a constant
expression offset that damping statistics cannot see -- a face can move the right amount
while sitting at the wrong aperture. The student shows both: motion damped to ~0.76x, and
the eyes held 1.10-1.20x too wide on both clips.

The aperture ratios need a real baseline to mean anything, and the script says so when
they do not: see MIN_APERTURE. The lip ratio on a clip whose subject keeps their mouth
shut is arithmetic on noise, and it produced a confident, wrong "0.43x too closed" before
a second clip (a talking one) returned 1.24x for the same model.

Caveat: two clips, two people. The motion ratios agree across a distribution shift, which
is why they are trusted here; the aperture ratios did not. Run this on several clips
before treating any single number as the model's.
"""
import argparse
import json
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/pasindu/Lightweight model")
sys.path.insert(0, "/home/pasindu/LivePortrait-encodec")
from lite.losses import RegionLoss  # noqa: E402

TARGET_LO, TARGET_HI = 0.9, 1.1
# below this the real face barely moved the feature, so the aperture ratio is noise
MIN_APERTURE = 0.05


def prep(bgr, dev, min_side=128):
    """BGR uint8 -> 1,3,H,W in [0,1] on dev, enlarged if the crop is too small.

    LPIPS runs an AlexNet pyramid; a region box below ~128 px loses whole stages of it
    and the number stops being comparable to a whole-frame one.
    """
    if min(bgr.shape[:2]) < min_side:
        s = min_side / min(bgr.shape[:2])
        bgr = cv2.resize(bgr, (int(bgr.shape[1] * s), int(bgr.shape[0] * s)),
                         interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]
    return t.float().to(dev) / 255.0


def boxes_for(h, w):
    """Region boxes in pixels. Always from RegionLoss, never restated by hand.

    Hand-written box fractions have silently broken three separate measurements in this
    project -- an eye box that sat on the forehead reversed a reported conclusion.
    """
    bx = {"whole": (0, h, 0, w)}
    for name, (y0, y1, x0, x1) in RegionLoss.DEFAULT_BOXES.items():
        bx[name] = (int(y0 * h), int(y1 * h), int(x0 * w), int(x1 * w))
    return bx


def read_panels(path, names):
    """Split every frame of a side-by-side comparison video into its panels."""
    cap = cv2.VideoCapture(path)
    seq = {n: [] for n in names}
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        w = fr.shape[1] // len(names)
        for i, n in enumerate(names):
            seq[n].append(fr[:, i * w:(i + 1) * w])
    cap.release()
    if not seq[names[0]]:
        raise SystemExit(f"no frames decoded from {path}")
    return seq


def motion(seq, names, truth):
    """step, jitter and step-as-a-fraction-of-truth, per region per stream.

    step   = mean |x_t - x_{t-1}|        how much it moves
    jitter = mean |x_t - 2x_{t-1} + x_{t-2}|   how much that movement reverses

    Both on raw pixels. A low step with a low jitter is a smooth, damped face; a low
    step with a high jitter is a still face with noise on it. Only the ratio of step to
    truth's step answers "does it move enough", which is the question here.
    """
    h, w = seq[truth][0].shape[:2]
    out = {}
    for region, (y0, y1, x0, x1) in boxes_for(h, w).items():
        base = None
        out[region] = {}
        for who in names:
            a = np.stack([f[y0:y1, x0:x1].astype(np.float32) for f in seq[who]])
            step = float(np.mean(np.abs(np.diff(a, axis=0))))
            jit = float(np.mean(np.abs(a[2:] - 2 * a[1:-1] + a[:-2])))
            if who == truth:
                base = step
            out[region][who] = {
                "step": step,
                "jitter": jit,
                "jit_per_step": jit / max(step, 1e-9),
                "vs_truth": step / max(base, 1e-9),
            }
    return out


def perframe_lpips(seq, names, truth, dev, net):
    """Per-frame LPIPS of each stream against the real frame, whole and per region.

    Kept here alongside the motion numbers on purpose: the point of this script is the
    contrast between the two, and reporting the ratios without the score they contradict
    invites someone to re-derive the wrong conclusion.
    """
    import lpips as lp_pkg
    lp = lp_pkg.LPIPS(net=net, verbose=False).to(dev).eval()
    h, w = seq[truth][0].shape[:2]
    bx = boxes_for(h, w)
    others = [n for n in names if n != truth]
    acc = {f"{who}:{r}": [] for who in others for r in bx}
    with torch.no_grad():
        for i in range(len(seq[truth])):
            for who in others:
                for r, (y0, y1, x0, x1) in bx.items():
                    a = prep(seq[truth][i][y0:y1, x0:x1], dev)
                    b = prep(seq[who][i][y0:y1, x0:x1], dev)
                    acc[f"{who}:{r}"].append(float(lp(a, b, normalize=True)))
    return acc


def expression(seq, names, truth, every):
    """Eye- and lip-open ratios from landmarks, sampled every `every` frames.

    Catches what the pixel statistics cannot: a constant aperture offset. The ratios are
    scale-invariant, so they compare across panels of different crops.

    Needs the LivePortrait cropper, which runs a detector per call -- hence sampling.
    """
    from src.config.crop_config import CropConfig
    from src.utils.cropper import Cropper
    from src.utils.retargeting_utils import calc_eye_close_ratio, calc_lip_close_ratio

    cfg = CropConfig()
    cr = Cropper(crop_cfg=cfg)
    vals = {n: {"eye": [], "lip": []} for n in names}
    for i in range(0, len(seq[truth]), every):
        for who in names:
            rgb = cv2.cvtColor(seq[who][i], cv2.COLOR_BGR2RGB)
            info = cr.crop_source_image(rgb, cfg)
            if not info or "lmk_crop" not in info:
                continue
            l = info["lmk_crop"][None]
            vals[who]["eye"].append(float(np.mean(calc_eye_close_ratio(l))))
            vals[who]["lip"].append(float(calc_lip_close_ratio(l)[0, 0]))
    out = {}
    te = np.mean(vals[truth]["eye"]) if vals[truth]["eye"] else float("nan")
    tl = np.mean(vals[truth]["lip"]) if vals[truth]["lip"] else float("nan")
    # A ratio against a near-zero baseline is noise. On a clip where the subject barely
    # opens their mouth the truth lip-open ratio was 0.017; a render at 0.007 is a
    # trivial absolute difference that reads as "0.43x too closed", and on a talking clip
    # (truth 0.148) the same model measured 1.24x. The ratio is only meaningful when the
    # real face actually did the thing being measured.
    out["_baseline"] = {"eye_open": float(te), "lip_open": float(tl),
                        "eye_usable": bool(te >= MIN_APERTURE),
                        "lip_usable": bool(tl >= MIN_APERTURE)}
    for who in names:
        if not vals[who]["eye"]:
            continue
        e, l = np.mean(vals[who]["eye"]), np.mean(vals[who]["lip"])
        out[who] = {"eye_open": float(e), "lip_open": float(l),
                    "eye_vs_truth": float(e / te), "lip_vs_truth": float(l / tl),
                    "n_sampled": len(vals[who]["eye"])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="side-by-side comparison video from render_video.py --compare")
    ap.add_argument("--panels", default="truth,teacher,ours",
                    help="panel names left to right; the first must be the real frame")
    ap.add_argument("--no-lpips", action="store_true",
                    help="skip the per-frame scores and report motion only")
    ap.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"])
    ap.add_argument("--expression-every", type=int, default=10,
                    help="landmark sampling interval; 0 disables the aperture check")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    names = [p.strip() for p in args.panels.split(",")]
    truth = names[0]
    seq = read_panels(args.video, names)
    n = len(seq[truth])
    print(f"{args.video}\n{n} frames, {len(names)} panels: {' | '.join(names)}\n")

    mo = motion(seq, names, truth)
    print("MOTION   step = how much it moves, jitter = how much that movement reverses")
    print(f"{'region':8}{'stream':10}{'step':>9}{'jitter':>9}{'jit/step':>10}{'vs truth':>10}")
    for region, per in mo.items():
        for i, who in enumerate(names):
            d = per[who]
            print(f"{region if i == 0 else '':8}{who:10}{d['step']:9.3f}{d['jitter']:9.3f}"
                  f"{d['jit_per_step']:10.2f}{d['vs_truth']:9.2f}x")
        print("-" * 56)

    res = {"video": args.video, "frames": n, "panels": names, "motion": mo}

    if args.expression_every > 0:
        ex = expression(seq, names, truth, args.expression_every)
        res["expression"] = ex
        base = ex["_baseline"]
        print(f"\nAPERTURE  a constant offset the motion statistics cannot see")
        print(f"{'stream':10}{'eye open':>10}{'vs truth':>10}{'lip open':>10}{'vs truth':>10}")
        for who in names:
            if who not in ex:
                continue
            d = ex[who]
            print(f"{who:10}{d['eye_open']:10.3f}{d['eye_vs_truth']:9.2f}x"
                  f"{d['lip_open']:10.3f}{d['lip_vs_truth']:9.2f}x")
        for feat in ("eye", "lip"):
            if not base[f"{feat}_usable"]:
                print(f"  ! {feat}-open baseline is only {base[f'{feat}_open']:.3f} -- the real"
                      f" face barely moved it, so the {feat} ratios above are NOISE, not a"
                      f" defect. Measure on a clip where it does.")

    if not args.no_lpips:
        acc = perframe_lpips(seq, names, truth, args.device, args.lpips_net)
        others = [x for x in names if x != truth]
        res["lpips"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                            "p90": float(np.percentile(v, 90)),
                            "p99": float(np.percentile(v, 99)),
                            "max": float(np.max(v))} for k, v in acc.items()}
        print(f"\nLPIPS     the metric that cannot see the above. "
              f"mean hides the tail, median is the typical frame")
        print(f"{'stream':18}{'mean':>9}{'median':>9}{'p90':>9}{'p99':>9}{'max':>9}")
        for k in sorted(acc):
            d = res["lpips"][k]
            print(f"{k:18}{d['mean']:9.4f}{d['median']:9.4f}{d['p90']:9.4f}"
                  f"{d['p99']:9.4f}{d['max']:9.4f}")
        if len(others) == 2:
            a = np.array(acc[f"{others[1]}:whole"])
            b = np.array(acc[f"{others[0]}:whole"])
            better = int((b < a).sum())
            res["frames_where_first_better"] = better
            print(f"\nframes where {others[0]} beats {others[1]}: {better}/{n} "
                  f"({100 * better / n:.0f}%)  -- a mean over frames hides this")

    # acceptance, against 6.6's target
    print(f"\nACCEPTANCE  6.6 targets eye and mouth motion at "
          f"{TARGET_LO}-{TARGET_HI}x of truth")
    ok = True
    for region in ("eyes", "mouth"):
        for who in names[1:]:
            r = mo[region][who]["vs_truth"]
            hit = TARGET_LO <= r <= TARGET_HI
            if who == names[-1] and not hit:
                ok = False
            print(f"  {region:6} {who:10}{r:6.2f}x  "
                  f"{'in range' if hit else ('DAMPED' if r < TARGET_LO else 'OVERDRIVEN')}")
    res["acceptance_pass"] = ok
    print(f"\n{'PASS' if ok else 'FAIL'} for {names[-1]}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
