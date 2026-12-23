#!/usr/bin/env python
"""Choose a demo source frame and driving clip on measurements, not on luck.

`render_video.py --source some.mp4` takes literally frame 0. That frame is whatever
the encoder happened to put first: a blink, a mid-word mouth, a motion-blurred turn.
Everything downstream inherits it, because the reference face is encoded once and
reused for every output frame. A bad reference looks exactly like a bad renderer.

This ranks frames instead. For a SOURCE it wants:

    eyes open        measured, not guessed -- LivePortrait's own eye-close ratio
    mouth closed     a reference caught mid-vowel bakes that vowel into every frame
    frontal          |yaw|, |pitch|, |roll| small; a profile reference has no second
                     cheek to warp from, so the renderer has to invent one
    sharp            Laplacian variance, used here only to rank frames of the SAME
                     face at the SAME scale, which is the one job it is honest at

For a DRIVING clip it wants the opposite -- motion to track:

    blinks           eye ratio must actually dip; a clip with no blink cannot show
                     whether eyes are rendered well
    speech           lip ratio must vary; a closed mouth for 10 s proves nothing
    stays frontal    large head turns make the comparison about the cropper

Usage:
    python tools/pick_demo.py --n-frames 20 --top 6
    python tools/pick_demo.py --video ChrisCoons_0 --save-source /tmp/src.jpg
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
LP_ROOT = "/home/pasindu/LivePortrait-encodec"
sys.path.insert(0, PROJ)
sys.path.insert(0, LP_ROOT)

import cv2  # noqa: E402

from src.utils.camera import get_rotation_matrix  # noqa: E402
from src.utils.retargeting_utils import (calc_eye_close_ratio,  # noqa: E402
                                         calc_lip_close_ratio)

sys.path.insert(0, HERE)
from teacher_pass import Teacher  # noqa: E402


def sample_indices(n_total, n_want):
    """Evenly spaced across the WHOLE video, not the first few seconds."""
    if n_total <= n_want:
        return list(range(n_total))
    return [int(round(i)) for i in np.linspace(0, n_total - 1, n_want)]


def scan_video(path, cropper, crop_cfg, teacher, n_frames):
    """Measure n_frames spread over the video. Returns a list of per-frame dicts."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = []
    for idx in sample_indices(total, n_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        info = cropper.crop_source_image(rgb, crop_cfg)
        if info is None or "lmk_crop" not in info:
            continue
        lmk = info["lmk_crop"][None]                   # 1,203,2
        eye = float(np.mean(calc_eye_close_ratio(lmk)))
        lip = float(calc_lip_close_ratio(lmk)[0, 0])
        crop = info["img_crop_256x256"]
        grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        sharp = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        kp = teacher.kp_info(teacher.prepare(crop))
        ang = [float(kp[k].reshape(-1)[0]) for k in ("pitch", "yaw", "roll")]
        out.append({"frame": idx, "t": idx / fps, "eye": eye, "lip": lip,
                    "sharp": sharp, "pitch": ang[0], "yaw": ang[1], "roll": ang[2],
                    "crop": crop})
    cap.release()
    return out


def z(vals):
    """Standardise, tolerating a constant column."""
    a = np.asarray(vals, dtype=np.float64)
    s = a.std()
    return np.zeros_like(a) if s < 1e-9 else (a - a.mean()) / s


def score_source(frames):
    """Rank frames as a reference face. Higher is better.

    Pass EVERY candidate frame from EVERY video at once. Scoring each video separately
    and then comparing the winners does not work: a z-score says "good for this face",
    so the best frame of a blurry clip and the best of a sharp one both score about the
    same. Done that way the ranking put a frame with tilt 11.0 and sharpness 182 above
    one with tilt 2.1 and sharpness 1634.
    """
    # Eyes: TYPICAL-open, not widest. Maximising eye openness picks the one frame
    # where the subject's eyes are at their widest, and the renderer transfers
    # expression relative to the reference -- so that frame's stare is baked into
    # every rendered frame after it. Measured on a phone clip: a reference at the
    # clip's maximum (0.511) rendered eyes 1.53x too wide, while a typical frame
    # (0.347) gave 1.13x and cut eye LPIPS from 0.1385 to 0.0894.
    # How open the reference's eyes are propagates almost proportionally into every
    # rendered frame. Measured on one 10 s phone clip whose real eye openness averaged
    # 0.318:
    #     reference 0.511 -> rendered 1.53x too wide, eyes LPIPS 0.1385
    #     reference 0.420 -> 1.20x, 0.0890
    #     reference 0.347 -> 1.13x, 0.0894
    # So the reference wants the clip's TYPICAL openness, which is the median. A blink
    # is brief enough that it never drags the median down to blink level.
    # Caveat: the three points above are one video. The median is chosen because it is
    # the principled target -- the reference should represent the neutral face -- not
    # because it was tuned.
    ev = np.array([f["eye"] for f in frames], dtype=np.float64)
    target = float(np.median(ev))
    eye = -z(np.abs(ev - target))                # closer to typical-open is better
    lip = z([f["lip"] for f in frames])          # closed mouth: want low
    sharp = z([np.log1p(f["sharp"]) for f in frames])   # log: sharpness spans 45..1634
    tilt = z([abs(f["pitch"]) + abs(f["yaw"]) + abs(f["roll"]) for f in frames])
    return 1.0 * eye - 0.8 * lip + 0.7 * sharp - 1.0 * tilt


def summarise_driving(frames):
    """How much there is to track in this clip."""
    eye = np.array([f["eye"] for f in frames])
    lip = np.array([f["lip"] for f in frames])
    tilt = np.array([abs(f["pitch"]) + abs(f["yaw"]) + abs(f["roll"]) for f in frames])
    # A blink is a dip well below this face's own open-eye level, not an absolute value:
    # eyelid geometry differs between people, so a fixed threshold would just rank faces.
    thr = np.median(eye) - 0.5 * (np.median(eye) - eye.min() + 1e-9)
    return {"eye_var": float(eye.std()), "lip_var": float(lip.std()),
            "blink_frac": float(np.mean(eye < thr)), "tilt_mean": float(tilt.mean()),
            "tilt_max": float(tilt.max())}


def scan_dense(path, cropper, crop_cfg, fps):
    """Eye and lip ratios at `fps` across the whole clip. No motion extractor: this
    runs on every frame, and the angles are not needed to find a lively window."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return [], 25.0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    out, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            info = cropper.crop_source_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                             crop_cfg)
            if info is not None and "lmk_crop" in info:
                lmk = info["lmk_crop"][None]
                out.append({"t": i / src_fps,
                            "eye": float(np.mean(calc_eye_close_ratio(lmk))),
                            "lip": float(calc_lip_close_ratio(lmk)[0, 0])})
        i += 1
    cap.release()
    return out, src_fps


def best_window(samples, seconds, top=5):
    """The `seconds`-long window with the most eye and mouth movement in it.

    Scored on blinks and on lip variation inside the window. A window is only useful
    for judging a renderer if the face actually does something during it.
    """
    if not samples:
        return []
    eye = np.array([s["eye"] for s in samples])
    lip = np.array([s["lip"] for s in samples])
    t = np.array([s["t"] for s in samples])
    thr = np.median(eye) - 0.5 * (np.median(eye) - eye.min() + 1e-9)
    closed = eye < thr
    res = []
    for i in range(len(t)):
        sel = (t >= t[i]) & (t < t[i] + seconds)
        if sel.sum() < 4 or t[sel][-1] - t[i] < seconds * 0.8:
            continue
        # count blink ONSETS, not closed frames: one long blink is not three blinks
        c = closed[sel].astype(int)
        blinks = int(np.sum((c[1:] == 1) & (c[:-1] == 0))) + int(c[0])
        res.append({"start": float(t[i]), "blinks": blinks,
                    "lip_var": float(lip[sel].std()),
                    "eye_var": float(eye[sel].std())})
    if not res:
        return []
    bz = z([r["blinks"] for r in res])
    lz = z([r["lip_var"] for r in res])
    ez = z([r["eye_var"] for r in res])
    for r, sv in zip(res, 1.0 * bz + 1.0 * lz + 0.5 * ez):
        r["score"] = float(sv)
    res.sort(key=lambda r: -r["score"])
    # keep the top windows but do not report near-duplicates of the same moment
    keep = []
    for r in res:
        if all(abs(r["start"] - k["start"]) > seconds * 0.5 for k in keep):
            keep.append(r)
        if len(keep) >= top:
            break
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/mnt/pasindu_drive/hdtf_raw")
    ap.add_argument("--split", default="/mnt/pasindu_drive/lite_data/split.json")
    ap.add_argument("--which", default="val", help="split key to scan")
    ap.add_argument("--video", default=None,
                    help="scan only this clip name (skips the survey)")
    ap.add_argument("--n-frames", type=int, default=20,
                    help="frames sampled per video, spread over its whole length")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--save-source", default=None,
                    help="write the best source frame here as a 512 px jpg")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--window", type=float, default=None,
                    help="with --video: find the best driving window of this many "
                         "seconds, scanned densely")
    ap.add_argument("--window-fps", type=float, default=5.0)
    args = ap.parse_args()

    names = ([args.video] if args.video
             else json.load(open(args.split))[args.which])

    from src.config.crop_config import CropConfig
    from src.utils.cropper import Cropper
    crop_cfg = CropConfig()
    cropper = Cropper(crop_cfg=crop_cfg)

    if args.window:
        if not args.video:
            print("--window needs --video")
            return 2
        path = os.path.join(args.raw_dir, args.video + ".mp4")
        samples, _ = scan_dense(path, cropper, crop_cfg, args.window_fps)
        wins = best_window(samples, args.window, top=5)
        if not wins:
            print(f"no usable {args.window:.0f}s window in {args.video}")
            return 1
        print(f"\n{args.video}: {len(samples)} frames sampled at "
              f"{args.window_fps:g} fps")
        print(f"\nbest {args.window:.0f}s driving windows")
        print("-" * 56)
        print(f"{'start':>9}{'score':>8}{'blinks':>8}{'lip var':>10}{'eye var':>10}")
        for w in wins:
            print(f"{w['start']:8.1f}s{w['score']:8.2f}{w['blinks']:8d}"
                  f"{w['lip_var']:10.4f}{w['eye_var']:10.4f}")
        print("-" * 56)
        print(f"use: --driving-start {wins[0]['start']:.1f}")
        return 0

    import torch
    teacher = Teacher(torch.device(args.device), half=True)

    rows, every_frame = [], []
    for i, name in enumerate(names, 1):
        path = os.path.join(args.raw_dir, name + ".mp4")
        if not os.path.isfile(path):
            print(f"  [{i}/{len(names)}] {name}: missing")
            continue
        fr = scan_video(path, cropper, crop_cfg, teacher, args.n_frames)
        if len(fr) < 4:
            print(f"  [{i}/{len(names)}] {name}: only {len(fr)} usable frames")
            continue
        for f in fr:
            f["clip"] = name
        every_frame.extend(fr)
        rows.append({"name": name, "path": path, "n": len(fr),
                     **summarise_driving(fr)})
        print(f"  [{i}/{len(names)}] {name}: {len(fr)} frames", flush=True)

    if not rows:
        print("nothing usable")
        return 1

    # One global ranking over every candidate frame in the scan.
    gsc = score_source(every_frame)
    for f, sv in zip(every_frame, gsc):
        f["score"] = float(sv)
    every_frame.sort(key=lambda f: -f["score"])
    by_clip = {}
    for f in every_frame:
        by_clip.setdefault(f["clip"], f)       # first seen = that clip's best
    for r in rows:
        f = by_clip.get(r["name"])
        if f is None:
            continue
        r.update({"best_source_score": f["score"], "best_source_frame": f["frame"],
                  "best_source_t": f["t"], "best_eye": f["eye"], "best_lip": f["lip"],
                  "best_sharp": f["sharp"],
                  "best_tilt": abs(f["pitch"]) + abs(f["yaw"]) + abs(f["roll"]),
                  "_crop": f["crop"]})

    # ---- the driving clip: most to track, while staying frontal ----------------
    eyev = z([r["eye_var"] for r in rows])
    lipv = z([r["lip_var"] for r in rows])
    blink = z([r["blink_frac"] for r in rows])
    tilt = z([r["tilt_max"] for r in rows])
    drive = 1.0 * blink + 1.0 * lipv + 0.5 * eyev - 0.8 * tilt
    for r, s in zip(rows, drive):
        r["drive_score"] = float(s)

    print("\n" + "=" * 92)
    print("DRIVING clips -- ranked by how much eye and mouth motion there is to track")
    print("=" * 92)
    print(f"{'clip':30}{'score':>7}{'blink%':>8}{'lip var':>9}{'eye var':>9}"
          f"{'tilt max':>10}")
    print("-" * 92)
    for r in sorted(rows, key=lambda r: -r["drive_score"])[:args.top]:
        print(f"{r['name']:30}{r['drive_score']:7.2f}{100*r['blink_frac']:8.0f}"
              f"{r['lip_var']:9.4f}{r['eye_var']:9.4f}{r['tilt_max']:10.3f}")

    print("\n" + "=" * 92)
    print("SOURCE frames -- ranked as a reference face (eyes open, mouth shut, "
          "frontal, sharp)")
    print("=" * 92)
    print(f"{'clip':30}{'score':>7}{'at':>8}{'eye':>8}{'lip':>8}{'sharp':>9}{'tilt':>8}")
    print("-" * 92)
    best_rows = sorted([r for r in rows if "best_source_score" in r],
                       key=lambda r: -r["best_source_score"])
    for r in best_rows[:args.top]:
        print(f"{r['name']:30}{r['best_source_score']:7.2f}"
              f"{r['best_source_t']:7.1f}s{r['best_eye']:8.3f}{r['best_lip']:8.3f}"
              f"{r['best_sharp']:9.1f}{r['best_tilt']:8.3f}")
    print("-" * 92)
    print("eye: higher = more open. lip: lower = more closed. tilt: |pitch|+|yaw|+|roll|.")
    print("Scores are standardised across every frame in this scan, so they rank "
          "globally;\nthey do not measure. One row per clip: that clip's best frame.")
    print(f"\nBEST OVERALL: {best_rows[0]['name']} @ "
          f"{best_rows[0]['best_source_t']:.1f}s "
          f"(frame {best_rows[0]['best_source_frame']})")

    if args.save_source:
        r = best_rows[0]
        crop = cv2.resize(r["_crop"], (512, 512), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(args.save_source, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 98])
        print(f"\nwrote {args.save_source}  ({r['name']} @ {r['best_source_t']:.1f}s)")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump([{k: v for k, v in r.items() if not k.startswith("_")}
                       for r in rows], fh, indent=1)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
