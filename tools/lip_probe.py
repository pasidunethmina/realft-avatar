# coding: utf-8
"""Where is mouth and eye opening lost? Real video -> FLAME driving codes -> rendered video.

For each bench folder: run MediaPipe on the real clip and on each rendered video, and read the FLAME mesh's own
landmarks from drive.npz (face_landmarks: 68-point eyes, inner lips, brows, projected). Aperture = opening /
width, per frame, for the mouth (inner lips) and both eyes. Reports, against the real clip: correlation, and the
amplitude ratio (std of the aperture trace / std of the real trace). Run in the .venv-train env.

    python tools/lip_probe.py BENCH [BENCH ...] --arms gagavatar,ours_r15 [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), "/mnt/pasindu_drive/semface"]

MP_PAIRS = {"mouth": (13, 14, 78, 308), "eye_l": (159, 145, 33, 133), "eye_r": (386, 374, 362, 263)}
# drive.npz face_landmarks = 68-point indices (36, 37, 39, 41, 42, 43, 45, 47, 60..67, 19, 21, 22, 24)
FL_PAIRS = {"mouth": (10, 14, 8, 12), "eye_l": (1, 3, 0, 2), "eye_r": (5, 7, 4, 6)}


def ratio(p, top, bottom, left, right):
    return np.linalg.norm(p[..., top, :] - p[..., bottom, :], axis=-1) / np.maximum(
        np.linalg.norm(p[..., left, :] - p[..., right, :], axis=-1), 1e-6)


def mp_apertures(video, n_max=None):
    import cv2
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="video", smoothing=False)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out, i = [], 0
    while n_max is None or i < n_max:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = tr.process(rgb, int(round(1000.0 * i / fps)))
        if res.landmarks is None or res.code.no_face:
            out.append([np.nan] * 3)
        else:
            p = res.landmarks[:, :2] * (rgb.shape[1], rgb.shape[0])
            out.append([ratio(p, *MP_PAIRS[k]) for k in MP_PAIRS])
        i += 1
    cap.release()
    tr.close()
    return np.asarray(out, np.float64)


def compare(x, ref):
    n = min(len(x), len(ref))
    x, ref = x[:n], ref[:n]
    ok = np.isfinite(x) & np.isfinite(ref)
    if ok.sum() < 10:
        return dict(corr=float("nan"), amp=float("nan"), n=int(ok.sum()))
    a, b = x[ok], ref[ok]
    return dict(corr=float(np.corrcoef(a, b)[0, 1]), amp=float(a.std() / max(b.std(), 1e-9)), n=int(ok.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--arms", default="gagavatar,ours_r15")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    allres = {}
    for b in a.benches:
        z = np.load(b / "drive.npz")
        fl = z["face_landmarks"].astype(np.float64)
        flame = np.stack([ratio(fl, *FL_PAIRS[k]) for k in FL_PAIRS], 1)
        flame[~z["face"].astype(bool)] = np.nan
        real = mp_apertures(b / "clip.mp4", n_max=len(flame))
        res = {"flame": {}}
        for j, k in enumerate(MP_PAIRS):
            res["flame"][k] = compare(flame[:, j], real[:, j])
        for arm in arms:
            v = b / "renders" / "v" / f"{arm}.avi"
            if not v.is_file():
                continue
            rend = mp_apertures(v, n_max=len(real))
            res[arm] = {k: compare(rend[:, j], real[:, j]) for j, k in enumerate(MP_PAIRS)}
        allres[b.name] = res
        print(f"{b.name}: {len(real)} frames", flush=True)
        for stage, d in res.items():
            print(f"  {stage:12s} " + "  ".join(f"{k} corr {v['corr']:+.2f} amp {v['amp']:.2f}" for k, v in d.items()), flush=True)
    stages = sorted({s for r in allres.values() for s in r}, key=lambda s: (s != "flame", s))
    print(f"\nmean over {len(allres)} clips (amp = std of the aperture trace / the real clip's; 1.00 = full motion)")
    for s in stages:
        row = []
        for k in MP_PAIRS:
            c = [r[s][k]["corr"] for r in allres.values() if s in r]
            m = [r[s][k]["amp"] for r in allres.values() if s in r]
            row.append(f"{k} corr {np.nanmean(c):+.2f} amp {np.nanmean(m):.2f}")
        print(f"  {s:12s} " + "  ".join(row))
    if a.json:
        a.json.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
