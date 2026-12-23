"""Self-reenactment check on an ordinary (non-studio) video: does the light receiver's real-frame
fine-tune carry over outside Ava-256?

The video's frame 0 is the reference photo; the video drives every arm (render.py on a one-camera
pseudo-bench, yaw 0 = the tracked head pose); each render is compared with the REAL video frame at
the same instant. Alignment as tools/compare_tracking.py: MediaPipe eye landmarks -> 192 px
similarity crop of each image independently, elliptical face mask. Frames where MediaPipe misses
a face in the real frame or any render are dropped. The first --skip frames (near the reference)
are not scored.

One person per video, so the CI is a block bootstrap over time (blocks of --block frames), not
over people: it says how stable the difference is within this clip, not across people.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0 \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/video_check.py \\
      ~/ava256/video_check/my_video my_video.mp4
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = ["/mnt/pasindu_drive/semface", str(ROOT)]
from semface.tracker.mediapipe_tracker import MediaPipeTracker  # noqa: E402
from lite.third_party.dists import DISTS  # noqa: E402

BANDS = [(0, 10), (10, 25), (25, 40), (40, 90)]
_c = np.indices((192, 192), dtype=np.float32)
MASK = np.clip((1 - np.sqrt(((_c[0] - 96) / 73) ** 2 + ((_c[1] - 96) / 70) ** 2)) * 12, 0, 1)[..., None]


def crops(path, want):
    """{frame index: 192 px aligned, masked crop} for frames in `want` where a face is found."""
    cap, tr, out = cv2.VideoCapture(str(path)), MediaPipeTracker(mode="image", smoothing=False), {}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            res = tr.process(rgb, round(i * 40))
            if res.landmarks is not None:
                h, w = rgb.shape[:2]
                lm = (res.landmarks[:, :2] * (w, h)).astype(np.float32)
                a, b = lm[[33, 263]]
                ax = b - a
                third = (a + b) / 2 + 0.5 * np.array([-ax[1], ax[0]], np.float32)
                T = cv2.getAffineTransform(np.float32([a, b, third]), np.float32([[51, 70], [141, 70], [96, 115]]))
                out[i] = np.rint(cv2.warpAffine(rgb, T, (192, 192)) * MASK).astype(np.uint8)
        i += 1
    tr.close(); cap.release()
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("video", type=Path)
    ap.add_argument("--skip", type=int, default=25)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--block", type=int, default=30)
    args = ap.parse_args()
    d = args.bench / "renders" / "v"
    drive = np.load(args.bench / "drive.npz")
    n = len(drive["pose"])
    want = set(range(args.skip, n, args.step))
    arms = {p.stem: p for p in sorted(d.glob("*.avi"))}
    real = crops(args.video, want)
    rend = {k: crops(p, want) for k, p in arms.items()}
    idx = sorted(set(real).intersection(*[set(v) for v in rend.values()]))
    print(f"{args.video.name}: scored {len(idx)} of {len(want)} frames (face found in all)")
    dev = "cuda:0"
    dists, lp = DISTS().eval().to(dev), lpips.LPIPS(net="alex", verbose=False).eval().to(dev)
    t = lambda imgs: torch.tensor(np.stack(imgs), device=dev).permute(0, 3, 1, 2).float() / 255
    sc = {}
    for k in arms:
        vals = []
        for lo in range(0, len(idx), 16):
            ii = idx[lo:lo + 16]
            a, b = t([real[i] for i in ii]), t([rend[k][i] for i in ii])
            vals += list(zip(dists(a, b, batch_average=False).flatten().tolist(),
                             lp(a, b, normalize=True).flatten().tolist()))
        sc[k] = np.array(vals)
    yaw = np.abs(drive["pose"][idx, 0])
    rng = np.random.default_rng(0)
    out = {"video": args.video.name, "frames": len(idx), "bands": {}}
    others = [k for k in arms if k != "gagavatar"]
    print("% vs GAGAvatar, DISTS / LPIPS [95% CI, block bootstrap over time]")
    for lo, hi in BANDS + [(0, 90)]:
        sel = np.nonzero((yaw >= lo) & (yaw < hi))[0]
        if len(sel) < 10:
            continue
        blocks = [sel[j:j + args.block // args.step] for j in range(0, len(sel), max(1, args.block // args.step))]
        row, cells = {"n": int(len(sel))}, []
        for k in others:
            cell = []
            for m in (0, 1):
                f = lambda s: 100 * (sc[k][s, m].sum() / sc["gagavatar"][s, m].sum() - 1)
                boots = [f(np.concatenate([blocks[q] for q in rng.integers(0, len(blocks), len(blocks))]))
                         for _ in range(2000)]
                ci = np.percentile(boots, [2.5, 97.5])
                cell.append([f(sel), *map(float, ci)])
            row[k] = cell
            cells.append(f"{k} {cell[0][0]:+5.1f} [{cell[0][1]:+5.1f},{cell[0][2]:+5.1f}] / "
                         f"{cell[1][0]:+5.1f} [{cell[1][1]:+5.1f},{cell[1][2]:+5.1f}]")
        out["bands"][f"{lo}-{hi}"] = row
        print(f"|yaw| {lo:>2}-{hi:<3} n={len(sel):>3}\n   " + "\n   ".join(cells))
    (args.bench / "video_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
