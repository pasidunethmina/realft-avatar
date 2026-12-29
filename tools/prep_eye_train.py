# coding: utf-8
"""Eye positions for the trainer's eye term (28 Dec 2026): MediaPipe on every whole-frame target t/<key>_f.jpg.

Writes <person>/eyes.json: key -> [x33, y33, x133, y133, x362, y362, x263, y263, ear_l, ear_r] in the 512 whole frame
(eye corners; 3D eye-aspect ratios as tools/eye_retarget.py). Run in the .venv-train env.

    python tools/prep_eye_train.py /home/pasindu/hdtf_realft [--procs 8]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), "/mnt/pasindu_drive/semface"]
EYE = {"l": (33, 133, (160, 144), (158, 153)), "r": (362, 263, (385, 380), (387, 373))}


def ear(p, a, b, q1, q2):
    return (np.linalg.norm(p[q1[0]] - p[q1[1]]) + np.linalg.norm(p[q2[0]] - p[q2[1]])) / max(2 * np.linalg.norm(p[a] - p[b]), 1e-6)


def person(d):
    import cv2
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="image", smoothing=False)
    out = {}
    for f in sorted((d / "t").glob("*_f.jpg")):
        bgr = cv2.imread(str(f))
        if bgr is None:
            continue
        res = tr.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 0)
        if res.landmarks is None or res.code.no_face:
            continue
        h, w = bgr.shape[:2]
        p = res.landmarks[:, :3] * (w, h, w)
        row = [float(v) for i in (33, 133, 362, 263) for v in p[i, :2]]
        out[f.name[:-6]] = row + [float(ear(p, *EYE["l"])), float(ear(p, *EYE["r"]))]
    tr.close()
    if out:
        (d / "eyes.json").write_text(json.dumps(out))
    return d.name, len(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="+", type=Path)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    people = [d for root in a.data for d in sorted(root.iterdir()) if (d / "samples.json").is_file() and (d / "t").is_dir()]
    t0 = time.time()
    with Pool(a.procs) as pool:
        got = list(pool.imap_unordered(person, people, chunksize=4))
    print(f"eye positions for {sum(n for _, n in got)} whole-frame targets of {sum(n > 0 for _, n in got)} people "
          f"in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
