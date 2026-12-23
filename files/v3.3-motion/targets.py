"""Collect loss-only landmarks on aligned training targets."""
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.tracker.mediapipe_tracker import MediaPipeTracker

root = Path.home() / "real_data/built/train"
out = Path.home() / "lite_runs/gaga3d_v33/targets"
out.mkdir(exist_ok=True)
indices = [33,159,133,145,362,386,263,374,78,82,13,312,308,317,14,87]
cv2.setNumThreads(1)
for clip in sorted(root.iterdir()):
    if not (clip / "params.npz").exists():
        continue
    path = out / (clip.name + ".npz")
    if path.exists():
        continue
    frames = np.load(clip / "params.npz")["source_frame"]
    points = np.full((len(frames), 16, 2), np.nan, np.float32)
    with MediaPipeTracker(mode="video", smoothing=False) as tracker:
        for i, frame in enumerate(frames):
            image = cv2.imread(str(clip / f"{i:04d}.jpg"))
            result = tracker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), round(frame*1000/25))
            if result.landmarks is not None and not result.code.no_face:
                points[i] = result.landmarks[indices, :2] * 2 - 1
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, source_frame=frames, points=points)
    tmp.replace(path)
    print(clip.name, np.isfinite(points).all(axis=(1,2)).sum(), flush=True)
