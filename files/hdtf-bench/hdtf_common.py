"""Shared by make_bench.py and tools/prep_hdtf.py: reference choice and head crop for an HDTF clip."""
import sys
import cv2
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.tracker.mediapipe_tracker import MediaPipeTracker  # noqa: E402


def read(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None


def choose_ref(path, seconds=10.0, every=5):
    """Most frontal frame (MediaPipe |yaw| + |pitch|) in the first `seconds`: (index, rgb, face centre x, y, face height)."""
    cap = cv2.VideoCapture(str(path)); fps = cap.get(5) or 25.0
    tr, best = MediaPipeTracker(mode="image", smoothing=False), None
    i = 0
    while i < int(seconds * fps):
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            res = tr.process(rgb, i * 40)
            if res.landmarks is not None:
                yaw, pitch = res.raw_pose[0], res.raw_pose[1]
                score = abs(float(yaw)) + abs(float(pitch))
                if best is None or score < best[0]:
                    h, w = rgb.shape[:2]
                    lm = res.landmarks[:, :2] * (w, h)
                    best = (score, i, rgb, float(lm[:, 0].mean()), float(lm[:, 1].mean()), float(np.ptp(lm[:, 1])))
        i += 1
    tr.close(); cap.release()
    if best is None:
        return None
    return best[1:]


def square_crop(h, w, cx, cy, face_h):
    """Square box around the head: side 3.2 face heights (head, hair, shoulders), clipped to the frame."""
    side = int(min(h, w, round(3.2 * face_h)))
    x0 = int(np.clip(round(cx - side / 2), 0, w - side)); y0 = int(np.clip(round(cy - 0.45 * side), 0, h - side))
    return x0, y0, side
