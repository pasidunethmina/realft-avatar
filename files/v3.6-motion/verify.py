"""Verify decoded pixels and create an unscored MP4 for side-by-side review."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from screen import CLIPS, OUT, FILES, inputs, transfer


def verify(clip):
    drive, _, original = inputs(clip)
    paths = [original, FILES / "v3.5-motion/videos" / f"{clip}-control.mp4",
             OUT / f"{clip}-v28.avi", OUT / f"{clip}-blend.avi"]
    streams = [cv2.VideoCapture(str(path)) for path in paths]
    with np.load(drive) as data:
        points, valid, fps = data["face_landmarks"], data["face"], float(data["fps"])
    preview = cv2.VideoWriter(str(OUT / f"{clip}-comparison.mp4"),
                              cv2.VideoWriter_fourcc(*"mp4v"), fps, (1024, 512))
    if not preview.isOpened():
        raise RuntimeError("Preview writer failed")
    areas = []
    try:
        for i, landmarks in enumerate(points):
            base, donor, control, blend = [stream.read()[1] for stream in streams]
            if any(frame is None for frame in (base, donor, control, blend)):
                raise ValueError(f"Missing frame {clip} {i}")
            expected = transfer(base, donor, landmarks) if valid[i] else base
            if not np.array_equal(base, control) or not np.array_equal(expected, blend):
                raise ValueError(f"Lossless check failed {clip} {i}")
            changed = np.any(blend != base, axis=2)
            areas.append(changed.mean())
            panel = np.hstack((control, blend))
            for x, label in ((16, "v2.8"), (528, "Local lip blend")):
                cv2.putText(panel, label, (x, 32), cv2.FONT_HERSHEY_SIMPLEX, .72, (0,0,0), 4, cv2.LINE_AA)
                cv2.putText(panel, label, (x, 32), cv2.FONT_HERSHEY_SIMPLEX, .72, (255,255,255), 1, cv2.LINE_AA)
            preview.write(panel)
        if any(stream.read()[0] for stream in streams):
            raise ValueError("Unexpected trailing frames")
    finally:
        for stream in streams:
            stream.release()
        preview.release()
    print(clip, len(points), "mean changed pixels %", 100*np.mean(areas), flush=True)


if __name__ == "__main__":
    for clip in CLIPS:
        verify(clip)
