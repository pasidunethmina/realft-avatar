"""Test a local lip transfer on cached renders. Run in the MediaPipe environment."""
from pathlib import Path
import json
import subprocess
import sys
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
FILES = OUT.parent
HOME = Path.home()
CLIPS = ("my_video2", "matric_comparison", "JonKyl_0", "JimRisch_0")


def inputs(clip):
    if clip == "my_video2":
        folder = FILES / "v3.4-motion/my_video2"
        return folder / "drives/my_video2.npz", folder / "built/holdout/my_video2", folder / "v28.mp4"
    folder = FILES / "v3.2-semface"
    real = HOME / "real_data"
    if clip == "matric_comparison":
        real = real / "testclips"
    return folder / f"drives/{clip}-v3d.npz", real / "built/holdout" / clip, folder / f"videos/{clip}-v28-v3d.mp4"


def transfer(base, donor, landmarks):
    # FLAME points in the same normalized coordinates as the renderer.
    lips = (landmarks[8:16] + 1) * 255.5
    axis = lips[4] - lips[0]
    width = np.linalg.norm(axis)
    if not np.isfinite(lips).all() or width < 8:
        return base.copy()
    cosine, sine = axis / width
    cx, cy = lips.mean(axis=0)
    radius = int(np.ceil(width * 1.05))
    x0, x1 = max(0, int(cx)-radius), min(512, int(cx)+radius+1)
    y0, y1 = max(0, int(cy)-radius), min(512, int(cy)+radius+1)
    if x0 >= x1 or y0 >= y1:
        return base.copy()
    y, x = np.ogrid[y0:y1, x0:x1]
    u = (x-cx)*cosine + (y-cy)*sine
    v = (y-cy)*cosine - (x-cx)*sine
    height = max(.53*width, .5*np.linalg.norm(lips[2]-lips[6]) + .36*width)
    distance = np.hypot(u / (.94*width), v / height)
    t = np.clip((1-distance)/.32, 0, 1)
    alpha = (t*t*(3-2*t))[..., None]
    crop = np.s_[y0:y1, x0:x1]
    result = base.copy()
    result[crop] = np.rint(base[crop]*(1-alpha) + donor[crop]*alpha)
    return result


def screen(clip):
    drive, aligned, base = inputs(clip)
    donor = FILES / "v3.5-motion/videos" / f"{clip}-control.mp4"
    with np.load(drive) as data:
        points, valid, fps = data["face_landmarks"], data["face"], float(data["fps"])
    captures = [cv2.VideoCapture(str(path)) for path in (base, donor)]
    paths = {label: OUT / f"{clip}-{label}.avi" for label in ("v28", "blend")}
    writers = [cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (512, 512)) for path in paths.values()]
    try:
        if not all(stream.isOpened() for stream in captures + writers):
            raise RuntimeError("Video open failed")
        for i, landmarks in enumerate(points):
            original, tuned = [cap.read()[1] for cap in captures]
            if any(frame is None or frame.shape != (512,512,3) for frame in (original, tuned)):
                raise ValueError(f"Invalid frame {i} on {clip}")
            prediction = transfer(original, tuned, landmarks) if valid[i] else original
            writers[0].write(original)
            writers[1].write(prediction)
        if any(cap.read()[0] for cap in captures):
            raise ValueError("Extra source frames")
    finally:
        for stream in captures + writers:
            stream.release()
    report = OUT / f"{clip}.json"
    command = [sys.executable, "-I", str(FILES.parent / "tools/eval_face_motion.py"),
               "--drive", str(drive), "--aligned", str(aligned), "--json", str(report)]
    for label, path in paths.items():
        command.extend(["--render", f"{label}={path}"])
    subprocess.run([*command, "--track", *paths, "--regional-baseline", "v28"], check=True)
    data = json.loads(report.read_text())
    print(clip, data["psnr"]["0-5"], [data["motion"][k]["mouth"]["aperture_mae"] for k in paths], flush=True)


if __name__ == "__main__":
    for clip in CLIPS:
        screen(clip)
