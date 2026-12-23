"""Place a v2 portrait back into the matching camera video at source resolution."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

import cv2
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.tracker.mediapipe_tracker import MediaPipeTracker

# Keep expression-sensitive landmarks out of the registration.
ANCHORS = [33, 133, 362, 263, 168, 6, 1, 98, 327, 205, 425, 152]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def landmarks(tracker, frame, timestamp):
    track = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), timestamp)
    if track.landmarks is None or track.code.no_face:
        return None
    points = np.float32(track.landmarks[:, :2] * frame.shape[1::-1])
    return points if np.isfinite(points).all() else None


def composite(camera, portrait, source, rendered):
    """Change only pixels inside both face outlines. Return False on a poor fit."""
    if source is None or rendered is None:
        return False
    target = source[ANCHORS]
    height = np.linalg.norm(source[10] - source[152])
    if height < 48:
        return False
    affine, _ = cv2.estimateAffinePartial2D(rendered[ANCHORS], target, method=cv2.LMEDS)
    if affine is None or not np.isfinite(affine).all():
        return False
    aligned = cv2.transform(rendered[None], affine)[0]
    errors = np.linalg.norm(aligned[ANCHORS] - target, axis=1)
    if np.percentile(errors, 90) > .08 * height:
        return False

    x, y, w, h = cv2.boundingRect(source[OVAL])
    roi = camera[max(y, 0):max(y+h, 0), max(x, 0):max(x+w, 0)]
    if not roi.size:
        return False
    h, w = roi.shape[:2]
    origin = np.float32([max(x, 0), max(y, 0)])
    affine[:, 2] -= origin
    patch = cv2.warpAffine(portrait, affine, (w, h))
    # Estimate the inward feather at quarter resolution.
    mask = np.ones((h//4+1, w//4+1), np.uint8)
    for points in (source, aligned):
        outline = np.int32(np.rint((points[OVAL] - origin) / 4))
        layer = np.zeros_like(mask)
        cv2.fillPoly(layer, [outline], 1)
        mask &= layer
    if not mask.any():
        return False
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    alpha = np.clip((distance * 4 / height - .035) / .105, 0, 1)
    alpha = cv2.resize(alpha * alpha * (3 - 2 * alpha), (w, h))
    if alpha.max() < .9:
        return False
    # Match the mean skin illumination while retaining local expression detail.
    core = np.uint8(alpha > .65)
    shift = np.subtract(cv2.mean(roi, mask=core), cv2.mean(patch, mask=core))
    cv2.add(patch, tuple(shift.clip(-32, 32)), dst=patch)
    roi[:] = cv2.blendLinear(patch, roi, alpha, 1 - alpha)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--render", required=True)
    parser.add_argument("--side-by-side", action="store_true", help="use right half of render")
    parser.add_argument("--kp", required=True, help="matching video_to_kp drive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.out.resolve() in {Path(p).resolve() for p in (args.source, args.render, args.kp)}:
        parser.error("output must be separate from inputs")
    with np.load(args.kp) as drive:
        valid = drive["face"].copy()
        cuts = drive.get("scene_cut", np.zeros_like(valid))
        fps = float(drive["fps"])
        if "quality" in drive:
            valid &= drive["quality"] >= .3
    args.out.parent.mkdir(parents=True, exist_ok=True)
    times, fallback = [], []
    with ExitStack() as stack:
        videos = []
        for path in (args.source, args.render):
            cap = cv2.VideoCapture(path)
            stack.callback(cap.release)
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > .01:
                parser.error(f"cannot open {path} at drive frame rate {fps}")
            videos.append(cap)
        camera, render = videos
        w, h = (int(camera.get(prop)) for prop in (3, 4))
        trackers = [MediaPipeTracker(mode="video", smoothing=False) for _ in videos]
        for tracker in trackers:
            stack.callback(tracker.close)
        folder = stack.enter_context(tempfile.TemporaryDirectory(dir=args.out.parent))
        temp = Path(folder) / "video.mp4"
        command = [args.ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", args.source,
                   "-map", "0:v", "-map", "1:a:0?", "-c:a", "aac", "-c:v", "libx264",
                   "-threads", "4", "-preset", "veryfast", "-crf", "16", "-pix_fmt",
                   "yuv420p" if not (w%2 or h%2) else "yuv444p", "-movflags", "+faststart", str(temp)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i, usable in enumerate(valid):
                ok, frame = camera.read()
                ready, portrait = render.read()
                if not ok or not ready:
                    raise ValueError(f"video ended before drive frame {i}")
                if args.side_by_side:
                    portrait = portrait[:, portrait.shape[1]//2:]
                if cuts[i]:
                    for tracker in trackers:
                        tracker.reset()
                start = time.perf_counter()
                timestamp = round(i * 1000 / fps)
                src = landmarks(trackers[0], frame, timestamp)
                dst = landmarks(trackers[1], portrait, timestamp)
                tracked = time.perf_counter()
                if usable and composite(frame, portrait, src, dst):
                    times.append([(tracked-start)*1000, (time.perf_counter()-tracked)*1000])
                else:
                    fallback.append(i)
                encoder.stdin.write(frame)
            if camera.grab() or render.grab():
                raise ValueError("input video longer than drive")
        if encoder.returncode or not times:
            raise RuntimeError(f"encoder exit {encoder.returncode}, composites {len(times)}")
        os.replace(temp, args.out)
    print(args.out, w, h, len(times), "blended, fallback frames", fallback)
    print("median/p95 ms for two trackers, blend, total")
    print(np.percentile(np.column_stack((times, np.sum(times, axis=1))), [50, 95], axis=0))


if __name__ == "__main__":
    main()
