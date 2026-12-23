"""Score aligned portraits against real crops by yaw and facial movement."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.tracker.mediapipe_tracker import MediaPipeTracker

REGIONS = ("mouth", "eye_left", "eye_right")
YAW_BINS = (0, 5, 10, 17, 30, 181)


def ratio(points, a, b, c, d):
    return np.linalg.norm(points[a] - points[b]) / max(1e-6, np.linalg.norm(points[c] - points[d]))


def measure(tracker, frame, timestamp, on_landmarks=None):
    result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), timestamp)
    points = result.landmarks
    if points is None or result.code.no_face:
        return np.full(3, np.nan)
    if on_landmarks is not None:
        on_landmarks(points)
    return np.array([ratio(points, 13, 14, 78, 308),
                     ratio(points, 159, 145, 33, 133),
                     ratio(points, 386, 374, 362, 263)])


def correlate(a, b):
    if len(a) < 3 or min(np.std(a), np.std(b)) < 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def movement(reference, candidate, frames, eyes=False, scaled=False):
    both = np.isfinite(reference) & np.isfinite(candidate)
    if not both.any():
        return {"tracked": 0}
    a, b = reference[both], candidate[both]
    amplitude = np.std(b) / max(1e-8, np.std(a))
    lag_scores = {}
    for lag in range(-3, 4):
        common, i, j = np.intersect1d(frames + lag, frames, return_indices=True)
        valid = np.isfinite(reference[i]) & np.isfinite(candidate[j])
        c = correlate(reference[i][valid], candidate[j][valid])
        if c is not None:
            lag_scores[lag] = c
    steps = np.diff(frames)
    velocity_ok = both[1:] & both[:-1] & np.isin(steps, (1, 2))
    velocity_error = (np.diff(candidate) - np.diff(reference))[velocity_ok] / steps[velocity_ok]
    report = {
        "tracked": len(a), "correlation": correlate(a, b), "amplitude_ratio": float(amplitude),
        "lag_frames": max(lag_scores, key=lag_scores.get) if lag_scores else None,
        "velocity_mae": float(np.abs(velocity_error).mean()) if velocity_error.size else None,
    }
    if not scaled:
        report["aperture_mae"] = float(np.abs(a-b).mean())
    if not eyes and not scaled:
        # Evaluate the most active transitions and low-aperture frames separately.
        speed = np.diff(reference)[velocity_ok] / steps[velocity_ok]
        if speed.size:
            cutoff = max(.005, np.percentile(np.abs(speed), 60))
            for label, subset in (("opening", speed >= cutoff), ("closing", speed <= -cutoff)):
                report[label + "_frames"] = int(subset.sum())
                report[label + "_mae"] = float(np.abs(velocity_error[subset]).mean()) if subset.any() else None
        rest = a <= np.percentile(a, 20)
        report["near_closed_mae"] = float(np.abs(a[rest] - b[rest]).mean())
    if eyes and not scaled:
        threshold = .6 * np.percentile(reference[np.isfinite(reference)], 80)
        closed, predicted = a < threshold, b < threshold
        tp = int((closed & predicted).sum())
        fn = int((closed & ~predicted).sum())
        fp = int((~closed & predicted).sum())
        report["blink_frame_f1"] = 2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else None
        report["closed_frames"] = int(closed.sum())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--render", action="append", required=True, help="name=path")
    parser.add_argument("--compare-drive", action="append", default=[], metavar="LABEL=NPZ")
    parser.add_argument("--track", nargs="*", default=["neural", "detail", "teacher"])
    parser.add_argument("--regional-baseline", help="Attribute low-yaw MSE changes to facial regions relative to this render label")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.aligned / "params.npz") as z:
        frames = z["source_frame"].astype(int)
    with np.load(args.drive) as z:
        yaw = np.abs(z["pose"][frames, 0])
        fps = float(z["fps"])
        flame = z["face_landmarks"][frames]
        usable = z["face"][frames]
        source = z["source_aperture"][frames] if "source_aperture" in z else None
    other_drives = {}
    for item in args.compare_drive:
        label, path = item.split("=", 1)
        with np.load(path) as z:
            other_drives[label] = z["face_landmarks"][frames]
    cameras = {label: cv2.VideoCapture(path) for label, path in
               (item.split("=",1) for item in args.render)}
    if not all(cap.isOpened() for cap in cameras.values()):
        parser.error("cannot open all renders")
    if args.regional_baseline and args.regional_baseline not in cameras:
        parser.error("--regional-baseline must name a render")
    tracked_names = [key for key in cameras if key in args.track]
    trackers = {name: MediaPipeTracker(mode="video", smoothing=False)
                for name in (["real", *tracked_names] if tracked_names or args.regional_baseline else [])}
    signals = {name: [] for name in trackers}
    psnr = {name: np.full(len(frames), np.nan) for name in cameras}
    region_names = (*REGIONS, "remaining_mask")
    regional = {name: np.zeros(len(region_names)) for name in cameras}
    region_coverage = np.zeros(len(region_names))
    regional_frames = 0
    position = -1
    try:
        for i, frame in enumerate(frames):
            while position < frame:
                outputs = {k: cap.read() for k, cap in cameras.items()}
                position += 1
            if not all(ok for ok, _ in outputs.values()):
                raise ValueError(f"render ended before source frame {frame}")
            target = cv2.imread(str(args.aligned / f"{i:04d}.jpg"))
            mask = cv2.imread(str(args.aligned / f"{i:04d}_mask.png"), 0).astype(np.float32)/255
            timestamp = round(frame*1000/fps)
            landmarks = []
            for key, tracker in trackers.items():
                portrait = target if key == "real" else outputs[key][1]
                callback = landmarks.append if key == "real" and args.regional_baseline else None
                signals[key].append(measure(tracker, portrait, timestamp, callback))
            if not usable[i] or mask.sum() == 0:
                continue
            regions = None
            if landmarks and yaw[i] < 5:
                regions = np.full(mask.shape, len(REGIONS), dtype=np.int8)
                height, width = mask.shape
                for index, ids in enumerate(((61, 291, 0, 17), (33, 133, 159, 145), (362, 263, 386, 374))):
                    points = landmarks[0][list(ids), :2] * [width, height]
                    padding = 0.20 * np.ptp(points[:, 0])
                    lo = np.maximum(np.floor(points.min(axis=0) - padding).astype(int), 0)
                    hi = np.minimum(np.ceil(points.max(axis=0) + padding).astype(int), [width, height])
                    regions[lo[1]:hi[1], lo[0]:hi[0]] = index
                region_coverage += np.bincount(regions.ravel(), weights=mask.ravel(), minlength=len(region_names)) / mask.sum()
                regional_frames += 1
            for name, (_, output) in outputs.items():
                error = ((target.astype(np.float32) - output)**2).mean(axis=2) * mask
                mse = error.sum() / mask.sum()
                psnr[name][i] = 10 * np.log10(255**2 / max(mse, 1e-8))
                if regions is not None:
                    regional[name] += np.bincount(regions.ravel(), weights=error.ravel(), minlength=len(region_names)) / mask.sum()
    finally:
        for tracker in trackers.values():
            tracker.close()
        for cap in cameras.values():
            cap.release()
    signals = {k: np.array(v) for k, v in signals.items()}
    if source is not None:
        signals["source_tracker"] = source
    geometries = {"flame": flame, **other_drives}
    for label, points in geometries.items():
        signals[label] = np.array([[ratio(p,10,14,8,12), ratio(p,1,3,0,2),
                                    ratio(p,5,7,4,6)] for p in points])
    report = {"psnr": {}, "motion": {}, "gaze": "not measured"}
    if args.regional_baseline:
        baseline = regional[args.regional_baseline]
        report["regional_mse_0_5"] = {
            "frames": regional_frames,
            "mean_mask_fraction": dict(zip(region_names, region_coverage / regional_frames)) if regional_frames else {},
            "delta": {name: dict(zip(region_names, (values - baseline) / regional_frames))
                      for name, values in regional.items()} if regional_frames else {},
        }
    for lo, hi in zip(YAW_BINS, YAW_BINS[1:]):
        band = (yaw >= lo) & (yaw < hi) & usable
        report["psnr"][f"{lo}-{hi}"] = {"n": int(band.sum()), **{
            name: float(values[band & np.isfinite(values)].mean()) if (band & np.isfinite(values)).any() else None
            for name, values in psnr.items()}}
    for name in sorted(signals.keys() - {"real"}) if "real" in signals else []:
        report["motion"][name] = {
            region: movement(signals["real"][usable,j], signals[name][usable,j],
                             frames[usable], eyes=j!=0, scaled=name in geometries)
            for j, region in enumerate(REGIONS)}
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
