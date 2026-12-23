"""Real HDTF frames as student targets, in the teacher's 512 px framing.

Input: a drive from video_to_kp.py --track-ref video --save-placement (37
keypoints, projected FLAME landmarks, six camera landmarks per frame).

Each kept frame is warped into the render frame by a similarity fitted from the
six camera landmarks to the same six landmarks detected on the current student's
render of that frame (--renders, from render_video3d.py). The render fixes only
WHERE the face sits: on real-video drives the student places the face up to ~8%
smaller and offset from the projected FLAME landmarks, so targets placed by FLAME
would teach a shift. Appearance and expression come from the real frame. Its
background is blacked out with the same
MediaPipe matte the reference gets, and a loss mask is saved covering hair, face
and neck plus a band of background. The layout matches gaga_data so train3d.py
--real-data can mix it with the teacher's renders:

    <out>/<split>/<clip>/ref.jpg, NNNN.jpg, NNNN_mask.png, params.npz,
                          face_landmarks.npy

Runs in the .venv-train env (MediaPipe).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lite.scene3d import camera_placement
from semface.tracker.mediapipe_tracker import MediaPipeTracker

SIZE = 512
MATTE_MODEL = Path.home() / ".cache/lightweight-model/selfie_multiclass_256x256.tflite"


def yaw_pitch_roll(rotation):
    yaw = np.degrees(np.arctan2(-rotation[:, 2, 0], np.hypot(rotation[:, 0, 0], rotation[:, 1, 0])))
    pitch = np.degrees(np.arctan2(rotation[:, 2, 1], rotation[:, 2, 2]))
    roll = np.degrees(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
    return yaw, pitch, roll


def build(drive_path, video_path, render_path, out_dir, segmenter, stride, max_residual):
    with np.load(drive_path) as z:
        d = dict(z)
    n = len(d["keypoints"])
    capture = cv2.VideoCapture(str(video_path))
    rendered = cv2.VideoCapture(str(render_path))
    tracker = MediaPipeTracker(mode="video", smoothing=False)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "ref.jpg"), cv2.cvtColor(d["ref_rgb"], cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    kept, residuals = [], []
    try:
        for i in range(n):
            ok, frame = capture.read()
            ok_render, render_frame = rendered.read()
            if not (ok and ok_render):
                break
            found = tracker.process(cv2.cvtColor(render_frame, cv2.COLOR_BGR2RGB),
                                    round(i * 1000 / float(d["fps"])))
            if i % stride or not d["face"][i]:
                continue
            camera = d["placement"][i].astype(np.float32) * (width, height)
            render = camera_placement(found) * render_frame.shape[1::-1]
            if not (np.isfinite(camera).all() and np.isfinite(render).all()):
                continue
            affine, _ = cv2.estimateAffinePartial2D(camera, render, method=cv2.LMEDS)
            if affine is None:
                continue
            eye_span = np.linalg.norm(render[3] - render[0])
            residual = np.median(np.linalg.norm(
                cv2.transform(camera[None], affine)[0] - render, axis=1)) / eye_span
            if residual > max_residual:
                continue
            crop = cv2.warpAffine(frame, affine, (SIZE, SIZE), flags=cv2.INTER_AREA,
                                  borderValue=0)
            inside = cv2.warpAffine(np.ones(frame.shape[:2], np.uint8), affine, (SIZE, SIZE))
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            masks = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=np.ascontiguousarray(rgb))).confidence_masks
            masks = [m.numpy_view().reshape(SIZE, SIZE) for m in masks]
            alpha = np.clip((.90 - masks[0]) / .48, 0, 1)
            target = np.rint(crop * alpha[..., None]).astype(np.uint8)
            # Hair, face skin and neck skin; clothes and shoulders stay the
            # teacher's job. A band of background around the head teaches the outline.
            head = (masks[1] + masks[2] + masks[3]) > .5
            loss = cv2.dilate(np.uint8(head), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            loss &= cv2.erode(inside, np.ones((9, 9), np.uint8))
            loss = cv2.GaussianBlur(np.float32(loss), (0, 0), 3)
            k = len(kept)
            cv2.imwrite(str(out_dir / f"{k:04d}.jpg"), target, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out_dir / f"{k:04d}_mask.png"), np.uint8(np.rint(loss * 255)))
            kept.append(i)
            residuals.append(residual)
    finally:
        capture.release()
        rendered.release()
        tracker.close()
    if not kept:
        return 0, float("nan")
    kept = np.array(kept)
    code = d["expression_code"][kept]
    yaw, pitch, roll = yaw_pitch_roll(d["rotation"][kept])
    np.savez(out_dir / "params.npz",
             expression=code[:, :100], jaw_pose=code[:, 100:103], eye_pose=code[:, 103:109],
             keypoints=d["keypoints"][kept], rotation=d["rotation"][kept],
             kp_source=d["kp_source"], rot_source=d["rot_source"],
             yaw_deg=yaw.astype(np.float32), pitch_deg=pitch.astype(np.float32),
             roll_deg=roll.astype(np.float32), source_frame=kept)
    np.save(out_dir / "face_landmarks.npy", d["face_landmarks"][kept].astype(np.float32))
    return len(kept), float(np.median(residuals))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drives", type=Path, required=True, help="directory of drive .npz files")
    ap.add_argument("--videos", type=Path, default=Path("/mnt/pasindu_drive/hdtf_raw"))
    ap.add_argument("--renders", type=Path, required=True,
                    help="directory of <clip>.mp4 student renders of each drive (512 px)")
    ap.add_argument("--split", type=Path, default=Path("/home/pasindu/real_data/split.json"),
                    help="JSON with identity-disjoint 'train' and 'holdout' clip lists")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=2, help="keep every Nth frame")
    ap.add_argument("--max-residual", type=float, default=.06,
                    help="drop frames whose six-point fit misses by more than this x eye span")
    args = ap.parse_args()
    split = json.load(open(args.split))
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MATTE_MODEL)),
        output_confidence_masks=True)
    report = {}
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as segmenter:
        for part, clip in [(p, c) for p in ("train", "holdout") for c in split[p]]:
            drive = args.drives / f"{clip}.npz"
            if not drive.is_file():
                print(f"{part:8s} {clip:28s} no drive, skipped", flush=True)
                continue
            n, residual = build(drive, args.videos / f"{clip}.mp4", args.renders / f"{clip}.mp4",
                                args.out / part / clip,
                                segmenter, args.stride, args.max_residual)
            report[clip] = {"split": part, "frames": n, "median_residual": residual}
            print(f"{part:8s} {clip:28s} {n:4d} frames, fit residual {residual:.3f} x eye span",
                  flush=True)
    json.dump(report, open(args.out / "build_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
