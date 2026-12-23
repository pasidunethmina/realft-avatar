"""Prepare a single room image and fill in placement for a legacy drive."""
import argparse
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semface.tracker.mediapipe_tracker import MediaPipeTracker
from lite.scene3d import camera_placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--kp", required=True)
    parser.add_argument("--background", required=True, help="destination JPEG for the room image")
    parser.add_argument("--placement", help="save missing legacy placement to this .npy")
    parser.add_argument("--ref-frame", type=int, required=True)
    parser.add_argument("--matte-model", type=Path, default=Path.home() /
                        ".cache/lightweight-model/selfie_multiclass_256x256.tflite")
    args = parser.parse_args()
    with np.load(args.kp) as drive:
        fps = float(drive["fps"])
        count = len(drive["face"])
        have_placement = "placement" in drive
    camera = cv2.VideoCapture(args.source)
    if not camera.isOpened() or abs(camera.get(cv2.CAP_PROP_FPS) - fps) > .01:
        parser.error("camera footage must match the drive")
    try:
        if args.placement and not have_placement:
            tracker = MediaPipeTracker(mode="video", smoothing=False)
            points = []
            try:
                for i in range(count):
                    ok, frame = camera.read()
                    if not ok:
                        raise ValueError(f"camera footage ended at frame {i}")
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    points.append(camera_placement(tracker.process(rgb, round(i * 1000 / fps))))
            finally:
                tracker.close()
            np.save(args.placement, np.stack(points).astype(np.float16))
        camera.set(cv2.CAP_PROP_POS_FRAMES, args.ref_frame)
        ok, frame = camera.read()
        if not ok:
            raise ValueError("cannot decode reference frame")
    finally:
        camera.release()
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.matte_model)),
        output_confidence_masks=True)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as segmenter:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        background = segmenter.segment(image).confidence_masks[0].numpy_view().copy()
    # Fill only the region hidden by the caller in the reference. A room-only
    # photo can be passed directly to the receiver for a more accurate plate.
    size = (frame.shape[1]//4, frame.shape[0]//4)
    mask = np.uint8(cv2.resize(background, size) < .78)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    if mask.mean() > .88 or not mask.any():
        raise ValueError("reference person mask is unusable. Supply a room-only photo.")
    fill = cv2.inpaint(cv2.resize(frame, size), mask, 4, cv2.INPAINT_TELEA)
    size = frame.shape[1::-1]
    result = np.where(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)[..., None],
                      cv2.resize(fill, size), frame)
    if not cv2.imwrite(args.background, result):
        raise OSError(f"cannot write {args.background}")


if __name__ == "__main__":
    main()
