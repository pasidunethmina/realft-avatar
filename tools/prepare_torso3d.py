"""Extract a cached torso and track two local clothing patches on the sender."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def track_shoulders(camera, frame, placement):
    h, w = frame.shape[:2]
    size = (w//3, h//3)

    def gray(image):
        return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), size,
                          interpolation=cv2.INTER_AREA)

    ref = gray(frame)
    mouth = placement[4:].mean(axis=0) * size
    eyes = placement[:4].mean(axis=0) * size
    span = np.linalg.norm((placement[3] - placement[0]) * size)
    radius = max(5, round(.20 * span))
    search = round(.65 * span)
    centers = np.rint([mouth + [side * .85 * span, 2.4 * (mouth[1]-eyes[1])]
                       for side in (-1, 1)]).astype(int)
    templates = []
    for x, y in centers:
        if not (radius <= x < size[0]-radius and radius <= y < size[1]-radius):
            raise ValueError("reference shoulders are outside the frame")
        templates.append(ref[y-radius:y+radius+1, x-radius:x+radius+1])
    offsets = np.zeros((2, 2), dtype=np.float32)
    rows = []
    camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, current = camera.read()
        if not ok:
            break
        current = gray(current)
        for i, (x, y) in enumerate(centers):
            lo = np.maximum([x-radius-search, y-radius-search], 0)
            hi = np.minimum([x+radius+search+1, y+radius+search+1], size)
            sample = current[lo[1]:hi[1], lo[0]:hi[0]]
            scores = cv2.matchTemplate(sample, templates[i], cv2.TM_CCOEFF_NORMED)
            _, confidence, _, corner = cv2.minMaxLoc(scores)
            if confidence >= .67 and templates[i].std() >= 4:
                shift = (lo + corner + radius - [x, y]) / size
                offsets[i] = .7 * offsets[i] + .3 * shift
            else:
                offsets[i] *= .94
        rows.append(offsets.copy())
    return np.stack(rows).astype(np.float16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--ref-frame", type=int, required=True)
    parser.add_argument("--placement", required=True)
    parser.add_argument("--torso-layer", required=True)
    parser.add_argument("--shoulders", required=True)
    parser.add_argument("--matte-model", type=Path, default=Path.home() /
                        ".cache/lightweight-model/selfie_multiclass_256x256.tflite")
    args = parser.parse_args()
    placement = np.load(args.placement).astype(np.float32)
    camera = cv2.VideoCapture(args.source)
    try:
        camera.set(cv2.CAP_PROP_POS_FRAMES, args.ref_frame)
        ok, frame = camera.read()
        if not ok or not (0 <= args.ref_frame < len(placement)):
            parser.error("cannot decode the selected reference")
        offsets = track_shoulders(camera, frame, placement[args.ref_frame])
    finally:
        camera.release()
    if len(offsets) != len(placement):
        parser.error("placement and camera frame counts differ")
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.matte_model)),
        output_confidence_masks=True)
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as segmenter:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        masks = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=rgb)).confidence_masks
        bg = masks[0].numpy_view().reshape(frame.shape[:2]).copy()
        head = masks[1].numpy_view() + masks[3].numpy_view()
    radius = max(frame.shape[:2]) // 40
    head = cv2.dilate(np.uint8(head > .5), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
    head = cv2.GaussianBlur(head.astype(np.float32), (0, 0), radius/2)
    alpha = np.clip((.90 - bg)/.48, 0, 1) * (1 - head)
    layer = np.dstack((frame * alpha[..., None], alpha * 255))
    if not cv2.imwrite(args.torso_layer, np.uint8(np.rint(layer))):
        raise OSError(f"cannot write {args.torso_layer}")
    np.save(args.shoulders, offsets)
    print(f"{len(offsets)} frames, 8 bytes/frame of float16 shoulder offsets")


if __name__ == "__main__":
    main()
