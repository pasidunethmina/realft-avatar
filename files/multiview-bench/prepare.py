"""Prepare one Ava-256 capture for the multi-view benchmark.

Ava-256 films every frame from many synchronised cameras, so a frontal frame and
a side camera's frame of the same instant form an exact (input, target) pair at a
known viewing angle. This writes, for one capture:

    <out>/ref.png              frontal camera, a neutral frame: every receiver's reference
    <out>/frontal.avi          frontal camera, the evaluation frames (tracked for motion)
    <out>/targets/<cam>/NNNN.png       real frame from camera <cam>
    <out>/targets/<cam>/NNNN_mask.png  head mask: hair + skin + lips/teeth/tongue
    <out>/meta.json            cameras with yaw/pitch RELATIVE to the frontal camera,
                               measured in the head frame (pick_cams.py)

Evaluation frames come from the spoken sentences (SEN_*), spread evenly.
Ava-256 data: CC BY-NC 4.0, evaluation only, never redistributed.

    ~/lite-venv/bin/python -I files/multiview-bench/prepare.py \
        ~/ava256/data/20230831--0814--ADL311 ~/ava256/bench/ADL311
"""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HEAD_CLASSES = (1, 2, 6, 7, 8, 9, 10)   # hair, body skin, lips, teeth, tongue (DATASHEET.md)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()
    dec = args.capture / "decoder"
    yaw = json.loads((dec / "camera_yaw.json").read_text())
    cams = sorted((c for c in yaw if (dec / f"image/cam{c}.zip").is_file()
                   and (dec / f"segmentation_parts/cam{c}.zip").is_file()),
                  key=lambda c: yaw[c]["yaw"])
    front = min(cams, key=lambda c: abs(yaw[c]["yaw"]) + 0.5 * abs(yaw[c]["pitch"]))
    images = {c: zipfile.ZipFile(dec / f"image/cam{c}.zip") for c in cams}
    masks = {c: zipfile.ZipFile(dec / f"segmentation_parts/cam{c}.zip") for c in cams}
    have = set.intersection(*[{n.split("/")[-1][:6] for n in z.namelist()} for z in
                              list(images.values()) + list(masks.values())])
    rows = list(csv.DictReader(open(dec / "frame_list.csv")))
    seg = {f"{int(r['frame_id']):06d}": r["seg_id"] for r in rows}
    speech = sorted(f for f in have if seg.get(f, "").startswith("SEN_"))
    neutral = sorted(f for f in have if seg.get(f) == "EXP_neutral_peak") or \
              sorted(f for f in have if seg.get(f) == "EXP_eye_neutral")
    if not speech or not neutral:
        raise SystemExit(f"{args.capture}: no speech or neutral frames")
    pick = [speech[i] for i in np.linspace(0, len(speech) - 1, args.frames).round().astype(int)]
    ref_id = neutral[len(neutral) // 2]

    def rgb(c, f):
        return np.array(Image.open(io.BytesIO(images[c].read(f"cam{c}/{f}.avif"))).convert("RGB"))

    def head(c, f):
        m = np.array(Image.open(io.BytesIO(masks[c].read(f"cam{c}/{f}.png"))))
        return np.isin(m, HEAD_CLASSES).astype(np.uint8) * 255

    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb(front, ref_id)).save(args.out / "ref.png")
    first = rgb(front, pick[0])
    writer = cv2.VideoWriter(str(args.out / "frontal.avi"), cv2.VideoWriter_fourcc(*"FFV1"),
                             25.0, (first.shape[1], first.shape[0]))
    for f in pick:
        writer.write(cv2.cvtColor(rgb(front, f), cv2.COLOR_RGB2BGR))
    writer.release()
    for c in cams:
        d = args.out / "targets" / c
        d.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(pick):
            Image.fromarray(rgb(c, f)).save(d / f"{i:04d}.png")
            Image.fromarray(head(c, f)).save(d / f"{i:04d}_mask.png")
    meta = {"capture": args.capture.name, "front": front, "ref_frame": ref_id, "frames": pick,
            "cameras": {c: {"yaw": yaw[c]["yaw"] - yaw[front]["yaw"],
                            "pitch": yaw[c]["pitch"] - yaw[front]["pitch"]} for c in cams}}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{args.capture.name}: front {front}, {len(cams)} cameras "
          f"{sorted(round(v['yaw']) for v in meta['cameras'].values())}, {len(pick)} frames")


if __name__ == "__main__":
    main()
