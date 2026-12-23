# coding: utf-8
"""Add WHOLE-FRAME real targets to an existing tools/prep_hdtf.py folder (23 Dec 2026), for train_realft.py --w-full.

prep_hdtf.py keeps only the head (hair + skin above the chin line) of each aligned real frame, so the hair edge and
the background around the head were never compared with a real frame; on the HDTF validation speakers that is where
r7 loses to GAGAvatar (RESULTS.md, 23 Dec). This re-reads the same source frame exactly as prep_hdtf.py did, applies
the alignment A it stored, and saves the full 512 px aligned frame with its background set to black (MediaPipe
multiclass selfie segmenter: everything but background), as std_score.py's ground truth.

    <speaker>/t/<key>_f.jpg     whole aligned frame, background black, 512 px
    <speaker>/full.json         {key: cut}: rows above `cut` (the head mask's lowest row, at the chin line) are
                                supervised; below it the torso moves independently of the head, so it is not
Each new frame is checked against the head crop prep_hdtf.py saved (mean |diff| inside its mask); a frame that does
not match (a different frame decoded) is left out and counted.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl /mnt/pasindu_drive/semface/.venv-train/bin/python -I \\
      tools/prep_hdtf_full.py ~/hdtf_realft --lane 0/2
"""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

SEG_MODEL = Path.home() / ".cache/lightweight-model/selfie_multiclass_256x256.tflite"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--lane", default="0/1")
    ap.add_argument("--max-diff", type=float, default=6.0, help="mean |diff| (0-255) inside the head mask to accept")
    a = ap.parse_args()
    k, n = map(int, a.lane.split("/"))
    people = sorted(p for p in a.root.iterdir() if (p / "samples.json").is_file())[k::n]
    opts = mp.tasks.vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(SEG_MODEL)),
                                                 output_confidence_masks=True)
    tot = bad = 0
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg:
        for d in people:
            if (d / "full.json").is_file():
                continue
            info = json.loads((d / "samples.json").read_text())
            x0, y0, side = info["crop"]
            pick = info["frames"]
            cap = cv2.VideoCapture(info["source"])
            out, nb = {}, 0
            for s in info["samples"]:
                if s.get("teacher_only"):
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, pick[s["frame"]])
                ok, f = cap.read()
                if not ok:
                    nb += 1; continue
                real = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)[y0:y0 + side, x0:x0 + side]
                tgt = cv2.warpAffine(real, np.float64(s["A"]), (512, 512), flags=cv2.INTER_AREA)
                b0, b1, a0, a1 = s["box"]
                m = cv2.imread(str(d / "t" / f"{s['key']}_m.png"), cv2.IMREAD_GRAYSCALE) > 127
                old = cv2.cvtColor(cv2.imread(str(d / "t" / f"{s['key']}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32)
                new = cv2.resize(tgt[b0:b1, a0:a1], (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
                diff = float(np.abs(new - old)[m].mean()) if m.any() else 99.0
                if diff > a.max_diff:
                    nb += 1; continue
                cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(tgt))).confidence_masks
                person = (1 - cm[0].numpy_view().reshape(512, 512)) > 0.5
                full = (tgt * person[..., None]).astype(np.uint8)
                cv2.imwrite(str(d / "t" / f"{s['key']}_f.jpg"), cv2.cvtColor(full, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                out[s["key"]] = int(b1)
            cap.release()
            (d / "full.json").write_text(json.dumps(out))
            tot += len(out); bad += nb
            print(f"== {d.name}: {len(out)} full targets, {nb} left out", flush=True)
    print(f"FULL DONE lane {a.lane}: {tot} targets, {bad} left out", flush=True)


if __name__ == "__main__":
    main()
