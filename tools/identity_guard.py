# coding: utf-8
"""Keep test and validation people out of new training data (27 Dec 2026, for the VFHQ training subset).

`build` takes face fingerprints (ArcFace w600k_r50, the same model and 5-point alignment as std_score.py's CSIM) of
every person the models are tested or selected on: the 20 HDTF test speakers, the 4 HDTF validation speakers, the 49
VFHQ-Test clips and the phone clips (test1, my_video, matric_comparison; my_video2 is validation). Several frames per
person, spread over their clip.

`check` fingerprints a candidate training clip the same way and reports its highest cosine similarity to any of
those people. ArcFace cosines between photos of the same person are typically above 0.4 and between different people
below 0.2; --threshold 0.3 drops anything in between too (strict on purpose: a wrongly dropped clip costs nothing).

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl /mnt/pasindu_drive/semface/.venv-train/bin/python -I \\
        tools/identity_guard.py build files/vfhq-train/guard.npz
    ... tools/identity_guard.py check files/vfhq-train/guard.npz clip1.mp4 clip2.mp4 ...
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HOME = Path.home()
ARCFACE = HOME / ".insightface/models/buffalo_l/w600k_r50.onnx"
LANDMARKER = Path("/mnt/pasindu_drive/semface/weights/mediapipe/face_landmarker.task")
ARC_DST = np.float32([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])


def protected():
    """name -> clip path of everyone tested or selected on"""
    out = {}
    for root, tag in ((HOME / "hdtf_bench", "hdtf_test"), (HOME / "hdtf_bench_val", "hdtf_val"),
                      (Path("/mnt/pasindu_drive/vfhq_bench"), "vfhq_test"), (HOME / "realvid_bench", "phone")):
        for d in sorted(root.iterdir()) if root.is_dir() else []:
            if (d / "clip.mp4").is_file():
                out[f"{tag}/{d.name}"] = d / "clip.mp4"
    return out


class Fingerprint:
    def __init__(self, device="cuda"):
        import onnx
        import onnx2torch
        import torch
        self.torch, self.dev = torch, device
        self.arc = onnx2torch.convert(onnx.load(str(ARCFACE))).eval().to(device)
        o = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
                                                  running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=4)
        self.lm = mp.tasks.vision.FaceLandmarker.create_from_options(o)

    def faces(self, rgb):
        """unit ArcFace embeddings of every face found in the frame (up to 4)"""
        res = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        h, w = rgb.shape[:2]
        out = []
        for f in res.face_landmarks:
            lm = np.float32([[p.x * w, p.y * h] for p in f])
            five = np.float32([lm[[33, 133]].mean(0), lm[[362, 263]].mean(0), lm[1], lm[61], lm[291]])
            T, _ = cv2.estimateAffinePartial2D(five, ARC_DST, method=cv2.LMEDS)
            if T is None:
                continue
            face = cv2.warpAffine(rgb, T, (112, 112), borderValue=0)
            with self.torch.no_grad():
                x = (self.torch.tensor(face, device=self.dev).permute(2, 0, 1)[None].float() - 127.5) / 127.5
                e = self.arc(x)[0]
            out.append((e / e.norm()).cpu().numpy())
        return out

    def clip(self, path, n=8, largest_only=True):
        """embeddings from n frames spread over the clip; per frame the largest face only (the clip's subject)
        unless largest_only is False"""
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        embs = []
        for k in np.linspace(0, total - 1, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, bgr = cap.read()
            if not ok:
                continue
            f = self.faces(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            embs += f[:1] if largest_only else f
        return np.asarray(embs, np.float32).reshape(-1, 512)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("out", type=Path); b.add_argument("--frames", type=int, default=6)
    c = sub.add_parser("check"); c.add_argument("guard", type=Path); c.add_argument("clips", nargs="+", type=Path)
    c.add_argument("--frames", type=int, default=6); c.add_argument("--threshold", type=float, default=0.3)
    c.add_argument("--json", type=Path, default=None, help="write {clip: {max_cos, nearest, keep}} here")
    a = ap.parse_args()
    fp = Fingerprint()
    if a.cmd == "build":
        names, embs = [], []
        for name, path in protected().items():
            e = fp.clip(path, a.frames)
            print(f"{name}: {len(e)} faces", flush=True)
            names += [name] * len(e); embs.append(e)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, names=np.asarray(names), embs=np.concatenate(embs))
        print(f"saved {a.out}: {len(set(names))} people, {len(names)} fingerprints")
        return
    g = np.load(a.guard)
    names, ref = g["names"], g["embs"]
    res = {}
    for clip in a.clips:
        e = fp.clip(clip, a.frames, largest_only=False)        # every face in the frame: no protected person at all
        if not len(e):
            res[str(clip)] = {"max_cos": None, "nearest": None, "keep": False, "why": "no face found"}
        else:
            s = e @ ref.T
            i = np.unravel_index(np.argmax(s), s.shape)
            m = float(s[i])
            res[str(clip)] = {"max_cos": round(m, 3), "nearest": str(names[i[1]]), "keep": m < a.threshold}
        print(clip.name, res[str(clip)], flush=True)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
