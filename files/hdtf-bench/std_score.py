"""The STANDARD reenactment metrics (the GAGAvatar / GPAvatar / Portrait4D-v2 tables) on one-camera benches.

Self-reenactment: frame 0 of clip.mp4 is the source photo, the same video drives every arm, each render is compared
with the real frame at the same instant. --frames frames per bench, spread evenly after the reference (the papers
use 100 per HDTF video, 50 per VFHQ video).

Common frame: every render is in the reference's GAGAvatar crop. Our driving signal carries head ROTATION only, so
when the speaker leans in or shifts, every arm (GAGAvatar as we drive it included) keeps the reference's head size
and place, while the papers' tracked camera follows it. So each real frame is mapped into the crop by its own
similarity transform, fitted on RIGID MediaPipe landmarks (eye corners, nose, forehead, temples; not mouth or jaw)
between the real frame and EACH ARM'S OWN render of that frame (neutral: no arm is the reference). This removes
global head placement (a property of the shared sender) and keeps each arm's own expression and appearance errors. Real frames are then matted to black (MediaPipe
multiclass selfie segmenter: everything but background), as the papers remove the background. Renders are scored as
rendered.

    PSNR, SSIM (torchmetrics, as GAGAvatar's code), LPIPS (AlexNet)       render vs matted real frame, 512 px
    CSIM   ArcFace cosine (insightface buffalo_l w600k_r50), render vs the SOURCE photo, as the papers
    AED    mean |expression difference|, EMICA FLAME expression (100) from GAGAvatar_track, render vs real
    APD    mean |head pose difference|, EMICA FLAME global pose (3, radians), render vs real
    AKD    mean 2D distance of the 68 face-alignment (2DFAN4) landmarks, render vs real, pixels at 512
The papers' AED/APD use a BFM 3DMM estimator (Deng et al. 2019), which needs a licence we do not have, so AED/APD
here are NOT on the papers' scale: compare arms with each other, never with the papers' numbers.

Per-frame values cache in <bench>/std_frames.json. Report: mean per speaker, then mean over speakers (paper style),
and % vs --base with a 95% bootstrap CI over speakers.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0 \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/hdtf-bench/std_score.py ~/hdtf_bench/* \\
      --arms gagavatar,semface,ours_r6a,ours_r7f --json out.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TRACK = Path("/mnt/pasindu_drive/semface/third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track")
sys.path[:0] = ["/mnt/pasindu_drive/semface", str(ROOT), str(TRACK)]
from semface.tracker.mediapipe_tracker import MediaPipeTracker  # noqa: E402

SEG_MODEL = Path.home() / ".cache/lightweight-model/selfie_multiclass_256x256.tflite"
ARCFACE = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"
ARC_DST = np.float32([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])
RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 10, 151, 234, 454, 127, 356, 21, 251]
METRICS = ["psnr", "ssim", "lpips", "csim", "aed", "apd", "akd"]
HIGHER = {"psnr", "ssim", "csim"}


def read_frames(path, want):
    cap, out, i = cv2.VideoCapture(str(path)), {}, 0
    top = max(want)
    while i <= top:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


class Models:
    def __init__(self, dev):
        import lpips
        import onnx
        import onnx2torch
        import face_alignment
        from engines.emica_encoder import ImageEngine, EmicaEncoder
        self.dev = dev
        self.mp = MediaPipeTracker(mode="image", smoothing=False)
        opts = mp.tasks.vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(SEG_MODEL)),
                                                     output_confidence_masks=True)
        self.seg = mp.tasks.vision.ImageSegmenter.create_from_options(opts)
        self.lp = lpips.LPIPS(net="alex", verbose=False).eval().to(dev)
        self.arc = onnx2torch.convert(onnx.load(str(ARCFACE))).eval().to(dev)
        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=dev, flip_input=False)
        self.emica_data, self.emica = ImageEngine(device=dev), EmicaEncoder(device=dev)

    def landmarks(self, rgb):
        res = self.mp.process(rgb, 0)
        if res.landmarks is None:
            return None
        h, w = rgb.shape[:2]
        return (res.landmarks[:, :2] * (w, h)).astype(np.float32)

    def matte(self, rgb):
        m = self.seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).confidence_masks
        person = 1 - m[0].numpy_view().reshape(rgb.shape[:2])
        return (rgb * (person > 0.5)[..., None]).astype(np.uint8)

    @torch.no_grad()
    def identity(self, rgb):
        lm = self.landmarks(rgb)
        if lm is None:
            return None
        five = np.float32([lm[[33, 133]].mean(0), lm[[362, 263]].mean(0), lm[1], lm[61], lm[291]])
        T, _ = cv2.estimateAffinePartial2D(five, ARC_DST, method=cv2.LMEDS)
        face = cv2.warpAffine(rgb, T, (112, 112), borderValue=0)
        x = (torch.tensor(face, device=self.dev).permute(2, 0, 1)[None].float() - 127.5) / 127.5
        e = self.arc(x)[0]
        return (e / e.norm()).cpu().numpy()

    @torch.no_grad()
    def flame(self, rgb):
        inp = self.emica_data(torch.tensor(rgb, device=self.dev).permute(2, 0, 1).float(), "x")
        if inp is None:
            return None
        inp = {k: (v[None].to(self.dev) if torch.is_tensor(v) else [v]) for k, v in inp.items()}
        r = self.emica(inp)
        return r["expcode"][0].cpu().numpy(), r["globalpose"][0].cpu().numpy()

    @torch.no_grad()
    def kp68(self, rgb):
        p = self.fa.get_landmarks_from_image(rgb)
        return None if not p else p[0][:, :2]


@torch.no_grad()
def score_bench(bench, arms, n_frames, M):
    cache = bench / "std_frames.json"
    have = json.loads(cache.read_text()) if cache.is_file() else {"arms": {}}
    todo = [a for a in arms if a not in have["arms"]]
    if not todo:
        return have
    from torchmetrics.functional.image import peak_signal_noise_ratio as psnr_f, structural_similarity_index_measure as ssim_f
    n = len(np.load(bench / "drive.npz")["pose"])
    want = sorted({int(round(x)) for x in np.linspace(1, n - 1, n_frames)})
    real = read_frames(bench / "clip.mp4", set(want))
    real_lm = {i: M.landmarks(x) for i, x in real.items()}
    src_id = M.identity(cv2.cvtColor(cv2.imread(str(bench / "ref.png")), cv2.COLOR_BGR2RGB))
    t = lambda x: torch.tensor(x, device=M.dev).permute(2, 0, 1)[None].float() / 255
    for arm in todo:
        rend, vals, fit = read_frames(bench / f"renders/v/{arm}.avi", set(want)), {}, []
        for i, y in rend.items():
            y = cv2.resize(y, (512, 512), interpolation=cv2.INTER_AREA) if y.shape[0] != 512 else y
            a, b = real_lm.get(i), M.landmarks(y)
            if a is None or b is None:
                continue
            T, _ = cv2.estimateAffinePartial2D(a[RIGID], b[RIGID], method=cv2.LMEDS)
            fit.append(float(np.median(np.linalg.norm(cv2.transform(a[None, RIGID], T)[0] - b[RIGID], axis=1))))
            gt = M.matte(cv2.warpAffine(real[i], T, (512, 512), borderValue=0))
            X, Y = t(gt), t(y)
            v = {"psnr": float(psnr_f(Y, X, data_range=(0.0, 1.0))), "ssim": float(ssim_f(Y, X, data_range=1.0)),
                 "lpips": float(M.lp(X, Y, normalize=True))}
            e = M.identity(y)
            v["csim"] = float(e @ src_id) if e is not None and src_id is not None else None
            f, fg = M.flame(y), M.flame(gt)
            if f is not None and fg is not None:
                v["aed"] = float(np.abs(f[0] - fg[0]).mean()); v["apd"] = float(np.abs(f[1] - fg[1]).mean())
            k, kg = M.kp68(y), M.kp68(gt)
            if k is not None and kg is not None:
                v["akd"] = float(np.linalg.norm(k - kg, axis=1).mean())
            vals[str(i)] = v
        have["arms"][arm] = vals
        have.setdefault("fit_px", {})[arm] = float(np.median(fit))
        print(f"  {bench.name} {arm}: {len(vals)} frames, rigid fit {np.median(fit):.2f} px", flush=True)
    cache.write_text(json.dumps(have))
    return have


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="gagavatar")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    arms = args.arms.split(",")
    M = Models("cuda:0")
    per = {}                                              # per[arm][metric] = list over speakers
    frames1 = {}                                          # one bench only: per-frame values, for a block bootstrap
    names = []
    for b in sorted(args.benches):
        h = score_bench(b, arms, args.frames, M)
        common = set.intersection(*[set(h["arms"][a]) for a in arms])
        names.append(b.name)
        print(f"{b.name}: {len(common)} frames", flush=True)
        for a in arms:
            for m in METRICS:
                xs = [h["arms"][a][i].get(m) for i in common]
                xs = [x for x in xs if x is not None]
                per.setdefault(a, {}).setdefault(m, []).append(float(np.mean(xs)) if xs else np.nan)
                frames1.setdefault(a, {})[m] = [h["arms"][a][i].get(m) for i in sorted(common, key=int)]
    rng = np.random.default_rng(0)
    print(f"\n{len(names)} speakers; mean over speakers (paper style). AED/APD are EMICA-based, not the papers' scale.")
    print(f"{'arm':14s} " + " ".join(f"{m.upper()+('↑' if m in HIGHER else '↓'):>8s}" for m in METRICS))
    for a in arms:
        print(f"{a:14s} " + " ".join(f"{np.nanmean(per[a][m]):8.4f}" for m in METRICS))
    one = len(names) == 1
    print(f"\n% vs {args.base} (negative = lower), [95% CI " + ("by bootstrap over blocks of 16 consecutive frames: one clip, "
          "says how stable the number is within that clip only" if one else "over speakers") + "]; 'better' = better for that metric's direction")
    out = {"speakers": names, "per_speaker": per, "vs_base": {}}
    for a in arms:
        if a == args.base:
            continue
        row = []
        for m in METRICS:
            if one:   # 26 Dec 2026: a bootstrap over one speaker is degenerate (CI = the point); resample 16-frame blocks instead
                pr = [(x, y) for x, y in zip(frames1[a][m], frames1[args.base][m]) if x is not None and y is not None]
                X, Y = np.array([q[0] for q in pr], float), np.array([q[1] for q in pr], float)
                nb = max(len(X) // 16, 1)
                blocks = [np.arange(i * 16, min((i + 1) * 16, len(X))) for i in range(nb)]
                boot = []
                for _ in range(4000):
                    idx = np.concatenate([blocks[j] for j in rng.choice(nb, nb)])
                    boot.append(100 * (X[idx].mean() / Y[idx].mean() - 1))
            else:
                X, Y = np.array(per[a][m]), np.array(per[args.base][m]); ok = ~(np.isnan(X) | np.isnan(Y)); X, Y = X[ok], Y[ok]
                boot = [100 * (X[s].mean() / Y[s].mean() - 1) for s in (rng.choice(len(X), len(X)) for _ in range(4000))]
            v, (lo, hi) = 100 * (X.mean() / Y.mean() - 1), np.percentile(boot, [2.5, 97.5])
            good = (lo > 0) if m in HIGHER else (hi < 0); bad = (hi < 0) if m in HIGHER else (lo > 0)
            row.append(f"{m} {v:+.1f}[{lo:+.1f},{hi:+.1f}]{' better' if good else (' worse' if bad else ' ns')}")
            out["vs_base"].setdefault(a, {})[m] = [v, lo, hi]
        print(f"{a:14s} " + "  ".join(row))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
