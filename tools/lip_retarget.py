# coding: utf-8
"""Lip retargeting in FLAME space, after LivePortrait's lip retargeting (28 Dec 2026).

The sender's FLAME codes carry about 76% of the real mouth opening (tools/lip_probe.py), so every receiver opens the
mouth too little. LivePortrait corrects its lips with one scalar per frame: the lip-open ratio measured from the
driving frame's 2D landmarks, relative to a neutral frame. This does the same for FLAME: per frame, the jaw opening is
moved so that the FLAME mesh's inner-lip opening ratio follows the real one:

    target(t) = A_flame_neutral(t) + (A_real(t) - A_real_neutral(t))

with A = inner-lip opening / inner-lip width, both in 3D (MediaPipe 3D landmarks; FLAME's 68-point landmark embedding),
and the neutral levels the running 10th percentile over the frames seen so far (causal, so it works in a live call;
the first 2 s use the first 2 s). Only the jaw angle changes; jaw never closes past shut. Writes <bench>/lipfix.npz with
jaw_delta per frame, which files/multiview-bench/render.py applies with --lipfix NAME. Run in the .venv-train env.

    python tools/lip_retarget.py BENCH [BENCH ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), "/mnt/pasindu_drive/semface", str(ROOT / "files/multiview-bench")]

GRID = np.round(np.arange(-0.08, 0.4001, 0.01), 3)      # jaw-angle changes tried, radians


def mp_mouth_3d(video, n_max, frames=None):
    import cv2
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="video", smoothing=False)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want = list(range(n_max)) if frames is None else list(frames)    # cross-reenactment: the driver's sampled frames
    got = {}
    for i in range(max(want) + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = tr.process(rgb, int(round(1000.0 * i / fps)))
        if res.landmarks is None or res.code.no_face:
            got[i] = np.nan
            continue
        h, w = rgb.shape[:2]
        p = res.landmarks[:, :3] * (w, h, w)
        got[i] = np.linalg.norm(p[13] - p[14]) / max(np.linalg.norm(p[78] - p[308]), 1e-6)
    out = [got.get(i, np.nan) for i in want]
    cap.release()
    tr.close()
    out += [np.nan] * (n_max - len(out))
    return np.asarray(out, np.float64)


def running_p10(x, warm):
    out = np.full(len(x), np.nan)
    for t in range(len(x)):
        w = x[:max(t + 1, warm)]
        w = w[np.isfinite(w)]
        if len(w):
            out[t] = np.percentile(w, 10)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--driver-root", type=Path, default=Path("/home/pasindu/hdtf_bench"),
                    help="cross-reenactment benches (cross.json) read the driver's clip from here")
    a = ap.parse_args()
    import cv2
    import torch
    from semface.render.gagavatar import GAGAvatarRenderer

    for b in a.benches:
        with np.load(b / "drive.npz") as z:
            exp = z["expression_code"].astype(np.float32)
            fps = float(z["fps"]) if "fps" in z.files else 25.0
        n = len(exp)
        if (b / "cross.json").is_file():                  # cross-reenactment: driver clip, sampled frames
            cj = json.loads((b / "cross.json").read_text())
            real = mp_mouth_3d(a.driver_root / cj["driver"] / "clip.mp4", n, cj["driver_frames"][:n])
            fps = fps * n / max(cj["driver_frames"][n - 1] - cj["driver_frames"][0] + 1, 1)   # samples per second
        else:
            real = mp_mouth_3d(b / "clip.mp4", n)
        r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=b / "track.pt")
        r.load()
        from gagavatar.libs.flame_model.FLAME import reselect_eyes   # importable once the renderer is loaded
        ref = cv2.cvtColor(cv2.imread(str(b / "ref.png")), cv2.COLOR_BGR2RGB)
        tracked, _, cached = r.track(ref)
        assert cached, f"{b}: reference not tracked yet (render it first)"
        with torch.inference_mode():
            shape = r.build_from_tracked(tracked).state["shape"].float()
            fl = r.flame
            tri = fl.faces_tensor[fl.full_lmk_faces_idx.reshape(-1)].long()
            bw = fl.full_lmk_bary_coords.reshape(-1, 3).float()

            def aperture(e, jaw, eye):
                pts = fl(shape_params=shape.expand(len(e), -1), pose_params=torch.cat([torch.zeros_like(jaw), jaw], -1),
                         expression_params=e, eye_pose_params=eye).float()
                lm = reselect_eyes(pts, (pts[:, tri] * bw[None, :, :, None]).sum(2))
                return ((lm[:, 62] - lm[:, 66]).norm(dim=-1) / (lm[:, 60] - lm[:, 64]).norm(dim=-1).clamp_min(1e-6))

            E = torch.from_numpy(exp).to(r.device)
            table = []                                            # n x len(GRID) apertures
            for d in GRID:
                jaw = E[:, 100:103].clone()
                jaw[:, 0] = torch.maximum(jaw[:, 0] + float(d), torch.minimum(jaw[:, 0], torch.zeros_like(jaw[:, 0])))
                col = [aperture(E[i:i + 256, :100], jaw[i:i + 256], E[i:i + 256, 103:109]) for i in range(0, n, 256)]
                table.append(torch.cat(col).cpu().numpy())
            table = np.stack(table, 1).astype(np.float64)
        i0 = int(np.argmin(np.abs(GRID)))
        flame = table[:, i0]
        warm = max(int(round(2 * fps)), 10)
        target = running_p10(flame, warm) + (real - running_p10(real, warm))
        ok = np.isfinite(target)
        pick = np.where(ok, np.argmin(np.abs(table - np.where(ok, target, 0)[:, None]), 1), i0)
        delta = GRID[pick].astype(np.float32)
        after = table[np.arange(n), pick]
        np.savez_compressed(b / "lipfix.npz", jaw_delta=delta, real=real, flame=flame, after=after, target=target, grid=GRID)

        def amp(x):
            k = np.isfinite(x) & np.isfinite(real)
            return np.corrcoef(x[k], real[k])[0, 1], x[k].std() / real[k].std()
        c0, m0 = amp(flame)
        c1, m1 = amp(after)
        print(f"{b.name}: {n} frames, face in {ok.mean():.0%}; FLAME mouth vs real: corr {c0:+.2f} amp {m0:.2f} -> "
              f"corr {c1:+.2f} amp {m1:.2f}; jaw delta median {np.median(delta):+.3f} p95 {np.percentile(delta, 95):+.3f} rad, "
              f"at grid edge {np.mean((pick == 0) | (pick == len(GRID) - 1)):.0%}", flush=True)
        del r
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
