# coding: utf-8
"""Eye retargeting in FLAME space, after LivePortrait's eye retargeting (28 Dec 2026).

The sender's FLAME codes carry about 70% of the real eyelid motion (tools/lip_probe.py), and r20a draws about what the
codes say. LivePortrait corrects its eyes with one eye-open ratio per eye per frame from the driving frame's landmarks.
This does the same for FLAME. FLAME has no eyelid parameter, so for each eye a direction u in the 100 expression
coefficients is solved once per person: it moves that eye's opening ratio by exactly 1 (to first order), leaves the
other eye's ratio unchanged, and moves the rest of the head as little as possible (least squares over every vertex
farther than --radius from that eye, plus a small ridge). Per frame and per eye, the step s along u is picked from a
grid so that the mesh's eye-opening ratio follows the real one:

    target(t) = A_flame_open(t) + (A_real(t) - A_real_open(t))

with A = eye-aspect ratio (two lid gaps / twice the corner distance), MediaPipe 3D landmarks on the real frame and
FLAME's 68-point embedding (eye points as GAGAvatar's reselect_eyes), and "open" the running median over the frames
seen so far (causal; the first 2 s use the first 2 s). The FLAME gap is signed (canonical head frame, +y up), so lids
never pass through each other. Writes <bench>/eyefix.npz with exp_delta (n x 100), which
files/multiview-bench/render.py adds with --eyefix NAME. Run in the .venv-train env.

    python tools/eye_retarget.py BENCH [BENCH ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), "/mnt/pasindu_drive/semface", str(ROOT / "files/multiview-bench")]

GRID = np.round(np.arange(-0.40, 0.2001, 0.01), 3)          # steps along u tried, in eye-ratio units
# eye-aspect ratio points: corner a, corner b, (upper, lower) pair 1, (upper, lower) pair 2
MP_EYE = {"eye_l": (33, 133, (160, 144), (158, 153)), "eye_r": (362, 263, (385, 380), (387, 373))}
FL_EYE = {"eye_l": (36, 39, (37, 41), (38, 40)), "eye_r": (42, 45, (43, 47), (44, 46))}


def ear(p, a, b, q1, q2, signed=False):
    """p: (..., N, 3). Signed: lid gap along +y (FLAME canonical frame), else the 3D distance."""
    if signed:
        gap = (p[..., q1[0], 1] - p[..., q1[1], 1]) + (p[..., q2[0], 1] - p[..., q2[1], 1])
    else:
        gap = (p[..., q1[0], :] - p[..., q1[1], :]).norm(dim=-1) + (p[..., q2[0], :] - p[..., q2[1], :]).norm(dim=-1)
    return gap / (2 * (p[..., a, :] - p[..., b, :]).norm(dim=-1).clamp_min(1e-6))


def mp_eyes_3d(video, n_max, frames=None):
    import cv2
    import torch
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="video", smoothing=False)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want = list(range(n_max)) if frames is None else list(frames)
    got = {}
    for i in range(max(want) + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = tr.process(rgb, int(round(1000.0 * i / fps)))
        if res.landmarks is None or res.code.no_face:
            got[i] = (np.nan, np.nan)
            continue
        h, w = rgb.shape[:2]
        p = torch.from_numpy(np.asarray(res.landmarks[:, :3] * (w, h, w), np.float64))
        got[i] = tuple(float(ear(p, *MP_EYE[k])) for k in MP_EYE)
    cap.release()
    tr.close()
    out = [got.get(i, (np.nan, np.nan)) for i in want]
    out += [(np.nan, np.nan)] * (n_max - len(out))
    return np.asarray(out, np.float64)                          # n x 2 (eye_l, eye_r)


def running_median(x, warm):
    out = np.full(len(x), np.nan)
    for t in range(len(x)):
        w = x[:max(t + 1, warm)]
        w = w[np.isfinite(w)]
        if len(w):
            out[t] = np.median(w)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--driver-root", type=Path, default=Path("/home/pasindu/hdtf_bench"),
                    help="cross-reenactment benches (cross.json) read the driver's clip from here")
    ap.add_argument("--radius", type=float, default=0.018, help="metres around each eye allowed to move")
    ap.add_argument("--ridge", type=float, default=1e-3)
    a = ap.parse_args()
    import cv2
    import torch
    from semface.render.gagavatar import GAGAvatarRenderer

    for b in a.benches:
        with np.load(b / "drive.npz") as z:
            exp = z["expression_code"].astype(np.float32)
            fps = float(z["fps"]) if "fps" in z.files else 25.0
        n = len(exp)
        if (b / "cross.json").is_file():
            cj = json.loads((b / "cross.json").read_text())
            real = mp_eyes_3d(a.driver_root / cj["driver"] / "clip.mp4", n, cj["driver_frames"][:n])
            fps = fps * n / max(cj["driver_frames"][n - 1] - cj["driver_frames"][0] + 1, 1)
        else:
            real = mp_eyes_3d(b / "clip.mp4", n)
        r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=b / "track.pt")
        r.load()
        from gagavatar.libs.flame_model.FLAME import reselect_eyes
        ref = cv2.cvtColor(cv2.imread(str(b / "ref.png")), cv2.COLOR_BGR2RGB)
        tracked, _, cached = r.track(ref)
        assert cached, f"{b}: reference not tracked yet (render it first)"
        fl = r.flame
        tri = fl.faces_tensor[fl.full_lmk_faces_idx.reshape(-1)].long()
        bw = fl.full_lmk_bary_coords.reshape(-1, 3).float()
        shape = r.build_from_tracked(tracked).state["shape"].float().detach()
        dev = shape.device

        def mesh(e, jaw, eye):
            v = fl(shape_params=shape.expand(len(e), -1), pose_params=torch.cat([torch.zeros_like(jaw), jaw], -1),
                   expression_params=e, eye_pose_params=eye).float()
            lm = reselect_eyes(v, (v[:, tri] * bw[None, :, :, None]).sum(2))
            return v, lm

        def ears(lm, signed):
            return torch.stack([ear(lm, *FL_EYE[k], signed=signed) for k in FL_EYE], -1)

        # 1. per-person directions u_l, u_r at the neutral face (zero expression, jaw and eyes)
        z0 = torch.zeros(1, 100, device=dev, requires_grad=True)
        zj, ze = torch.zeros(1, 3, device=dev), torch.zeros(1, 6, device=dev)
        v0, lm0 = mesh(z0, zj, ze)
        e0 = ears(lm0, True)[0]
        J = torch.stack([torch.autograd.grad(e0[k], z0, retain_graph=True)[0][0] for k in range(2)])   # 2 x 100
        with torch.no_grad():
            sc = float(getattr(fl, "scale", 1.0))                                       # GAGAvatar's FLAME: x5
            Bx = fl.shapedirs[:, :, -100:].float() * sc
            centre = {k: lm0[0, [FL_EYE[k][0], FL_EYE[k][1]]].mean(0) for k in FL_EYE}
            U, report = [], []
            for k_i, k in enumerate(FL_EYE):
                far = (v0[0] - centre[k]).norm(dim=-1) > a.radius * sc                # vertices that should stay put
                far[3931:] = True                                                       # eyeballs: never deformed
                B = Bx[far].reshape(-1, 100).double()
                M = B.T @ B
                M = M + a.ridge * M.diagonal().mean() * torch.eye(100, device=dev, dtype=M.dtype)
                Jd = J.double()
                Mi_J = torch.linalg.solve(M, Jd.T)                                      # 100 x 2
                u = Mi_J @ torch.linalg.solve(Jd @ Mi_J, torch.eye(2, device=dev, dtype=M.dtype)[:, k_i])
                U.append(u.float())
                moved = (B @ u).reshape(-1, 3).norm(dim=-1) / sc * 0.2 * 1000                # mm, for a 0.2 ratio change
                report.append(f"{k} |u| {u.norm():.2f}, other-head motion per 0.2 ratio: max {moved.max():.2f} mm, "
                              f"mean {moved.mean():.3f} mm")
            U = torch.stack(U)                                                          # 2 x 100

            # 2. per-frame tables of the signed FLAME eye ratio along each direction
            E = torch.from_numpy(exp).to(dev)
            def ratios(dexp):
                out = []
                for i in range(0, n, 256):
                    _, lm = mesh(E[i:i + 256, :100] + dexp[i:i + 256], E[i:i + 256, 100:103], E[i:i + 256, 103:109])
                    out.append(ears(lm, True))
                return torch.cat(out).cpu().numpy().astype(np.float64)                # n x 2
            zero = torch.zeros(n, 100, device=dev)
            flame = ratios(zero)
            table = np.stack([np.stack([ratios(zero + float(s) * U[k])[:, k] for s in GRID], 1) for k in range(2)], 0)
        warm = max(int(round(2 * fps)), 10)
        i0 = int(np.argmin(np.abs(GRID)))
        steps = np.zeros((n, 2), np.float32)
        target = np.full((n, 2), np.nan)
        for k in range(2):
            t = running_median(flame[:, k], warm) + (real[:, k] - running_median(real[:, k], warm))
            t = np.maximum(t, 0.0)
            ok = np.isfinite(t)
            target[:, k] = t
            pick = np.where(ok, np.argmin(np.abs(table[k] - np.where(ok, t, 0)[:, None]), 1), i0)
            steps[:, k] = GRID[pick]
        dexp = steps @ U.cpu().numpy()                                                  # n x 100
        with torch.no_grad():
            after = ratios(torch.from_numpy(dexp).to(dev))
        np.savez_compressed(b / "eyefix.npz", exp_delta=dexp.astype(np.float32), steps=steps, directions=U.cpu().numpy(),
                            real=real, flame=flame, after=after, target=target, grid=GRID)

        def amp(x, k):
            m = np.isfinite(x) & np.isfinite(real[:, k])
            return np.corrcoef(x[m], real[m, k])[0, 1], x[m].std() / real[m, k].std()
        line = []
        for k_i, k in enumerate(FL_EYE):
            c0, m0 = amp(flame[:, k_i], k_i)
            c1, m1 = amp(after[:, k_i], k_i)
            line.append(f"{k} corr {c0:+.2f} amp {m0:.2f} -> corr {c1:+.2f} amp {m1:.2f}")
        edge = np.mean((steps == GRID[0]) | (steps == GRID[-1]))
        print(f"{b.name}: {n} frames, face in {np.isfinite(real[:, 0]).mean():.0%}; FLAME eyes vs real: " + "; ".join(line)
              + f"; step median {np.median(steps):+.3f}, at grid edge {edge:.0%}; " + "; ".join(report), flush=True)
        del r
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
