# coding: utf-8
"""Mouth quality (lips and teeth) against the real video, per arm.

For every frame, MediaPipe finds the lips in the real clip and, separately, in each rendered video. Each mouth is cut
out with a similarity transform that puts the two mouth corners (landmarks 61, 291) at fixed points of a 192 px
square (lip width 96 px), so framing, scale and roll do not matter and every arm is compared at the same size. Then,
against the real crop: DISTS, LPIPS (alex), and SHARP = Laplacian energy of the crop's centre (lips and teeth) /
the real one's (1.0 = as much fine detail as the real mouth). "open" = frames where the real mouth is in its top 30%
of opening for that clip (teeth usually visible). Lower DISTS/LPIPS is better; SHARP near 1 is better.

    python -I tools/mouth_score.py BENCH [BENCH ...] --arms gagavatar,ours_r15lf,liveportrait --base gagavatar \
        [--json out.json] [--grid out.jpg]

Run in the .venv-train env (MediaPipe, LPIPS) with LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl.
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), "/mnt/pasindu_drive/semface"]
S, L, R, Y = 192, 48, 144, 84          # crop size, corner x positions, corner row


def landmarks(video, n):
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="video", smoothing=False)
    cap = cv2.VideoCapture(str(video))
    frames, lms = [], []
    for i in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        res = tr.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), int(round(40.0 * i)))
        frames.append(bgr)
        lms.append(None if res.landmarks is None or res.code.no_face else res.landmarks[:, :2] * (bgr.shape[1], bgr.shape[0]))
    cap.release()
    tr.close()
    return frames, lms


def mouth_crop(img, p):
    a, b = p[61], p[291]
    d = b - a
    s = (R - L) / max(np.linalg.norm(d), 1e-6)
    c, sn = d / max(np.linalg.norm(d), 1e-6)
    M = np.array([[c, sn], [-sn, c]]) * s                    # rotate the corner line to horizontal, scale
    t = np.array([L, Y]) - M @ a
    return cv2.warpAffine(img, np.hstack([M, t[:, None]]), (S, S), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def sharp(c):
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    return float((lap[Y - 40:Y + 56, L - 8:R + 8] ** 2).mean())


def aperture(p):
    return np.linalg.norm(p[13] - p[14]) / max(np.linalg.norm(p[78] - p[308]), 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--arms", default="gagavatar,ours_r15lf,liveportrait")
    ap.add_argument("--base", default="gagavatar")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--grid", type=Path, help="JPEG of open-mouth crops, real then each arm, 4 frames per bench")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    import lpips
    from lite.third_party.dists import DISTS
    dev = "cuda"
    alex = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dists = DISTS().to(dev).eval()
    tt = lambda c: torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(dev)
    res, grid_rows = {}, []
    for b in a.benches:
        n = int(cv2.VideoCapture(str(b / "renders/v" / f"{arms[0]}.avi")).get(cv2.CAP_PROP_FRAME_COUNT))
        rf, rl = landmarks(b / "clip.mp4", n)
        n = len(rf)
        ap_r = np.array([aperture(p) if p is not None else np.nan for p in rl])
        thr = np.nanpercentile(ap_r, 70)
        per = {}
        crops = {}
        for arm in arms:
            af, al = landmarks(b / "renders/v" / f"{arm}.avi", n)
            rows = []
            for i in range(min(n, len(af))):
                if rl[i] is None or al[i] is None:
                    continue
                cr, ca = mouth_crop(rf[i], rl[i]), mouth_crop(af[i], al[i])
                with torch.no_grad():
                    x, y = tt(ca), tt(cr)
                    rows.append((i, float(dists(x, y)), float(alex(x * 2 - 1, y * 2 - 1)), sharp(ca) / max(sharp(cr), 1e-6),
                                 bool(ap_r[i] >= thr)))
                crops.setdefault(i, {"real": cr})[arm] = ca
            r = np.array([x[1:] for x in rows], np.float64)
            op = r[:, 3] > 0.5
            per[arm] = {"n": len(r), "n_open": int(op.sum()),
                        "dists": r[:, 0].mean(), "lpips": r[:, 1].mean(), "sharp": float(np.median(r[:, 2])),
                        "dists_open": r[op, 0].mean(), "lpips_open": r[op, 1].mean(), "sharp_open": float(np.median(r[op, 2]))}
        res[b.name] = per
        print(f"{b.name}: {n} frames, open-mouth frames {int((ap_r >= thr).sum())}")
        for arm in arms:
            p = per[arm]
            print(f"  {arm:14s} DISTS {p['dists']:.4f} LPIPS {p['lpips']:.4f} SHARP {p['sharp']:.2f}   "
                  f"open: DISTS {p['dists_open']:.4f} LPIPS {p['lpips_open']:.4f} SHARP {p['sharp_open']:.2f}", flush=True)
        if a.grid:
            ok = [i for i in crops if len(crops[i]) == len(arms) + 1 and ap_r[i] >= thr]
            ok = sorted(ok, key=lambda i: -ap_r[i])[:max(1, len(ok) // 3)]
            pick = [ok[j] for j in np.linspace(0, len(ok) - 1, min(4, len(ok))).astype(int)] if ok else []
            for i in pick:
                grid_rows.append(np.hstack([crops[i]["real"]] + [crops[i][arm] for arm in arms]))
    keys = ["dists", "lpips", "sharp", "dists_open", "lpips_open", "sharp_open"]
    mean = {arm: {k: float(np.mean([res[b][arm][k] for b in res])) for k in keys} for arm in arms}
    print(f"\nmean over {len(res)} clip(s); % vs {a.base} [95% CI by bootstrap over clips when there are 4 or more]")
    rng = np.random.default_rng(0)
    names = list(res)
    for arm in arms:
        line = f"  {arm:14s}" + "".join(f" {k} {mean[arm][k]:.4f}" for k in keys)
        if arm != a.base:
            pc = []
            for k in ("dists", "lpips", "dists_open", "lpips_open"):
                v = np.array([res[b][arm][k] / res[b][a.base][k] - 1 for b in names]) * 100
                if len(v) >= 4:
                    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    pc.append(f"{k} {v.mean():+.1f}% [{lo:+.1f},{hi:+.1f}]{' ns' if lo <= 0 <= hi else ''}")
                else:
                    pc.append(f"{k} {v.mean():+.1f}%")
            line += "\n" + " " * 16 + "  ".join(pc)
        print(line)
    if a.json:
        a.json.write_text(json.dumps({"benches": res, "mean": mean, "arms": arms, "base": a.base}, indent=1, default=float))
    if a.grid and grid_rows:
        top = np.zeros((28, grid_rows[0].shape[1], 3), np.uint8)
        for j, t in enumerate(["real"] + arms):
            cv2.putText(top, t, (S * j + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(a.grid), np.vstack([top] + grid_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
