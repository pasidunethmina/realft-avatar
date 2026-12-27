"""FVD (Frechet Video Distance) and FID (Frechet Inception Distance) of each arm's renders against the REAL video,
on one or more benches. FID: Inception-v3 pool3 (2048-d, the standard pytorch-fid weights pt_inception-2015-12-05) of
every usable frame's face crop (frames where the real frame and every arm have a face), pooled over benches; it scores
single-frame realism. FVD scores 16-frame clips, so it also sees motion.

Bench layout as files/hdtf-bench, files/vfhq-bench and files/realvid: <bench>/clip.mp4 (real), <bench>/renders/v/<arm>.avi.

Per frame: the face-aligned, elliptically masked 192 px crop of files/multiview-bench/video_check.py (MediaPipe eye
corners -> similarity crop, each image aligned independently), so the real room background and the renders' black
background do not dominate the score. Frames where any arm or the real frame has no face are dropped. Videos are cut
into non-overlapping windows of --window consecutive frames from frame 1 on (frame 0 is the reference photo); a window is
kept only if all its frames are present for every arm. Features: Kinetics-400 I3D logits (400-d), the standard FVD
network (TATS / content-debiased-fvd weights i3d_pretrained_400.pt), input resized to 224, scaled to [-1, 1].

FVD per arm is the Frechet distance between ALL real windows and ALL that arm's windows, pooled over benches. CI: 95%
bootstrap over benches (people) when there are 2 or more, else a bootstrap over windows (one clip: says how stable the
number is within that clip only). FVD needs many windows: a few dozen (one short clip) gives a rank-deficient
covariance, so treat a one-clip FVD as indicative, and the multi-bench number as the one to quote.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=1 \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/fvd_score.py ~/realvid_bench/test1 \\
      --arms gagavatar,semface,ours_r9,ours_r10 --json files/realvid/fvd_test1.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # shared machine: cap BLAS threads
    os.environ.setdefault(_v, "8")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "files/multiview-bench"), str(ROOT)]
from video_check import crops  # noqa: E402
from lite.third_party.i3d.pytorch_i3d import InceptionI3d  # noqa: E402

WEIGHTS = Path.home() / ".cache/lightweight-model/i3d_pretrained_400.pt"
FID_LIBS = "/home/pasindu/fid_libs"          # pytorch-fid 0.3.0 (Apache-2.0), installed with --target; weights in torch hub cache


def frechet(a, b):
    """Frechet distance between the Gaussians fitted to rows of a and b (covariance /N). Few rows: the N x N SVD
    trick; many rows (N > d): through the d x d covariances, which is far cheaper."""
    if min(len(a), len(b)) > a.shape[1]:
        return frechet_mom(moments(a), moments(b))
    a, b = a.astype(np.float64), b.astype(np.float64)
    ma, mb = a.mean(0), b.mean(0)
    x, y = (a - ma) / np.sqrt(len(a)), (b - mb) / np.sqrt(len(b))
    return max(0.0, float(((ma - mb) ** 2).sum() + (x * x).sum() + (y * y).sum()
                          - 2 * np.linalg.svd(x @ y.T, compute_uv=False).sum()))


def moments(a):
    """(n, row sum, A^T A) in float64: sufficient statistics, summable across benches."""
    a = a.astype(np.float64)
    return len(a), a.sum(0), a.T @ a


def _cov(m):
    n, s, S = m
    mu = s / n
    return mu, S / n - np.outer(mu, mu)


def _sqrtm_psd(c):
    w, v = np.linalg.eigh(c)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet_mom(ma, mb, sqrt_a=None):
    """Frechet distance from moments: |mu_a-mu_b|^2 + tr Ca + tr Cb - 2 tr sqrt(Ca^1/2 Cb Ca^1/2)."""
    mua, ca = _cov(ma)
    mub, cb = _cov(mb)
    sa = _sqrtm_psd(ca) if sqrt_a is None else sqrt_a
    ev = np.linalg.eigvalsh(sa @ cb @ sa)
    return max(0.0, float(((mua - mub) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(np.clip(ev, 0, None)).sum()))


def _summed(moms, idx):
    n = sum(moms[i][0] for i in idx)
    return n, sum(moms[i][1] for i in idx), sum(moms[i][2] for i in idx)


@torch.inference_mode()
def features(model, wins, dev):
    out = []
    for i in range(0, len(wins), 8):
        v = torch.from_numpy(np.stack(wins[i:i + 8])).to(dev).float()          # b t h w c, 0..255
        b, t, h, w, c = v.shape
        v = F.interpolate(v.flatten(0, 1).permute(0, 3, 1, 2), size=(224, 224), mode="bilinear", align_corners=False)
        v = v.view(b, t, c, 224, 224).transpose(1, 2) * (2 / 255) - 1            # b c t h w in [-1, 1]
        out.append(model(v).float().cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def inception_features(net, frames, dev):
    out = []
    for i in range(0, len(frames), 32):
        x = torch.from_numpy(np.stack(frames[i:i + 32])).to(dev).permute(0, 3, 1, 2).float() / 255   # 0..1, net resizes to 299
        out.append(net(x)[0].squeeze(-1).squeeze(-1).float().cpu().numpy())
    return np.concatenate(out)


def bench_features(bench, arms, window, model, dev, fid_net):
    cache, fcache = bench / f"fvd_feats_w{window}.npz", bench / "fid_feats.npz"
    keys = ["real", *arms]
    if cache.is_file() and fcache.is_file():
        z, zf = np.load(cache), np.load(fcache)
        if all(k in z and k in zf for k in keys):
            return {k: z[k] for k in keys}, {k: zf[k] for k in keys}
    import cv2
    n = int(cv2.VideoCapture(str(bench / "clip.mp4")).get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(range(1, n))
    vids = {"real": crops(bench / "clip.mp4", want)}
    for a in arms:
        vids[a] = crops(bench / "renders/v" / f"{a}.avi", want)
    starts = [s for s in range(1, n - window + 1, window)
              if all(all(i in v for i in range(s, s + window)) for v in vids.values())]
    feats = {k: features(model, [np.stack([v[i] for i in range(s, s + window)]) for s in starts], dev)
             for k, v in vids.items()} if starts else {k: np.zeros((0, 400), np.float32) for k in vids}
    common = [i for i in range(1, n) if all(i in v for v in vids.values())]
    ffeats = {k: inception_features(fid_net, [v[i] for i in common], dev) for k, v in vids.items()}
    np.savez(cache, **feats)
    np.savez(fcache, **ffeats)
    print(f"  {bench.name}: {len(starts)} windows of {window}, {len(common)} frames for FID", flush=True)
    return feats, ffeats


def report(name, per, arms, base, nboot, unit_label):
    """Frechet distance real vs each arm, pooled over benches; bootstrap over benches (>= 2) or rows (one bench)."""
    per = [p for p in per if len(p["real"])]
    cat = lambda k, idx: np.concatenate([per[i][k] for i in idx])               # noqa: E731
    allb = list(range(len(per)))
    val = {k: frechet(cat("real", allb), cat(k, allb)) for k in arms}
    rng = np.random.default_rng(0)
    if len(per) >= 2:
        unit = "benches (people)"
        mom = {k: [moments(p[k]) for p in per] for k in ["real"] + list(arms)}   # per-bench sufficient stats
        boot = []
        for d in (rng.integers(0, len(per), len(per)) for _ in range(nboot)):
            mr = _summed(mom["real"], d)
            sr = _sqrtm_psd(_cov(mr)[1])
            boot.append({k: frechet_mom(mr, _summed(mom[k], d), sr) for k in arms})
    else:
        unit, nr = f"{unit_label} (one clip)", len(per[0]["real"])
        boot = []
        for _ in range(nboot):
            d = rng.integers(0, nr, nr)
            boot.append({k: frechet(per[0]["real"][d], per[0][k][d]) for k in arms})
    rows = sum(len(p["real"]) for p in per)
    print(f"\n{name}: {len(per)} bench(es), {rows} {unit_label}; 95% CI by bootstrap over {unit}. Lower is better.")
    res = {"rows": rows, "ci_unit": unit, "arms": {}}
    for k in arms:
        v = np.array([b[k] for b in boot])
        line = f"  {k:<12} {val[k]:8.2f} [{np.percentile(v, 2.5):8.2f}, {np.percentile(v, 97.5):8.2f}]"
        r = {"value": val[k], "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        if k != base:
            d = np.array([100 * (b[k] / b[base] - 1) for b in boot])
            pct = 100 * (val[k] / val[base] - 1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            line += f"   vs {base} {pct:+6.1f}% [{lo:+6.1f}, {hi:+6.1f}]" + ("  (not shown)" if lo < 0 < hi else "")
            r.update(pct_vs_base=pct, pct_ci=[float(lo), float(hi)])
        print(line)
        res["arms"][k] = r
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="gagavatar")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--boot-fid", type=int, default=200, help="FID bootstrap draws (2048-d, about 6 s each over many benches)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    arms = a.arms.split(",")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = InceptionI3d(400, in_channels=3)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model = model.eval().to(dev)
    sys.path.insert(0, FID_LIBS)
    from pytorch_fid.inception import InceptionV3
    fid_net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(dev)
    both = [bench_features(b, arms, a.window, model, dev, fid_net) for b in a.benches]
    res = {"benches": [str(b) for b in a.benches], "window": a.window,
           "fvd": report(f"FVD (I3D logits, face crops, {a.window}-frame windows)", [x[0] for x in both], arms, a.base, a.boot, "windows"),
           "fid": report("FID (Inception-v3 pool3, face crops, every usable frame)", [x[1] for x in both], arms, a.base, a.boot_fid, "frames")}
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
