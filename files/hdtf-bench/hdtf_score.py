"""Score HDTF one-camera benches against the real frames, pooled over speakers (FINAL_PROTOCOL.md, 22 Dec addendum).

Per bench: video_check.py's measure (MediaPipe eye-landmark aligned 192 px crops of the real frame and of each
render, elliptical face mask; frames where a face is found in the real frame and in EVERY arm), DISTS and
LPIPS(alex), every --step-th frame after the reference. Per-frame values are cached in <bench>/hdtf_frames.json.
Report: per band, mean per speaker, % vs --base, 95% bootstrap CI over speakers; "better k/n" counts speakers.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0 \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/hdtf-bench/hdtf_score.py ~/hdtf_bench/* \\
      --arms gagavatar,semface,ours_realft3,ours_r6a --json out.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

MV = Path(__file__).resolve().parents[1] / "multiview-bench"
spec = importlib.util.spec_from_file_location("video_check", MV / "video_check.py")
vc = importlib.util.module_from_spec(spec); spec.loader.exec_module(vc)

BANDS = [(0, 10), (10, 25), (25, 90), (0, 90)]


@torch.inference_mode()
def frames(bench, arms, step, dists, lp, dev):
    cache = bench / "hdtf_frames.json"
    have = json.loads(cache.read_text()) if cache.is_file() else {"arms": {}}
    todo = [a for a in arms if a not in have["arms"]]
    if todo:
        drive = np.load(bench / "drive.npz")
        want = set(range(1, len(drive["pose"]), step))
        real = vc.crops(bench / "clip.mp4", want)
        rend = {a: vc.crops(bench / "renders/v" / f"{a}.avi", want) for a in todo}
        t = lambda imgs: torch.tensor(np.stack(imgs), device=dev).permute(0, 3, 1, 2).float() / 255
        have["yaw"] = {str(i): float(abs(drive["pose"][i, 0])) for i in sorted(real)}
        for a in todo:
            idx = sorted(set(real) & set(rend[a]))
            vals = {}
            for lo in range(0, len(idx), 16):
                ii = idx[lo:lo + 16]
                x, y = t([real[i] for i in ii]), t([rend[a][i] for i in ii])
                for i, d, l in zip(ii, dists(x, y, batch_average=False).flatten().tolist(),
                                   lp(x, y, normalize=True).flatten().tolist()):
                    vals[str(i)] = [d, l]
            have["arms"][a] = vals
        cache.write_text(json.dumps(have))
    common = set(have["yaw"]).intersection(*[set(have["arms"][a]) for a in arms])
    return {"yaw": {i: have["yaw"][i] for i in common}, **{a: {i: have["arms"][a][i] for i in common} for a in arms}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="gagavatar")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    arms = args.arms.split(",")
    dev = "cuda:0"
    dists, lp = vc.DISTS().eval().to(dev), vc.lpips.LPIPS(net="alex", verbose=False).eval().to(dev)
    per = {}
    for b in sorted(args.benches):
        if not (b / "renders/v").is_dir():
            continue
        f = frames(b, arms, args.step, dists, lp, dev)
        per[b.name] = f
        print(f"{b.name}: {len(f['yaw'])} frames", flush=True)
    rng = np.random.default_rng(0)
    out = {"speakers": sorted(per), "frames": int(sum(len(f["yaw"]) for f in per.values())), "bands": {}}
    print(f"\n{len(per)} speakers, {out['frames']} frames; % vs {args.base}, [95% CI over speakers], ns = CI includes 0")
    for lo, hi in BANDS:
        means = {}                       # arm -> (n_speakers, 2) per-speaker means in this band
        names = []
        for s, f in per.items():
            sel = [i for i, y in f["yaw"].items() if lo <= y < hi]
            if len(sel) < 10:
                continue
            names.append(s)
            for a in arms:
                means.setdefault(a, []).append(np.mean([f[a][i] for i in sel], 0))
        if len(names) < 3:
            continue
        means = {a: np.array(v) for a, v in means.items()}
        row = {"n_speakers": len(names)}
        print(f"|yaw| {lo}-{hi}: {len(names)} speakers")
        for a in arms:
            if a == args.base:
                continue
            cell = []
            for m in (0, 1):
                f = lambda k: 100 * (means[a][k, m].mean() / means[args.base][k, m].mean() - 1)
                boots = [f(rng.integers(0, len(names), len(names))) for _ in range(4000)]
                lo_, hi_ = np.percentile(boots, [2.5, 97.5])
                cell.append([float(f(np.arange(len(names)))), float(lo_), float(hi_)])
            better = int((means[a][:, 0] < means[args.base][:, 0]).sum())
            row[a] = {"dists": cell[0], "lpips": cell[1], "dists_better": better}
            fmt = lambda c: f"{c[0]:+5.1f} [{c[1]:+5.1f},{c[2]:+5.1f}]{'' if c[1] > 0 or c[2] < 0 else ' ns'}"
            print(f"   {a:14s} DISTS {fmt(cell[0])}  LPIPS {fmt(cell[1])}  DISTS better {better}/{len(names)}")
        out["bands"][f"{lo}-{hi}"] = row
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
