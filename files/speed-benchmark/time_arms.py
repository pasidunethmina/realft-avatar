"""Receiver speed: GAGAvatar vs SemFace vs the sparse splat, interleaved per frame.

Every arm renders the same driving frames (an Ava-256 benchmark drive, frontal view)
in rotating order, so GPU load drift and warm caches hit all arms alike (CLAUDE.md
section 6, rules 1-3). Each stage is timed on its own with a sync before and after:
splat = FLAME + Gaussian rasterisation (render_features), refiner = 2D refiner.
Sender-side work (MediaPipe, tracking) is excluded: it is identical for every arm.

Arms
  gagavatar        full splat + GAGAvatar's StyleUNet (fp16 autocast, fp32 redo on overflow)
  semface          full splat + SemFace's student_base.pt (base5, 3.1 M, fp16)
  sparse_semface   50k-Gaussian splat + the same student
  sparse_ours_b5   50k splat + our v6.1 sparse-trained base5 refiner
  full_splat_only  full splat, no refiner (a lower bound for approach A)
  sparse_splat_only

    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/speed-benchmark/time_arms.py \\
      ~/ava256/bench/AAN112 --frames 300
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import importlib.util

ROOT = Path(__file__).resolve().parents[2]
# multiview-bench/render.py (SEM paths, view_poses, sparse_avatar), loaded under its own
# name: profile-benchmark/render.py, which it imports, is also called "render".
_spec = importlib.util.spec_from_file_location("mvrender", ROOT / "files/multiview-bench/render.py")
mv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mv)

import torch  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.fast_refiner import load_student  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

OURS = Path("/home/pasindu/lite_runs/splat_refiner/sparse50k_b5/student.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    import cv2
    r = GAGAvatarRenderer(device="cuda:0", fp16=True,
                          track_cache=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    r.load()
    ref = cv2.cvtColor(cv2.imread(str(args.bench / "ref.png")), cv2.COLOR_BGR2RGB)
    tracked, _, _ = r.track(ref)
    full = r.build_from_tracked(tracked)
    sparse, _ = mv.sparse_avatar(full, 50000)
    sparse.state.pop("xyz_buf", None)
    n_full = int(full.state["gs"]["xyz"].shape[1]); n_sparse = int(sparse.state["gs"]["xyz"].shape[1])

    with np.load(args.bench / "drive.npz") as z:
        drive = dict(z)
    motion = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")(drive["blend"], drive["pose"])
    exp = drive["expression_code"]
    gp = mv.view_poses(motion["global_pose"], 0.0, 0.0, -1.0, 1.0)
    frames = [dict(expression=exp[i, :100], jaw_pose=exp[i, 100:103], eye_pose=exp[i, 103:109],
                   global_pose=gp[i]) for i in range(len(exp))]

    semface = load_student(mv.REFINER, "cuda:0", half=True)
    ours = load_student(OURS, "cuda:0", half=True)
    arms = {"gagavatar": (full, None, True), "semface": (full, semface, True),
            "sparse_semface": (sparse, semface, True), "sparse_ours_b5": (sparse, ours, True),
            "full_splat_only": (full, None, False), "sparse_splat_only": (sparse, None, False)}
    names = list(arms)
    t = {a: {"splat": [], "refiner": [], "total": []} for a in names}
    sync = torch.cuda.synchronize
    for i in range(args.warmup + args.frames):
        p = frames[i % len(frames)]
        order = names[i % len(names):] + names[:i % len(names)]       # rotate the order every frame
        for a in order:
            av, student, refine = arms[a]
            sync(); t0 = time.perf_counter()
            raw = r.render_features(av, p)
            sync(); t1 = time.perf_counter()
            if refine:
                r.student = student
                out = r.refine(raw).float().clamp(0, 1)
                sync()
            t2 = time.perf_counter()
            if i >= args.warmup:
                t[a]["splat"].append(1e3 * (t1 - t0)); t[a]["refiner"].append(1e3 * (t2 - t1))
                t[a]["total"].append(1e3 * (t2 - t0))
    r.student = None

    gpu = torch.cuda.get_device_name(0)
    print(f"{gpu}; {args.frames} frames per arm, interleaved; full splat {n_full} Gaussians, sparse {n_sparse}")
    print(f"{'arm':18s} {'splat ms':>9s} {'refiner ms':>11s} {'total med':>10s} {'P95':>7s} {'fps(med)':>9s} {'x GAGA (P95)':>13s}")
    base = np.percentile(t["gagavatar"]["total"], 95)
    out = {"gpu": gpu, "frames": args.frames, "gaussians": {"full": n_full, "sparse": n_sparse}, "arms": {}}
    for a in names:
        s, f, tot = (np.array(t[a][k]) for k in ("splat", "refiner", "total"))
        med, p95 = np.median(tot), np.percentile(tot, 95)
        out["arms"][a] = {"splat_med": float(np.median(s)), "refiner_med": float(np.median(f)),
                          "total_med": float(med), "total_p95": float(p95)}
        print(f"{a:18s} {np.median(s):9.2f} {np.median(f):11.2f} {med:10.2f} {p95:7.2f} {1e3 / med:9.1f} {base / p95:13.2f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
