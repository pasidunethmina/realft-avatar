# coding: utf-8
"""Receiver speed on THIS machine: GAGAvatar vs our r10, the same frames, interleaved per frame.

Same method as files/speed-benchmark/time_arms.py on the server (CLAUDE.md section 6): every arm renders the same
driving frames in an order that rotates every frame, each stage timed with a GPU sync before and after, 30 warm-up
frames, median and P95 reported. Sender-side work (face tracking) is excluded: it is the same for every arm.

Arms
  gagavatar          full splat + GAGAvatar's StyleUNet refiner (fp16)          the teacher, as published
  semface            full splat + SemFace's 3.1 M student (fp16)               teammate's receiver
  ours_r10           50k splat + our r10 refiner + 9 px anchor and colour gain  the paper's main model, as deployed
  full_splat_only    full splat, no refiner                                     lower bound
  sparse_splat_only  50k splat, no refiner                                      lower bound

    python bench_4050.py --frames 300 --out results\\speed.json
"""
import argparse
import json
import os
import platform
import sys
import time
from copy import copy
from pathlib import Path

KIT = Path(__file__).resolve().parent
REPO = KIT / "repo"
os.environ.setdefault("TORCH_HOME", str(KIT / "torch_home"))
sys.path[:0] = [str(REPO), str(KIT / "site_extras")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from semface.render.fast_refiner import load_student  # noqa: E402
from semface.render.gagavatar import N_FLAME_VERTS, GAGAvatarRenderer  # noqa: E402


def sparse_avatar(avatar, budget):
    """Keep every moving vertex and the strongest static splats in source order (files/profile-benchmark/render.py)."""
    gs = avatar.state["gs"]
    opacity = gs["opacities"][0, N_FLAME_VERTS:, 0]
    count = min(budget - N_FLAME_VERTS, len(opacity))
    idx = (torch.topk(opacity, count).indices + N_FLAME_VERTS).sort().values
    idx = torch.cat((torch.arange(N_FLAME_VERTS, device=idx.device), idx))
    out = copy(avatar)
    out.state = dict(avatar.state, gs={k: v.index_select(1, idx) for k, v in gs.items()})
    out.state.pop("xyz_buf", None)
    return out


class Anchored(torch.nn.Module):
    """files/multiview-bench/render.py: nothing drawn more than px outside the splat, one RGB gain per person."""

    def __init__(self, model, px=9):
        super().__init__()
        self.model, self.px, self.gain = model, px, None

    def forward(self, x):
        y = self.model(x)
        cov = torch.nn.functional.max_pool2d((x[:, :3].amax(1, keepdim=True) > 4 / 255).to(y.dtype), 2 * self.px + 1, 1, self.px)
        y = y * cov
        return y if self.gain is None else y * self.gain.to(y.dtype)


def rodrigues(v):
    import cv2
    return cv2.Rodrigues(np.asarray(v, np.float64))[0]


@torch.inference_mode()
def colour_gain(r, full, sparse, anchored):
    """render.py anchored(): GAGAvatar vs ours on three neutral poses -> one RGB gain (enrolment-time, no test frame)"""
    num = den = 0
    for yaw in (-20.0, 0.0, 20.0):
        g = cv2_vec(rodrigues([0, np.deg2rad(-yaw), 0]))
        p = dict(expression=np.zeros(100, np.float32), jaw_pose=np.zeros(3, np.float32), eye_pose=np.zeros(6, np.float32), global_pose=g)
        r.student = None
        ref = r.render_flame_tensor(full, p)
        sparse.state["student"] = anchored
        ours = r.render_flame_tensor(sparse, p)
        k = (ref.amax(0) > 12 / 255).float()[None, None]
        k = 1 - torch.nn.functional.max_pool2d(1 - k, 25, 1, 12)
        k[..., 330:, :] = 0
        num, den = num + (ref * k[0]).sum((1, 2)), den + (ours * k[0]).sum((1, 2))
    anchored.gain = (num / den.clamp(min=1)).clamp(0.8, 1.25)[None, :, None, None]


def cv2_vec(R):
    import cv2
    return cv2.Rodrigues(R)[0].ravel().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default="AdamSchiff")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", type=Path, default=KIT / "results" / "speed.json")
    ap.add_argument("--save-frames", action="store_true", help="also write one PNG per arm, to check the output looks right")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    dev = "cuda:0"
    print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__} | {platform.platform()}", flush=True)
    r = GAGAvatarRenderer(device=dev, fp16=True)
    r.load()
    tracked = torch.load(KIT / "refs" / f"{a.ref}_tracked.pt", map_location="cpu", weights_only=False)
    with torch.inference_mode():
        full = r.build_from_tracked(tracked)
        sparse = sparse_avatar(full, 50000)
    full.state.pop("xyz_buf", None)
    z = np.load(KIT / "refs" / f"{a.ref}_frames.npz")
    frames = [{k: z[k][i] for k in ("expression", "jaw_pose", "eye_pose", "global_pose")} for i in range(len(z["expression"]))]

    semface = load_student(REPO / "weights/refiner/student_base.pt", dev, half=True)
    ours = Anchored(load_student(KIT / "weights" / "r10.pt", dev, half=True))
    colour_gain(r, full, sparse, ours)
    sparse.state.pop("student", None)
    arms = {"gagavatar": (full, None, True), "semface": (full, semface, True), "ours_r10": (sparse, ours, True),
            "full_splat_only": (full, None, False), "sparse_splat_only": (sparse, None, False)}
    names = list(arms)
    t = {n: {"splat": [], "refiner": [], "total": []} for n in names}
    sync = torch.cuda.synchronize
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    with torch.inference_mode():
        for i in range(a.warmup + a.frames):
            p = frames[i % len(frames)]
            for n in names[i % len(names):] + names[:i % len(names)]:          # rotate the order every frame
                av, student, refine = arms[n]
                sync(); t0 = time.perf_counter()
                raw = r.render_features(av, p)
                sync(); t1 = time.perf_counter()
                if refine:
                    if student is None:
                        r.student = None
                        out = r.refine(raw).float().clamp(0, 1)
                    else:
                        out = student(raw.half()).float().clamp(0, 1)
                    sync()
                t2 = time.perf_counter()
                if i >= a.warmup:
                    t[n]["splat"].append(1e3 * (t1 - t0)); t[n]["refiner"].append(1e3 * (t2 - t1)); t[n]["total"].append(1e3 * (t2 - t0))
                if a.save_frames and i == a.warmup and refine:
                    import cv2
                    a.out.parent.mkdir(parents=True, exist_ok=True)
                    img = out[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()
                    cv2.imwrite(str(a.out.parent / f"frame_{n}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if i % 50 == 0:
                print(f"  frame {i}/{a.warmup + a.frames}", flush=True)
    gpu = torch.cuda.get_device_name(0)
    base = np.percentile(t["gagavatar"]["total"], 95)
    res = {"gpu": gpu, "torch": torch.__version__, "platform": platform.platform(), "frames": a.frames, "ref": a.ref,
           "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20), "seconds": round(time.time() - t_start, 1),
           "gaussians": {"full": int(full.state["gs"]["xyz"].shape[1]), "sparse": int(sparse.state["gs"]["xyz"].shape[1])}, "arms": {}}
    print(f"\n{gpu}: {a.frames} frames per arm, interleaved")
    print(f"{'arm':18s} {'splat ms':>9s} {'refiner ms':>11s} {'total med':>10s} {'P95':>7s} {'fps(med)':>9s} {'x GAGA (P95)':>13s}")
    for n in names:
        s, f, tot = (np.array(t[n][k]) for k in ("splat", "refiner", "total"))
        med, p95 = float(np.median(tot)), float(np.percentile(tot, 95))
        res["arms"][n] = {"splat_med": float(np.median(s)), "refiner_med": float(np.median(f)), "total_med": med, "total_p95": p95}
        print(f"{n:18s} {np.median(s):9.2f} {np.median(f):11.2f} {med:10.2f} {p95:7.2f} {1e3 / med:9.1f} {base / p95:13.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
