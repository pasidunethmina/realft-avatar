# coding: utf-8
"""Time LiteMotion against LivePortrait's M on the same machine, in wall-clock.

The motion extractor is 41% of an endpoint's frame, so this is the measurement that decides
whether v2 meets its 20 fps floor. Parameter counts and FLOPs are printed, but **they do not
decide anything here**: this pipeline is launch-bound, and this project has already measured
`DenseMotion25D` costing 3.63 ms at 3.5x fewer FLOPs than a 2.03 ms generator. Pick the
preset by the millisecond column.

    ./lite-venv/bin/python -I "Lightweight model/tools/bench_motion.py"
    ... --presets tiny,small,wide --no-teacher      # on a machine without LP weights

Run it on the RTX 2050, not only here. A Quadro RTX 6000 has ~6x the memory bandwidth, and
the ranking between a deep-thin and a shallow-wide network is exactly the kind of thing that
changes with bandwidth.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lite.motion_lite import LiteMotion                       # noqa: E402

LP_ROOT = "/home/pasindu/LivePortrait-encodec"


def time_module(mod, x, iters=100, warmup=20, graph=False):
    """Median ms per call. Median, not mean: one scheduler hiccup should not set the number."""
    cuda = x.is_cuda
    for _ in range(warmup):
        mod(x)
    if cuda:
        torch.cuda.synchronize()

    if graph and cuda:
        # A launch-bound network is what graph capture helps most, so measure it too.
        g = torch.cuda.CUDAGraph()
        static = x.clone()
        with torch.cuda.graph(g):
            mod(static)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return float(torch.tensor(ts).median())

    ts = []
    for _ in range(iters):
        if cuda:
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            mod(x)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        else:
            import time
            t0 = time.perf_counter()
            mod(x)
            ts.append((time.perf_counter() - t0) * 1e3)
    return float(torch.tensor(ts).median())


def gflops(mod, x):
    try:
        from thop import profile
    except ImportError:
        return None
    import copy
    macs, _ = profile(copy.deepcopy(mod), inputs=(x.clone(),), verbose=False)
    return 2 * macs / 1e9


def load_teacher(device, half):
    """LivePortrait's M, weights and all, so the comparison is on one machine."""
    sys.path.insert(0, LP_ROOT)
    import yaml
    from src.modules.motion_extractor import MotionExtractor
    with open(os.path.join(LP_ROOT, "src/config/models.yaml")) as f:
        cfg = yaml.safe_load(f)["model_params"]["motion_extractor_params"]
    m = MotionExtractor(**cfg)
    w = os.path.join(LP_ROOT, "pretrained_weights/liveportrait/base_models/motion_extractor.pth")
    if os.path.isfile(w):
        m.load_state_dict(torch.load(w, map_location="cpu"))
    else:
        print(f"  (no weights at {w}; timing the architecture only)")
    m = m.to(device).eval()
    return m.half() if half else m


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--presets", default="tiny,small,wide")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--fp32", action="store_true", help="default is fp16, as deployed")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    half = (not args.fp32) and device.type == "cuda"
    x = torch.zeros(1, 3, 256, 256, device=device, dtype=torch.half if half else torch.float)
    graph = (not args.no_graph) and device.type == "cuda"

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print("=" * 78)
    print(f"MOTION EXTRACTOR  |  {name}  |  {'fp16' if half else 'fp32'}  |  batch 1, 256px")
    print(f"{args.iters} iterations, median. The ms column decides; FLOPs do not.")
    print("=" * 78)
    print(f"{'model':14}{'params':>10}{'GFLOPs':>9}{'ms':>9}{'ms (graph)':>12}{'vs M':>8}")

    rows = {}
    base = None
    if not args.no_teacher:
        try:
            tea = load_teacher(device, half)
            p = sum(q.numel() for q in tea.parameters()) / 1e6
            fl = gflops(tea, x)
            ms = time_module(tea, x, args.iters)
            msg = time_module(tea, x, args.iters, graph=True) if graph else float("nan")
            base = ms
            rows["LivePortrait M"] = {"params_M": p, "gflops": fl, "ms": ms, "ms_graph": msg}
            print(f"{'LivePortrait M':14}{p:9.2f}M{(fl if fl else float('nan')):9.1f}"
                  f"{ms:9.2f}{msg:12.2f}{1.0:8.2f}x")
            del tea
            torch.cuda.empty_cache() if device.type == "cuda" else None
        except Exception as e:
            print(f"  teacher unavailable: {type(e).__name__}: {e}")

    for pre in [p.strip() for p in args.presets.split(",")]:
        m = LiteMotion(pre).to(device).eval()
        if half:
            m = m.half()
        p = m.num_params() / 1e6
        fl = gflops(m, x)
        ms = time_module(m, x, args.iters)
        msg = time_module(m, x, args.iters, graph=True) if graph else float("nan")
        rows[pre] = {"params_M": p, "gflops": fl, "ms": ms, "ms_graph": msg}
        spd = (base / ms) if base else float("nan")
        print(f"{pre:14}{p:9.2f}M{(fl if fl else float('nan')):9.1f}"
              f"{ms:9.2f}{msg:12.2f}{spd:8.2f}x")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("=" * 78)
    if base:
        print(f"M is 41% of the measured endpoint frame (ARCHITECTURE_V2.md section 2), so a")
        print(f"speedup of S here removes 41% * (1 - 1/S) of the whole frame -- before the")
        print(f"half-rate scheduler, which removes a further ~37% of what is left.")
    print("Nothing above is a quality statement. A fast extractor that predicts the wrong")
    print("keypoints is useless: calibrate against tools/motion_rate.py, which measured")
    print("0.47 px of keypoint error costing +0.0023 DISTS.")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"device": name, "half": half, "rows": rows}, f, indent=1)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
