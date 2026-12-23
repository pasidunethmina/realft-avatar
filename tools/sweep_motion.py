# coding: utf-8
"""
Sweep the dense-motion hourglass, which tools/bench.py showed to be the time
bottleneck: 3.63 ms of a 5.3-5.8 ms frame, despite using fewer FLOPs than the
generator. Its cost is also independent of `width`, because f64 is compressed to 4
channels before it enters -- so the generator width is the wrong dial for speed and
this is the right one.

Reports params, FLOPs and ms per frame (eager and as a CUDA graph) for combinations of
`motion_block_expansion` and `motion_num_blocks`, at a fixed generator width.

    ./lite-venv/bin/python "Lightweight model/tools/sweep_motion.py"
    ./lite-venv/bin/python "Lightweight model/tools/sweep_motion.py" --width 16 --iters 80
"""

import argparse
import itertools
import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from bench import autocast_ctx, count_kernels, flops_of, time_cuda_graph, time_ms  # noqa: E402
from lite.kp import local_affine_2x2, split_kp                                      # noqa: E402
from lite.model import LiteRenderer, count_parameters                               # noqa: E402


def measure(width, be, nb, device, half, iters, graph=True):
    model = LiteRenderer(width=width, motion_block_expansion=be,
                         motion_num_blocks=nb).to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    src = torch.rand(1, 3, 256, 256, device=device)
    if device.type == "cuda":
        src = src.to(memory_format=torch.channels_last)
    x_s = torch.rand(1, 21, 3, device=device) * 1.6 - 0.8
    x_d = torch.rand(1, 21, 3, device=device) * 1.6 - 0.8
    R = torch.eye(3, device=device).unsqueeze(0)
    s = torch.ones(1, 1, device=device)

    _, total = count_parameters(model)
    with torch.no_grad(), autocast_ctx(device, half):
        pyr = model.encode_source(src)
        frame = lambda: model(pyr, x_s, x_d, R, R, s, s)

        xy_s, xy_d, z_s, z_d = split_kp(x_s, x_d)
        A = local_affine_2x2(R, R, s, s)
        motion = lambda: model.dense_motion(pyr["f64"], xy_s, xy_d, z_s, z_d, A)

        g_all, g_mot = flops_of(frame), flops_of(motion)
        ms_all, _ = time_ms(frame, device, iters=iters)
        ms_mot, _ = time_ms(motion, device, iters=iters)
        k = count_kernels(frame, device)
        gr = time_cuda_graph(frame, device, iters=iters) if graph else None

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"params": total / 1e6, "gflops": g_all, "gflops_motion": g_mot,
            "ms": ms_all, "ms_motion": ms_mot, "kernels": k,
            "graph_ms": gr[0] if gr else None}


def run_one_in_subprocess(width, be, nb, iters, graph, fp32):
    """Measure one config in a FRESH process.

    Necessary, not fussiness: measuring several configs in one process gave
    non-monotonic nonsense (the default config read 9.87 ms here against 5.84 ms in a
    clean run). FlopCounterMode's dispatch mode, the profiler, cuDNN's autotune cache
    and the memory pools retained by each CUDA-graph capture all persist and perturb
    later timings in the same process. Graph replays were stable throughout, which is
    what pointed at host-side contamination rather than real differences.
    """
    cmd = [sys.executable, os.path.abspath(__file__), "--single",
           "--width", str(width), "--block-expansions", str(be),
           "--num-blocks", str(nb), "--iters", str(iters)]
    if not graph:
        cmd.append("--no-graph")
    if fp32:
        cmd.append("--fp32")
    out = subprocess.run(cmd, capture_output=True, text=True, env=os.environ)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(f"subprocess gave no result for be={be} nb={nb}:\n"
                       f"{out.stdout[-2000:]}\n{out.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--block-expansions", default="16,24,32")
    ap.add_argument("--num-blocks", default="3,4,5")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--single", action="store_true",
                    help="internal: measure one config and print it as JSON")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = device.type == "cuda" and not args.fp32
    torch.backends.cudnn.benchmark = True

    bes = [int(x) for x in args.block_expansions.split(",")]
    nbs = [int(x) for x in args.num_blocks.split(",")]

    if args.single:
        r = measure(args.width, bes[0], nbs[0], device, half, args.iters,
                    graph=not args.no_graph)
        print("RESULT " + json.dumps(r))
        return

    name = device.type
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        name = f"{p.name} (sm_{p.major}{p.minor})"
    print("=" * 86)
    print(f"motion hourglass sweep | generator width {args.width} | {name} | "
          f"{'FP16' if half else 'FP32'}")
    print("=" * 86)
    hdr = (f"{'blk_exp':>8}{'blocks':>8}{'params':>10}{'GFLOPs':>9}"
           f"{'motion G':>10}{'ms':>8}{'motion ms':>11}{'graph ms':>10}{'kernels':>9}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for be, nb in itertools.product(bes, nbs):
        r = run_one_in_subprocess(args.width, be, nb, args.iters,
                                  not args.no_graph, args.fp32)
        rows.append(((be, nb), r))
        print(f"{be:>8}{nb:>8}{r['params']:>9.2f}M{r['gflops'] or 0:>9.1f}"
              f"{r['gflops_motion'] or 0:>10.1f}{r['ms']:>8.2f}{r['ms_motion']:>11.2f}"
              f"{(r['graph_ms'] or 0):>10.2f}{r['kernels'] or 0:>9}")

    base = dict(rows)[(32, 4)] if (32, 4) in dict(rows) else rows[0][1]
    print()
    print(f"relative to blk_exp=32, blocks=4 (the current default: "
          f"{base['ms']:.2f} ms eager, {base['params']:.2f} M):")
    for (be, nb), r in rows:
        if (be, nb) == (32, 4):
            continue
        d_ms = (base["ms"] - r["ms"]) / base["ms"] * 100
        d_p = (base["params"] - r["params"]) / base["params"] * 100
        print(f"  blk_exp={be:<3} blocks={nb}:  {d_ms:+5.1f}% time, {d_p:+5.1f}% params"
              f"  -> {r['ms']:.2f} ms, {r['params']:.2f} M")
    print()
    print("Time saved here is real but capacity is not free: the motion network is what")
    print("turns 21 keypoints into a dense flow, so trimming it too far will cost")
    print("accuracy. Pick from this table only after the first trained baseline exists.")


if __name__ == "__main__":
    main()
