# coding: utf-8
"""
Params, FLOPs and milliseconds per frame for the lightweight receiver, and for
LivePortrait's W + G on the same machine for comparison.

No weights and no data are needed: speed does not depend on the values in the
tensors, so both models are instantiated untrained. This is how the LivePortrait
numbers in README section 1 were produced.

FLOPs count convolutions and matrix products only (multiply-add = 2 FLOPs, via
torch.utils.flop_counter). grid_sample is not counted, so on the small model the
measured milliseconds are the number to trust, not the FLOPs.

Run:
  ./lite-venv/bin/python "Lightweight model/tools/bench.py"                 # GPU + CPU
  ./lite-venv/bin/python "Lightweight model/tools/bench.py" --device cuda --no-teacher
  ./lite-venv/bin/python "Lightweight model/tools/bench.py" --widths 16,32 --iters 100
"""

import argparse
import contextlib
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from lite.model import LiteRenderer, count_parameters  # noqa: E402

LP_ROOT = "/home/pasindu/LivePortrait-encodec"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def flops_of(fn):
    """GFLOPs for one call of `fn`, or None if the counter is unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return None
    try:
        counter = FlopCounterMode(display=False)
        with counter:
            fn()
        return counter.get_total_flops() / 1e9
    except Exception as exc:  # pragma: no cover
        print(f"    (flop counter failed: {type(exc).__name__}: {exc})")
        return None


def time_ms(fn, device, iters=50, warmup=10):
    """Median ms per call. Median, not mean, so one scheduling hiccup cannot skew it."""
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return samples[len(samples) // 2], samples[0]


def autocast_ctx(device, half):
    if half and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def count_kernels(fn, device):
    """Number of CUDA kernel launches in one call, via the profiler.

    This is the quantity that sets the floor on a model this small: at ~5 ms for
    7 GFLOPs the GPU is idle most of the time, waiting for the next launch.
    """
    if device.type != "cuda":
        return None
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sum(e.count for e in prof.key_averages()
                   if e.device_type == DeviceType.CUDA)
    except Exception as exc:
        print(f"    (kernel count failed: {type(exc).__name__}: {exc})")
        return None


def time_cuda_graph(fn, device, iters=50, warmup=10):
    """Replay the whole frame as one captured CUDA graph.

    The README expects ~2-3 ms this way instead of ~5 ms eager, because a replay
    submits the entire graph with a single launch instead of ~200 separate ones.
    Returns (median_ms, best_ms) or None if capture is not possible.
    """
    if device.type != "cuda":
        return None
    try:
        # warm up on a side stream, as CUDA graph capture requires
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()

        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()

        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        return samples[len(samples) // 2], samples[0]
    except Exception as exc:
        print(f"    (CUDA graph capture failed: {type(exc).__name__}: {exc})")
        return None


# ---------------------------------------------------------------------------
# student
# ---------------------------------------------------------------------------
def bench_student(width, device, half, iters, upscale=1, channels_last=True,
                  cuda_graph=False, kernels=False):
    model = LiteRenderer(width=width, upscale=upscale).to(device).eval()
    if channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    bs = 1
    src = torch.rand(bs, 3, 256, 256, device=device)
    if channels_last and device.type == "cuda":
        src = src.to(memory_format=torch.channels_last)
    x_s = torch.rand(bs, 21, 3, device=device) * 1.6 - 0.8
    x_d = torch.rand(bs, 21, 3, device=device) * 1.6 - 0.8
    R = torch.eye(3, device=device).unsqueeze(0).repeat(bs, 1, 1)
    s = torch.ones(bs, 1, device=device)

    _, total = count_parameters(model)

    with torch.no_grad(), autocast_ctx(device, half):
        pyramid = model.encode_source(src)
        per_frame = lambda: model(pyramid, x_s, x_d, R, R, s, s)
        encode = lambda: model.source_encoder(src)

        # the deployment path: reference constants cached once per call
        call_ref = model.prepare_call(src, x_s)
        cached = lambda: model(call_ref["pyramid"], x_s, x_d, R, R, s, s, ref=call_ref)
        ms_cached, _ = time_ms(cached, device, iters=iters)
        k_cached = count_kernels(cached, device) if kernels else None

        g = flops_of(per_frame)
        g_enc = flops_of(encode)
        ms, ms_best = time_ms(per_frame, device, iters=iters)
        ms_enc, _ = time_ms(encode, device, iters=max(5, iters // 5))
        n_kernels = count_kernels(per_frame, device) if kernels else None
        graph = time_cuda_graph(per_frame, device, iters=iters) if cuda_graph else None

        # split the frame cost into motion (replaces W) and generator (replaces G)
        from lite.kp import local_affine_2x2, split_kp
        xy_s, xy_d, z_s, z_d = split_kp(x_s, x_d)
        A = local_affine_2x2(R, R, s, s)
        motion_fn = lambda: model.dense_motion(pyramid["f64"], xy_s, xy_d, z_s, z_d, A)
        motion_out = motion_fn()
        gen_fn = lambda: model.generator(pyramid, motion_out["deformation"], motion_out["occlusion"])
        g_motion, g_gen = flops_of(motion_fn), flops_of(gen_fn)
        ms_motion, _ = time_ms(motion_fn, device, iters=iters)
        ms_gen, _ = time_ms(gen_fn, device, iters=iters)

    return {
        "params_m": total / 1e6,
        "gflops": g,
        "ms": ms,
        "ms_best": ms_best,
        "enc_gflops": g_enc,
        "enc_ms": ms_enc,
        "kernels": n_kernels,
        "graph_ms": graph[0] if graph else None,
        "graph_best": graph[1] if graph else None,
        "motion_gflops": g_motion,
        "gen_gflops": g_gen,
        "motion_ms": ms_motion,
        "gen_ms": ms_gen,
        "cached_ms": ms_cached,
        "cached_kernels": k_cached,
    }


# ---------------------------------------------------------------------------
# teacher (LivePortrait W + G)
# ---------------------------------------------------------------------------
def bench_teacher(device, half, iters):
    if not os.path.isdir(LP_ROOT):
        print(f"  LivePortrait repo not found at {LP_ROOT}; skipping teacher")
        return None
    sys.path.insert(0, LP_ROOT)
    import yaml
    from src.modules.spade_generator import SPADEDecoder
    from src.modules.warping_network import WarpingNetwork

    with open(os.path.join(LP_ROOT, "src/config/models.yaml")) as f:
        cfg = yaml.safe_load(f)["model_params"]

    W = WarpingNetwork(**cfg["warping_module_params"]).to(device).eval()
    G = SPADEDecoder(**cfg["spade_generator_params"]).to(device).eval()

    bs = 1
    # f_s shape from the appearance extractor: (B, 32, 16, 64, 64)
    f_s = torch.rand(bs, 32, 16, 64, 64, device=device)
    x_s = torch.rand(bs, 21, 3, device=device) * 1.6 - 0.8
    x_d = torch.rand(bs, 21, 3, device=device) * 1.6 - 0.8

    pw = sum(p.numel() for p in W.parameters())
    pg = sum(p.numel() for p in G.parameters())

    with torch.no_grad(), autocast_ctx(device, half):
        warp = lambda: W(feature_3d=f_s, kp_driving=x_d, kp_source=x_s)
        out = warp()["out"]
        gen = lambda: G(feature=out)
        both = lambda: G(feature=W(feature_3d=f_s, kp_driving=x_d, kp_source=x_s)["out"])

        gw, gg = flops_of(warp), flops_of(gen)
        msw, _ = time_ms(warp, device, iters=iters)
        msg, _ = time_ms(gen, device, iters=iters)
        msb, msb_best = time_ms(both, device, iters=iters)

    return {
        "params_m": (pw + pg) / 1e6,
        "params_w_m": pw / 1e6,
        "params_g_m": pg / 1e6,
        "gflops": (gw + gg) if (gw and gg) else None,
        "gflops_w": gw,
        "gflops_g": gg,
        "ms": msb,
        "ms_best": msb_best,
        "ms_w": msw,
        "ms_g": msg,
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="16,24,32,48")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads, to match the README's 8-thread numbers")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="disable FP16 autocast on GPU")
    ap.add_argument("--upscale", type=int, default=1, help="2 adds the 512 px pixel-shuffle head")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="also replay the frame as one captured CUDA graph")
    ap.add_argument("--kernels", action="store_true",
                    help="also count CUDA kernel launches per frame")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = True

    if args.device == "auto":
        devices = [torch.device("cuda")] if torch.cuda.is_available() else []
        devices.append(torch.device("cpu"))
    else:
        devices = [torch.device(args.device)]

    widths = [int(w) for w in args.widths.split(",")]

    for device in devices:
        half = (device.type == "cuda") and not args.fp32
        name = device.type
        if device.type == "cuda":
            p = torch.cuda.get_device_properties(0)
            name = f"{p.name} (sm_{p.major}{p.minor})"
        print()
        print("=" * 78)
        print(f"{name} | {'FP16 autocast' if half else 'FP32'} | "
              f"{args.threads} CPU threads | batch 1 | 256x256 out"
              + (" + 512 head" if args.upscale > 1 else ""))
        print("=" * 78)

        rows = []
        for w in widths:
            r = bench_student(w, device, half, args.iters, upscale=args.upscale,
                              cuda_graph=args.cuda_graph, kernels=args.kernels)
            rows.append((f"lite w={w}", r))

        teacher = None
        if not args.no_teacher:
            teacher = bench_teacher(device, half, args.iters)

        hdr = f"{'model':<14} {'params':>9} {'GFLOPs':>9} {'ms/frame':>10} {'best':>8} {'fps':>7}"
        print(hdr)
        print("-" * len(hdr))
        def fmt(value):
            return f"{value:.1f}" if value else "n/a"

        if teacher:
            print(f"{'LivePortrait':<14} {teacher['params_m']:>8.1f}M {fmt(teacher['gflops']):>9} "
                  f"{teacher['ms']:>10.2f} {teacher['ms_best']:>8.2f} {1000/teacher['ms']:>7.1f}")
            print(f"{'  W only':<14} {teacher['params_w_m']:>8.1f}M {fmt(teacher['gflops_w']):>9} "
                  f"{teacher['ms_w']:>10.2f}")
            print(f"{'  G only':<14} {teacher['params_g_m']:>8.1f}M {fmt(teacher['gflops_g']):>9} "
                  f"{teacher['ms_g']:>10.2f}")
        for label, r in rows:
            g = f"{r['gflops']:.1f}" if r["gflops"] else "n/a"
            print(f"{label:<14} {r['params_m']:>8.2f}M {g:>9} "
                  f"{r['ms']:>10.2f} {r['ms_best']:>8.2f} {1000/r['ms']:>7.1f}")

        if any(r["graph_ms"] for _, r in rows):
            print()
            print("as one captured CUDA graph (eager -> graph)")
            for label, r in rows:
                if r["graph_ms"]:
                    print(f"  {label:<12} {r['ms']:>6.2f} ms -> {r['graph_ms']:>6.2f} ms "
                          f"(best {r['graph_best']:.2f}), {1000/r['graph_ms']:>6.1f} fps, "
                          f"{r['ms']/r['graph_ms']:.1f}x")

        if any(r["kernels"] for _, r in rows):
            print()
            print("CUDA kernel launches per frame  (plain -> with reference cache)")
            for label, r in rows:
                if r["kernels"]:
                    ck = r["cached_kernels"] or r["kernels"]
                    print(f"  {label:<12} {r['kernels']:>5} -> {ck:<5} "
                          f"({r['ms']*1000/r['kernels']:.1f} us per launch at {r['ms']:.2f} ms)")

        print()
        print("deployment path: reference constants cached once per call")
        for label, r in rows:
            print(f"  {label:<12} {r['ms']:>6.2f} -> {r['cached_ms']:>6.2f} ms")

        print()
        print("per-part breakdown (motion replaces W, generator replaces G)")
        if teacher:
            print(f"  {'LivePortrait W':<18} {fmt(teacher['gflops_w']):>8} GFLOPs "
                  f"{teacher['ms_w']:>8.2f} ms")
            print(f"  {'LivePortrait G':<18} {fmt(teacher['gflops_g']):>8} GFLOPs "
                  f"{teacher['ms_g']:>8.2f} ms")
        for label, r in rows:
            print(f"  {label + ' motion':<18} {fmt(r['motion_gflops']):>8} GFLOPs "
                  f"{r['motion_ms']:>8.2f} ms"
                  + (f"   ({teacher['gflops_w']/r['motion_gflops']:.0f}x fewer FLOPs than W)"
                     if teacher and r["motion_gflops"] and teacher["gflops_w"] else ""))
            print(f"  {label + ' generator':<18} {fmt(r['gen_gflops']):>8} GFLOPs "
                  f"{r['gen_ms']:>8.2f} ms"
                  + (f"   ({teacher['gflops_g']/r['gen_gflops']:.0f}x fewer FLOPs than G)"
                     if teacher and r["gen_gflops"] and teacher["gflops_g"] else ""))

        print()
        print(f"{'reference encode (once per call)':<34}")
        for label, r in rows:
            g = f"{r['enc_gflops']:.1f}" if r["enc_gflops"] else "n/a"
            print(f"  {label:<12} {g:>8} GFLOPs  {r['enc_ms']:>8.2f} ms")

        if teacher:
            print()
            for label, r in rows:
                sp = teacher["ms"] / r["ms"]
                fl = (teacher["gflops"] / r["gflops"]) if (teacher["gflops"] and r["gflops"]) else None
                flt = f", {fl:.0f}x fewer FLOPs" if fl else ""
                print(f"  {label}: {sp:.1f}x faster than LivePortrait W+G{flt}")


if __name__ == "__main__":
    main()
