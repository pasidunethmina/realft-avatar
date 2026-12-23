# coding: utf-8
"""What one endpoint of a two-way call costs, on whatever GPU you run this on.

Every speed number in this project so far was measured on a shared Quadro RTX 6000 and
then scaled to the RTX 2050 by a guess: somewhere between the compute ratio (~3x) and
the bandwidth ratio (6x). That bracket spans "comfortably passes 15 fps" and "clearly
fails", so it is not a result. This script replaces the guess with a measurement.

What a bidirectional endpoint pays, PER FRAME, on each laptop:

    its own camera  -> LivePortrait M (motion extractor)   -- to send
    incoming packet -> compose + stitching -> LiteRenderer -- to display

Both run on the same GPU at the same time, so the endpoint cost is their sum. A one-way
receiver pays only the second line; do not quote the receiver figure for a two-way call.

The script also measures the two things that decide how a result here transfers
anywhere else -- achieved FP32 throughput and achieved memory bandwidth -- so the
numbers can be compared against another card honestly rather than by spec-sheet ratio.

    python bench2050.py                     # full report
    python bench2050.py --target-fps 15     # verdict against a target
    python bench2050.py --no-half           # FP32 only

Nothing here needs training data, a checkpoint with optimiser state, or LivePortrait's
full repository: see README.md in this directory.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import yaml  # noqa: E402

from lite.compose import apply_stitching, compose_driving  # noqa: E402
from lite.model import LiteRenderer  # noqa: E402
from lp.camera import get_rotation_matrix  # noqa: E402
from lp.motion_extractor import MotionExtractor  # noqa: E402
from lp.stitching_retargeting_network import StitchingRetargetingNetwork  # noqa: E402

MIB = 2 ** 20


# ----------------------------------------------------------------- timing core

def time_ms(fn, n=100, warmup=20, device=None):
    """Median and best-5% wall time of `fn`, in milliseconds.

    The median is what a call actually experiences on a machine that is also doing
    other things; the best 5% is what the hardware can do when left alone. On a shared
    machine they can differ by 2x, and quoting only one of them is how a benchmark
    turns into a misleading claim.
    """
    for _ in range(warmup):
        fn()
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], ts[max(0, int(len(ts) * 0.05))]


def measure_hardware(device):
    """Achieved FP32 matmul throughput and achieved memory bandwidth.

    Spec sheets quote peak numbers no real kernel reaches. Measuring both here means a
    result from this script can be compared against one from another card by what the
    cards actually did, not by what their datasheets promise.
    """
    out = {}
    if device.type != "cuda":
        return out
    n = 2048
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    med, _ = time_ms(lambda: torch.mm(a, b), n=50, warmup=20, device=device)
    out["tflops"] = (2.0 * n ** 3) / (med / 1000.0) / 1e12

    # Two DISTINCT buffers. Copying a tensor into itself is a no-op the allocator can
    # elide, which reports a bandwidth that is not physically possible -- this measured
    # 19,686 GB/s on a card whose bus does 672 before the test was fixed.
    # 256 MiB each way: at 672 GB/s that is ~1.5 ms, comfortably above the launch and
    # synchronise overhead that swamped the measurement at 64 MiB. Two buffers of this
    # size still fit a 4 GB laptop card with room to spare.
    nelem = 256 * MIB // 4
    sbuf = torch.empty(nelem, device=device, dtype=torch.float32)
    dbuf = torch.empty(nelem, device=device, dtype=torch.float32)
    med, _ = time_ms(lambda: dbuf.copy_(sbuf), n=50, warmup=20, device=device)
    # a copy reads the source once and writes the destination once
    out["bandwidth_gbs"] = (2 * nelem * 4) / (med / 1000.0) / 1e9
    del a, b, sbuf, dbuf
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------- loading

def load_renderer(path, device):
    ck = torch.load(path, map_location="cpu")
    cfg = ck.get("config", {})
    m = LiteRenderer(width=cfg.get("width", 32), upscale=cfg.get("upscale", 1),
                     motion_block_expansion=cfg.get("motion_block_expansion", 32),
                     motion_num_blocks=cfg.get("motion_num_blocks", 4)).to(device).eval()
    sd = ck["model"] if "model" in ck else ck
    own = m.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    m.load_state_dict(keep, strict=False)
    missing = sorted(set(own) - set(keep))
    if missing:
        print(f"  warning: {len(missing)} renderer tensors were not in the checkpoint "
              f"(speed is unaffected, output would not be): {missing[:3]}...")
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def load_motion_extractor(weights_dir, models_yaml, device):
    with open(models_yaml) as f:
        cfg = yaml.safe_load(f)["model_params"]
    M = MotionExtractor(**cfg["motion_extractor_params"])
    M.load_state_dict(torch.load(os.path.join(weights_dir, "motion_extractor.pth"),
                                 map_location="cpu"))
    M.to(device).eval()
    for p in M.parameters():
        p.requires_grad_(False)

    stitcher = None
    sp = os.path.join(weights_dir, "stitching.pth")
    if os.path.isfile(sp):
        ck = torch.load(sp, map_location="cpu")
        scfg = cfg["stitching_retargeting_module_params"]["stitching"]
        stitcher = StitchingRetargetingNetwork(**scfg)
        key = "retarget_shoulder" if "retarget_shoulder" in ck else None
        sd = ck[key] if key else ck
        stitcher.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
        stitcher.to(device).eval()
        for p in stitcher.parameters():
            p.requires_grad_(False)
    return M, stitcher, cfg


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default=os.path.join(HERE, "weights"))
    ap.add_argument("--checkpoint", default=None,
                    help="renderer checkpoint (default: weights/lite_renderer.pt)")
    ap.add_argument("--models-yaml", default=os.path.join(HERE, "lp", "models.yaml"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--no-half", action="store_true", help="skip the FP16 pass")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    ckpt = args.checkpoint or os.path.join(args.weights, "lite_renderer.pt")
    for p in (ckpt, os.path.join(args.weights, "motion_extractor.pth"),
              args.models_yaml):
        if not os.path.isfile(p):
            print(f"missing: {p}")
            print("This directory should contain lite/, lp/ and weights/. If you copied "
                  "only the script, copy the whole folder.")
            return 2

    want_cuda = args.device.startswith("cuda")
    if want_cuda and not torch.cuda.is_available():
        print("no CUDA device visible; falling back to CPU (the numbers will not mean "
              "anything for a laptop GPU target)")
    device = torch.device(args.device if (want_cuda and torch.cuda.is_available())
                          else "cpu")

    print("=" * 76)
    print("BIDIRECTIONAL ENDPOINT COST, measured on this machine")
    print("=" * 76)
    if device.type == "cuda":
        pr = torch.cuda.get_device_properties(device)
        print(f"GPU         : {pr.name}")
        print(f"VRAM        : {pr.total_memory / MIB:.0f} MiB")
        print(f"SMs         : {pr.multi_processor_count}   "
              f"capability {pr.major}.{pr.minor}")
    else:
        print("device      : CPU")
    print(f"torch       : {torch.__version__}")

    hw = measure_hardware(device)
    if hw:
        print(f"achieved    : {hw['tflops']:.2f} TFLOPS FP32, "
              f"{hw['bandwidth_gbs']:.0f} GB/s memory")
        print("              (measured, not from a spec sheet -- quote these when you")
        print("               compare this result against another card)")
    print()

    model, cfg = load_renderer(ckpt, device)
    M, stitcher, mcfg = load_motion_extractor(args.weights, args.models_yaml, device)
    n_lite = sum(p.numel() for p in model.parameters())
    n_m = sum(p.numel() for p in M.parameters())
    print(f"LiteRenderer: {n_lite/1e6:.2f} M params   (width {cfg.get('width')})")
    print(f"LivePortrait M: {n_m/1e6:.2f} M params")
    print(f"stitching   : {'loaded' if stitcher is not None else 'absent'}")
    print()

    results = {}
    modes = [("fp32", False)] + ([] if args.no_half or device.type != "cuda"
                                 else [("fp16", True)])

    for tag, half in modes:
        dt = torch.float16 if half else torch.float32
        ctx = (torch.autocast(device_type="cuda", dtype=torch.float16) if half
               else torch.autocast(device_type="cuda", enabled=False)
               if device.type == "cuda" else _null())

        frame = torch.rand(1, 3, 256, 256, device=device)
        src = torch.rand(1, 3, 256, 256, device=device)
        x_s = (torch.rand(1, 21, 3, device=device) - 0.5) * 0.4
        x_d = x_s + torch.randn_like(x_s) * 0.02
        R = torch.eye(3, device=device)[None]
        sc = torch.ones(1, 1, device=device)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            call = model.prepare_call(src, x_s)

            def run_m():
                with ctx:
                    return M(frame)

            def run_render():
                with ctx:
                    return model(call["pyramid"], x_s, x_d, R, R, sc, sc, ref=call)

            def run_stitch():
                if stitcher is None:
                    return None
                with ctx:
                    return stitcher(torch.cat([x_s.flatten(1), x_d.flatten(1)], dim=1))

            m_med, m_best = time_ms(run_m, args.iters, device=device)
            r_med, r_best = time_ms(run_render, args.iters, device=device)
            s_med, s_best = ((0.0, 0.0) if stitcher is None
                             else time_ms(run_stitch, args.iters, device=device))

        peak = (torch.cuda.max_memory_allocated(device) / MIB
                if device.type == "cuda" else float("nan"))

        results[tag] = {"m": m_med, "m_best": m_best, "render": r_med,
                        "render_best": r_best, "stitch": s_med, "peak_mib": peak}

        print("-" * 76)
        print(f"{tag.upper()}  (median / best 5%, ms per frame)")
        print(f"  motion extractor M (send)      {m_med:8.2f} / {m_best:6.2f}")
        print(f"  stitching          (recv)      {s_med:8.2f} / {s_best:6.2f}")
        print(f"  LiteRenderer       (recv)      {r_med:8.2f} / {r_best:6.2f}")
        endpoint = m_med + s_med + r_med
        recv_only = s_med + r_med
        print(f"  {'-'*44}")
        print(f"  one-way receiver only          {recv_only:8.2f}     "
              f"({1000/max(recv_only,1e-9):6.1f} fps)")
        print(f"  BIDIRECTIONAL endpoint         {endpoint:8.2f}     "
              f"({1000/max(endpoint,1e-9):6.1f} fps)")
        if device.type == "cuda":
            print(f"  peak VRAM                      {peak:8.0f} MiB")
        results[tag]["endpoint"] = endpoint
        results[tag]["recv_only"] = recv_only

        # ---- the M-rate sweep: the one change that moves this number -----------
        print()
        print(f"  M at a reduced rate (keypoints interpolated between):")
        print(f"  {'M runs':>18} {'endpoint ms':>12} {'fps':>8}  {'vs target':>10}")
        for every in (1, 2, 3, 4):
            e = m_med / every + s_med + r_med
            fps = 1000.0 / max(e, 1e-9)
            verdict = "PASS" if fps >= args.target_fps else "fail"
            suffix = {2: "nd", 3: "rd"}.get(every, "th")
            label = "every frame" if every == 1 else f"every {every}{suffix} frame"
            print(f"  {label:>18} {e:12.2f} {fps:8.1f}  {verdict:>10}")
            results[tag][f"every{every}_fps"] = fps

    print("=" * 76)
    best = results.get("fp16", results["fp32"])
    fps = 1000.0 / best["endpoint"]
    print(f"VERDICT at {args.target_fps:.0f} fps target, M every frame: "
          f"{'PASS' if fps >= args.target_fps else 'FAIL'} ({fps:.1f} fps)")
    if fps < args.target_fps:
        need = next((e for e in (2, 3, 4)
                     if best.get(f"every{e}_fps", 0) >= args.target_fps), None)
        if need:
            sfx = {2: "nd", 3: "rd"}.get(need, "th")
            print(f"  running M every {need}{sfx} frame would reach the target "
                  f"({best[f'every{need}_fps']:.1f} fps). That is the cheapest fix: the")
            print(f"  motion extractor is {100*best['m']/best['endpoint']:.0f}% of the "
                  f"cost here, and the renderer is already small.")
        else:
            print("  reducing the M rate alone does not reach it on this machine.")
    print("=" * 76)
    print("Caveats worth stating when you quote these: synthetic inputs, so no camera")
    print("capture, no base-picture encode/decode, no network, no audio, no display.")
    print("A real call pays all of those on top.")

    if args.json_out:
        import json
        with open(args.json_out, "w") as f:
            json.dump({"device": (torch.cuda.get_device_name(device)
                                  if device.type == "cuda" else "cpu"),
                       "hardware": hw, "results": results,
                       "target_fps": args.target_fps}, f, indent=2)
        print(f"wrote {args.json_out}")
    return 0


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    sys.exit(main())
