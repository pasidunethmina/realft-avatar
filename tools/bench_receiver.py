# coding: utf-8
"""
The whole RECEIVER path, per frame, not just the renderer.

v1's scope is the receiver. `tools/bench.py` measures the renderer in isolation, which
is the right comparison against LivePortrait's W + G, but it is not what a call pays.
A receiver also pays, every frame:

    packet (70 floats) -> upload to GPU
                       -> rotation matrices + relative-motion composition  (unchanged
                          LivePortrait receiver code, webrtc_conference/motion_codec.py)
                       -> stitching network S
                       -> v1 render
                       -> frame back to CPU for display

Only the render step was replaced, so the rest is a fixed cost that caps how much the
replacement can buy. This script measures each stage and the total, eager and with the
per-frame GPU work captured as one CUDA graph.

Weights are not needed: speed does not depend on them. The sender's motion extractor is
out of scope for v1 (deferred to v2).

    ./lite-venv/bin/python "Lightweight model/tools/bench_receiver.py"
    ./lite-venv/bin/python "Lightweight model/tools/bench_receiver.py" --width 16 --upscale 2
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
LP_ROOT = "/home/pasindu/LivePortrait-encodec"
sys.path.insert(0, PROJ)
sys.path.insert(0, HERE)
sys.path.insert(0, LP_ROOT)

import yaml  # noqa: E402

from bench import autocast_ctx, count_kernels, time_cuda_graph, time_ms  # noqa: E402
from lite.compose import apply_stitching, compose_driving  # noqa: E402
from lite.model import LiteRenderer  # noqa: E402
from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork  # noqa: E402
from src.utils.camera import get_rotation_matrix  # noqa: E402

MIB = 2 ** 20


class Receiver:
    """v1 receiver: unchanged composition, v1 render, frame out."""

    def __init__(self, width, device, upscale=1, stitching=True):
        self.device = device
        self.renderer = LiteRenderer(width=width, upscale=upscale).to(device).eval()
        if device.type == "cuda":
            self.renderer = self.renderer.to(memory_format=torch.channels_last)

        self.stitcher = None
        if stitching:
            cfg = yaml.safe_load(open(os.path.join(LP_ROOT, "src/config/models.yaml")))
            scfg = cfg["model_params"]["stitching_retargeting_module_params"]["stitching"]
            self.stitcher = StitchingRetargetingNetwork(**scfg).to(device).eval()

        # per-call state, as a real receiver holds it
        self.x_c_s = torch.rand(1, 21, 3, device=device) * 1.6 - 0.8   # source canonical kp
        self.x_s = torch.rand(1, 21, 3, device=device) * 1.6 - 0.8     # source transformed kp
        self.R_s = torch.eye(3, device=device).unsqueeze(0)
        self.scale_s = torch.ones(1, 1, device=device)
        self.exp_s = torch.zeros(1, 21, 3, device=device)
        self.t_s = torch.zeros(1, 3, device=device)
        # the reference frame of the stream (first packet), as motion_codec.py keeps it
        self.ref = {"R": torch.eye(3, device=device).unsqueeze(0),
                    "exp": torch.zeros(1, 21, 3, device=device),
                    "scale": torch.ones(1, 1, device=device),
                    "t": torch.zeros(1, 3, device=device)}

        source = torch.rand(1, 3, 256, 256, device=device)
        if device.type == "cuda":
            source = source.to(memory_format=torch.channels_last)
        with torch.no_grad():
            self.call = self.renderer.prepare_call(source, self.x_s)

    # ---- stage 1: the packet arrives (70 floats) ---------------------------
    def packet_numpy(self):
        return {
            "pose": np.array([[2.0, -5.0, 1.0, 1.02]], dtype=np.float32),  # pitch,yaw,roll,scale
            "t": np.array([[0.01, -0.02, 0.0]], dtype=np.float32),
            "exp": np.random.randn(1, 21, 3).astype(np.float32) * 0.01,
        }

    def upload(self, pkt):
        d = self.device
        pose = torch.from_numpy(pkt["pose"]).to(d, non_blocking=True)
        t = torch.from_numpy(pkt["t"]).to(d, non_blocking=True)
        exp = torch.from_numpy(pkt["exp"]).to(d, non_blocking=True)
        return pose, t, exp

    # ---- stage 2a: ours -- device-native, graph-safe (lite/compose.py) -----
    def compose(self, pose, t, exp):
        x_d, R_new, scale_new = compose_driving(
            self.x_c_s, self.R_s, self.exp_s, self.scale_s, self.t_s,
            self.ref, pose, t, exp)
        if self.stitcher is not None:
            x_d = apply_stitching(self.stitcher, self.x_s, x_d)
        return x_d, R_new, scale_new

    # ---- stage 2b: LivePortrait's original, for the comparison -------------
    def compose_livePortrait(self, pose, t, exp):
        pitch, yaw, roll, scale = (pose[:, 0:1], pose[:, 1:2], pose[:, 2:3], pose[:, 3:4])
        R_d = get_rotation_matrix(pitch, yaw, roll)

        R_new = (R_d @ self.ref["R"].permute(0, 2, 1)) @ self.R_s
        delta_new = self.exp_s + (exp - self.ref["exp"])
        scale_new = self.scale_s * (scale / self.ref["scale"])
        t_new = self.t_s + (t - self.ref["t"])

        x_d = scale_new[..., None] * (self.x_c_s @ R_new + delta_new)
        x_d = torch.cat([x_d[:, :, 0:2] + t_new[:, None, 0:2], x_d[:, :, 2:3]], dim=2)

        if self.stitcher is not None:
            feat = torch.cat([self.x_s.reshape(1, -1), x_d.reshape(1, -1)], dim=1)
            delta = self.stitcher(feat)
            x_d = x_d + delta[..., :63].reshape(1, 21, 3)
            x_d = torch.cat([x_d[..., :2] + delta[..., 63:65].reshape(1, 1, 2),
                             x_d[..., 2:3]], dim=2)
        return x_d, R_new, scale_new

    # ---- stage 3: render --------------------------------------------------
    def render(self, x_d, R_d, scale_d):
        return self.renderer(self.call["pyramid"], self.x_s, x_d,
                             self.R_s, R_d, self.scale_s, scale_d, ref=self.call)

    # ---- stage 4: frame out ----------------------------------------------
    @staticmethod
    def to_cpu_frame(img):
        """What display needs: uint8 HWC on the host."""
        x = (img[0].clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0)
        return x.cpu().numpy()

    def frame(self):
        pkt = self.packet_numpy()
        pose, t, exp = self.upload(pkt)
        x_d, R_d, scale_d = self.compose(pose, t, exp)
        img = self.render(x_d, R_d, scale_d)
        return self.to_cpu_frame(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--widths", default=None, help="comma list; overrides --width")
    ap.add_argument("--upscale", type=int, default=1)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--no-stitching", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = device.type == "cuda" and not args.fp32
    torch.backends.cudnn.benchmark = True
    widths = [int(w) for w in args.widths.split(",")] if args.widths else [args.width]

    name = device.type
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        name = f"{p.name} (sm_{p.major}{p.minor})"
    print("=" * 78)
    print(f"RECEIVER path per frame | {name} | {'FP16' if half else 'FP32'} | "
          f"{256*args.upscale} px out | batch 1")
    print("v1 scope: receiver only. The sender's motion extractor is out of scope (v2).")
    print("=" * 78)

    for width in widths:
        rx = Receiver(width, device, upscale=args.upscale,
                      stitching=not args.no_stitching)
        pkt = rx.packet_numpy()

        torch.cuda.empty_cache() if device.type == "cuda" else None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad(), autocast_ctx(device, half):
            pose, t, exp = rx.upload(pkt)
            x_d, R_d, scale_d = rx.compose(pose, t, exp)
            img = rx.render(x_d, R_d, scale_d)

            stages = [
                ("packet upload (70 floats H2D)", lambda: rx.upload(pkt)),
                ("composition, LivePortrait's", lambda: rx.compose_livePortrait(pose, t, exp)),
                ("composition, ours (compose.py)", lambda: rx.compose(pose, t, exp)),
                ("v1 render", lambda: rx.render(x_d, R_d, scale_d)),
                ("frame out (D2H, uint8)", lambda: rx.to_cpu_frame(img)),
                ("FULL receiver frame", rx.frame),
            ]
            rows = []
            for label, fn in stages:
                ms, best = time_ms(fn, device, iters=args.iters)
                rows.append((label, ms, best))

            # the GPU part a deployment would capture: compose + render
            gpu_part = lambda: rx.render(*rx.compose(pose, t, exp))
            graph = time_cuda_graph(gpu_part, device, iters=args.iters)
            k_full = count_kernels(rx.frame, device)

        peak = torch.cuda.max_memory_allocated(device) / MIB if device.type == "cuda" else 0
        print(f"\nwidth {width}:")
        for label, ms, best in rows:
            bar = ""
            if label == "v1 render":
                bar = "  <-- replaced by v1"
            elif label.startswith("composition, Live"):
                bar = "  <-- blocks graph capture"
            print(f"  {label:<32}{ms:>8.3f} ms   (best {best:.3f}){bar}")
        if graph:
            print(f"  {'compose+render as CUDA graph':<32}{graph[0]:>8.3f} ms   "
                  f"(best {graph[1]:.3f})")
            deployed = rows[0][1] + graph[0] + rows[4][1]
            print(f"  {'DEPLOYED frame (H2D+graph+D2H)':<32}{deployed:>8.3f} ms   "
                  f"-> {1000/deployed:.0f} fps ceiling")
        total = rows[-1][1]
        fixed = rows[0][1] + rows[2][1] + rows[4][1]
        print(f"  {'-'*56}")
        print(f"  fixed cost we did NOT replace:  {fixed:.3f} ms "
              f"({fixed/total*100:.0f}% of the frame)")
        print(f"  peak VRAM {peak:.0f} MiB | {k_full} CUDA kernels | "
              f"{1000/total:.0f} fps ceiling from this path alone")
        del rx
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
