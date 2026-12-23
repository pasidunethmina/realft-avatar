# coding: utf-8
"""
Memory footprint of the lightweight receiver: GPU for inference and training.

Inference is what a call pays per peer. Training memory sets the batch size, and
for a model this small it is dominated by activations, not weights -- so it scales
almost linearly with batch size (README section 3: "batch size is limited by
activations, not weights").

Run:
  ./lite-venv/bin/python "Lightweight model/tools/memcheck.py"
  ./lite-venv/bin/python "Lightweight model/tools/memcheck.py --batches 4,8,16,32"
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from lite.model import LiteRenderer, count_parameters  # noqa: E402

MIB = 2 ** 20


def fresh(device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def inference_mem(width, device, half=True, upscale=1):
    model = LiteRenderer(width=width, upscale=upscale).to(device).eval()
    model = model.to(memory_format=torch.channels_last)
    fresh(device)
    base = torch.cuda.memory_allocated(device)

    src = torch.rand(1, 3, 256, 256, device=device).to(memory_format=torch.channels_last)
    x_s = torch.rand(1, 21, 3, device=device)
    x_d = torch.rand(1, 21, 3, device=device)
    R = torch.eye(3, device=device).unsqueeze(0)
    s = torch.ones(1, 1, device=device)

    ctx = torch.autocast("cuda", dtype=torch.float16) if half else torch.enable_grad()
    with torch.no_grad(), ctx:
        pyramid = model.encode_source(src)
        after_pyramid = torch.cuda.memory_allocated(device)
        for _ in range(3):
            model(pyramid, x_s, x_d, R, R, s, s)
    peak = torch.cuda.max_memory_allocated(device)

    _, params = count_parameters(model)
    return {
        "params_mib": params * 4 / MIB,          # fp32 master weights as held
        "weights_mib": base / MIB,
        "pyramid_mib": (after_pyramid - base) / MIB,
        "peak_mib": peak / MIB,
    }


def make_vgg_features(device):
    """VGG-19 feature trunk for a perceptual-loss memory estimate.

    Weights are left random on purpose: memory depends on the shapes, not the
    values, so this needs no 550 MB download. Up to relu4_4 (index 27), which is
    the usual depth for a perceptual pyramid.
    """
    from torchvision.models import vgg19
    net = vgg19(weights=None).features[:28].to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def training_mem(width, device, batch, half=True, vgg=None):
    model = LiteRenderer(width=width).to(device).train()
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    fresh(device)

    src = torch.rand(batch, 3, 256, 256, device=device).to(memory_format=torch.channels_last)
    tgt = torch.rand(batch, 3, 256, 256, device=device).to(memory_format=torch.channels_last)
    x_s = torch.rand(batch, 21, 3, device=device)
    x_d = torch.rand(batch, 21, 3, device=device)
    R = torch.eye(3, device=device).unsqueeze(0).repeat(batch, 1, 1)
    s = torch.ones(batch, 1, device=device)

    try:
        for _ in range(2):   # two steps: the second includes optimiser state
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                out = model.render(src, x_s, x_d, R, R, s, s)
                loss = torch.nn.functional.l1_loss(out.float(), tgt.float())
                if vgg is not None:
                    # perceptual term: VGG on the prediction must keep activations
                    # for backward; on the target it need not
                    f_out = vgg(out)
                    with torch.no_grad():
                        f_tgt = vgg(tgt)
                    loss = loss + torch.nn.functional.l1_loss(f_out.float(), f_tgt.float())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        peak = torch.cuda.max_memory_allocated(device)
        return {"ok": True, "peak_mib": peak / MIB, "per_sample_mib": peak / MIB / batch}
    except torch.cuda.OutOfMemoryError:
        return {"ok": False}
    finally:
        del model, opt, src, tgt
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="16,32")
    ap.add_argument("--batches", default="1,4,8,16,32,64")
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device")
        return
    device = torch.device("cuda")
    half = not args.fp32
    p = torch.cuda.get_device_properties(0)

    print("=" * 74)
    print(f"{p.name} | {p.total_memory/2**30:.1f} GiB total | "
          f"{'FP16 autocast' if half else 'FP32'}")
    print("=" * 74)

    widths = [int(w) for w in args.widths.split(",")]
    batches = [int(b) for b in args.batches.split(",")]

    print("\nINFERENCE (per peer in a call, batch 1, 256x256)")
    print(f"  {'width':<8}{'weights':>10}{'pyramid':>10}{'peak':>10}")
    for w in widths:
        r = inference_mem(w, device, half)
        print(f"  {w:<8}{r['weights_mib']:>9.1f}M{r['pyramid_mib']:>9.1f}M{r['peak_mib']:>9.1f}M")

    for use_vgg in (False, True):
        vgg = None
        if use_vgg:
            try:
                vgg = make_vgg_features(device)
            except Exception as exc:
                print(f"\n(VGG estimate unavailable: {type(exc).__name__}: {exc})")
                continue
            label = "TRAINING with VGG-19 perceptual loss (to relu4_4)"
        else:
            label = "TRAINING with L1 only (floor)"
        print(f"\n{label}  [Adam + GradScaler, peak allocated]")
        for w in widths:
            print(f"  width {w}:")
            print(f"    {'batch':<8}{'peak':>10}{'per sample':>13}{'fits 24GiB':>12}{'fits 16GiB':>12}")
            for b in batches:
                r = training_mem(w, device, b, half, vgg=vgg)
                if not r["ok"]:
                    print(f"    {b:<8}{'OOM':>10}")
                    break
                print(f"    {b:<8}{r['peak_mib']:>9.0f}M{r['per_sample_mib']:>12.0f}M"
                      f"{'yes' if r['peak_mib'] < 24*1024*0.9 else 'no':>12}"
                      f"{'yes' if r['peak_mib'] < 16*1024*0.9 else 'no':>12}")
        del vgg
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
