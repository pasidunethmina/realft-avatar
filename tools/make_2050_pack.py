# coding: utf-8
"""Assemble a self-contained folder you can copy to a laptop and run.

The point is to replace an extrapolation with a measurement. Every speed figure in this
project came from a shared Quadro RTX 6000 and was then scaled to the RTX 2050 target by
a ratio somewhere between 3x (compute) and 6x (bandwidth) -- a bracket wide enough to
contain both "passes 15 fps" and "fails". This packs the smallest thing that can settle
it: the renderer, LivePortrait's motion extractor, the stitching network, and a
benchmark, with no training code, no dataset and no LivePortrait checkout.

    ./lite-venv/bin/python -I "Lightweight model/tools/make_2050_pack.py"
    ./lite-venv/bin/python -I "Lightweight model/tools/make_2050_pack.py" \\
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt

Then copy the whole folder across and run `python bench2050.py` inside it.

The renderer checkpoint is stripped on the way in: a training checkpoint carries the
optimiser state and both discriminators and runs to 75 MB, of which inference needs
about 14. Nothing else is rewritten; the LivePortrait modules are copied byte for byte
so the pack cannot silently drift from what the rest of the project runs.
"""

import argparse
import os
import shutil
import sys

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
LP_ROOT = "/home/pasindu/LivePortrait-encodec"
LP_WEIGHTS = os.path.join(LP_ROOT, "pretrained_weights", "liveportrait")

# only what the renderer and the benchmark actually import -- not data.py, losses.py
# or thermal.py, which drag in torchvision and the training stack
LITE_FILES = ["__init__.py", "blocks.py", "compose.py", "generator.py", "kp.py",
              "model.py", "motion.py"]
LP_FILES = [("src/modules/motion_extractor.py", "motion_extractor.py"),
            ("src/modules/convnextv2.py", "convnextv2.py"),
            ("src/modules/util.py", "util.py"),
            ("src/modules/stitching_retargeting_network.py",
             "stitching_retargeting_network.py"),
            ("src/utils/camera.py", "camera.py")]

README = """# RTX 2050 endpoint benchmark

Self-contained. Copy this whole folder to the laptop and run it there.

## Run

    python -m venv venv && . venv/bin/activate      # or use an existing env
    pip install torch numpy pyyaml                  # torch with CUDA for your machine
    python bench2050.py --target-fps 15

Add `--json-out result.json` to keep the numbers.

## What it measures

One endpoint of a **two-way** call, per frame:

| | runs on | why |
|---|---|---|
| LivePortrait M | your own camera frame | produces what you send |
| stitching + LiteRenderer | the incoming packet | produces what you display |

Both run on the same GPU, so an endpoint pays their **sum**. A one-way receiver pays
only the second row -- the script prints both, and they are not interchangeable.

It also measures achieved FP32 throughput and achieved memory bandwidth, so this
result can be compared against another machine by what the cards actually did rather
than by their spec sheets.

Finally it sweeps the motion extractor's rate. M dominates the cost, and running it
every 2nd or 3rd frame with interpolated keypoints is the cheapest route to a target
this machine misses at full rate.

## What it does NOT include

Synthetic inputs: no camera capture, no base-picture encode/decode, no network, no
audio, no display. A real call pays all of those on top, so treat the figure as an
upper bound on achievable frame rate.

## Contents

    bench2050.py   the benchmark
    lite/          the renderer (this project)
    lp/            LivePortrait's motion extractor, stitching and camera maths,
                   copied byte for byte from the main checkout
    weights/       lite_renderer.pt (stripped to inference), motion_extractor.pth,
                   stitching.pth
"""


def strip_checkpoint(src, dst):
    """Keep the model weights and the config; drop optimiser and discriminators."""
    ck = torch.load(src, map_location="cpu")
    out = {"model": ck["model"] if "model" in ck else ck,
           "config": ck.get("config", {}),
           "step": ck.get("step", "?")}
    torch.save(out, dst)
    return os.path.getsize(src), os.path.getsize(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2/last.pt")
    ap.add_argument("--out", default="/mnt/pasindu_drive/rtx2050_pack")
    ap.add_argument("--lp-root", default=LP_ROOT)
    args = ap.parse_args()

    if not os.path.isfile(args.checkpoint):
        print(f"no checkpoint at {args.checkpoint}")
        return 2

    out = args.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    for sub in ("", "lite", "lp", "weights"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    for f in LITE_FILES:
        shutil.copy2(os.path.join(PROJ, "lite", f), os.path.join(out, "lite", f))
    shutil.copy2(os.path.join(HERE, "bench2050.py"), os.path.join(out, "bench2050.py"))

    # LivePortrait's modules use package-relative imports, so they land in a package
    for rel, name in LP_FILES:
        src = os.path.join(args.lp_root, rel)
        if not os.path.isfile(src):
            print(f"missing LivePortrait source: {src}")
            return 2
        shutil.copy2(src, os.path.join(out, "lp", name))
    with open(os.path.join(out, "lp", "__init__.py"), "w") as f:
        f.write('"""LivePortrait modules, copied unchanged -- see ../README.md."""\n')

    # the model config, reduced to the two entries the pack needs
    with open(os.path.join(args.lp_root, "src/config/models.yaml")) as f:
        full = yaml.safe_load(f)
    keep = {"model_params": {
        "motion_extractor_params": full["model_params"]["motion_extractor_params"],
        "stitching_retargeting_module_params":
            full["model_params"]["stitching_retargeting_module_params"]}}
    with open(os.path.join(out, "lp", "models.yaml"), "w") as f:
        yaml.safe_dump(keep, f)

    big, small = strip_checkpoint(args.checkpoint,
                                  os.path.join(out, "weights", "lite_renderer.pt"))
    shutil.copy2(os.path.join(LP_WEIGHTS, "base_models", "motion_extractor.pth"),
                 os.path.join(out, "weights", "motion_extractor.pth"))
    sp = os.path.join(LP_WEIGHTS, "retargeting_models",
                      "stitching_retargeting_module.pth")
    if os.path.isfile(sp):
        shutil.copy2(sp, os.path.join(out, "weights", "stitching.pth"))

    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(README)
    with open(os.path.join(out, "requirements.txt"), "w") as f:
        f.write("torch\nnumpy\npyyaml\n")

    # a test run inside the pack leaves .pyc files behind; they are keyed to this
    # machine's interpreter and have no business travelling to the laptop
    for dp, dns, _ in os.walk(out):
        for d in list(dns):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(dp, d))
                dns.remove(d)

    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(out) for f in fs)
    print(f"pack written to {out}")
    print(f"  checkpoint stripped {big/2**20:.1f} MiB -> {small/2**20:.1f} MiB")
    print(f"  total {total/2**20:.0f} MiB")
    print(f"  source checkpoint: {args.checkpoint}")
    print()
    print("copy it across, then on the laptop:")
    print(f"  cd {os.path.basename(out)} && python bench2050.py --target-fps 15")
    return 0


if __name__ == "__main__":
    sys.exit(main())
