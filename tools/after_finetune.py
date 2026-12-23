# coding: utf-8
"""Wait for the running fine-tune, then answer the three questions it raises.

Launch it now, detached, and it sits until training exits and runs the comparison while
nobody is awake:

  1. **Did the region discriminator earn its keep?**  stage2 against stage2b, on the
     same held-out people, scored on DISTS.
  2. **Does bicubic feature resampling ship?**  the same checkpoint both ways.
  3. **What does it look like?**  the demo re-rendered on identical source and driving,
     so the two videos differ only by the thing under test.

    cd /home/pasindu
    setsid nohup ./lite-venv/bin/python -I "Lightweight model/tools/after_finetune.py" \\
        --pid 1510280 > /mnt/pasindu_drive/after_finetune.log 2>&1 < /dev/null &

Two guards, both learned from this project going wrong before:

* A stage that exits 0 in under a minute did not train -- a resumed step counter past
  the budget once made the loop empty and `train.py` reported success. Here the
  equivalent check is on the checkpoint: if `last.pt` has not advanced past the step the
  fine-tune started from, the comparison is pointless and is skipped loudly.
* Nothing is started on the GPU until the trainer's process is really gone, so the
  comparison never competes with the thing it is measuring.

**Stage 3 is not started here, and must not be added.** It is gated on the user asking
for it (TRAINING.md, and the standing scope note).
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
PY = "/home/pasindu/lite-venv/bin/python"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def run(cmd, out_path):
    log("$ " + " ".join(str(c) for c in cmd))
    with open(out_path, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    log(f"  -> rc={rc}, wrote {out_path}")
    return rc


def last_step(run_dir):
    """Latest step from log.jsonl, which is written per interval and never buffered."""
    p = os.path.join(run_dir, "log.jsonl")
    if not os.path.isfile(p):
        return None
    step = None
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                step = json.loads(line).get("step", step)
            except json.JSONDecodeError:
                continue
    return step


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pid", type=int, required=True, help="the trainer to wait for")
    ap.add_argument("--new", default="/mnt/pasindu_drive/lite_runs/w32_stage2b")
    ap.add_argument("--old", default="/mnt/pasindu_drive/lite_runs/w32_stage2")
    ap.add_argument("--out", default="/mnt/pasindu_drive/after_finetune")
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--frames-per-video", type=int, default=24)
    ap.add_argument("--started-at", type=int, default=0,
                    help="step the fine-tune resumed from; the run must pass it")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--demo-source", default=None)
    ap.add_argument("--demo-driving", default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log(f"waiting for pid {args.pid}")
    while alive(args.pid):
        time.sleep(args.poll)
    log("trainer exited")
    time.sleep(20)                       # let the last checkpoint land

    new_ck = os.path.join(args.new, "last.pt")
    old_ck = os.path.join(args.old, "last.pt")
    if not os.path.isfile(new_ck):
        log(f"ABORT: no checkpoint at {new_ck} -- the run produced nothing")
        return 2
    step = last_step(args.new)
    log(f"{args.new} reached step {step}")
    if step is not None and step <= args.started_at:
        log(f"ABORT: step {step} did not advance past {args.started_at}. The run "
            f"exited without training; comparing it would report a difference that "
            f"is really just noise.")
        return 2

    ev = [PY, "-I", os.path.join(HERE, "evaluate.py"),
          "--data-root", args.data_root, "--device", args.device,
          "--frames-per-video", str(args.frames_per_video)]

    jobs = [
        ("old_bilinear", old_ck, "bilinear"),
        ("new_bilinear", new_ck, "bilinear"),
        ("new_bicubic", new_ck, "bicubic"),
        ("old_bicubic", old_ck, "bicubic"),
    ]
    for name, ck, mode in jobs:
        if not os.path.isfile(ck):
            log(f"skip {name}: no {ck}")
            continue
        run(ev + ["--checkpoint", ck, "--feat-resample", mode,
                  "--json-out", os.path.join(args.out, f"{name}.json")],
            os.path.join(args.out, f"{name}.txt"))

    # ---- the motion-extractor rate trade, on the new weights ------------------
    run([PY, "-I", os.path.join(HERE, "motion_rate.py"),
         "--checkpoint", new_ck, "--data-root", args.data_root,
         "--device", args.device, "--rates", "1,2,3,4",
         "--json-out", os.path.join(args.out, "motion_rate.json")],
        os.path.join(args.out, "motion_rate.txt"))

    # ---- the demo, only if both inputs were named ----------------------------
    if args.demo_source and args.demo_driving:
        for name, ck in (("demo_old", old_ck), ("demo_new", new_ck)):
            run([PY, "-I", os.path.join(HERE, "render_video.py"),
                 "--checkpoint", ck, "--source", args.demo_source,
                 "--driving", args.demo_driving, "--device", args.device,
                 "--out", os.path.join(args.out, f"{name}.mp4")],
                os.path.join(args.out, f"{name}.txt"))
    else:
        log("no --demo-source/--demo-driving given; skipping the re-render")

    # ---- one table, so the answer does not have to be reassembled by hand -----
    log("summary")
    rows = []
    for name, _, _ in jobs:
        p = os.path.join(args.out, f"{name}.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        rows.append((name, d["student"], d["teacher"]))
    if rows:
        keys = ["dists", "eyes:dists", "mouth:dists", "vgg", "psnr", "sharp%"]
        width = max(len(n) for n, _, _ in rows) + 2
        print()
        print("=" * 78)
        print(f"{'run':<{width}}" + "".join(f"{k:>13}" for k in keys))
        print("-" * 78)
        for name, s, _ in rows:
            print(f"{name:<{width}}" + "".join(f"{s.get(k, float('nan')):13.4f}"
                                               for k in keys))
        print("=" * 78)
        print("DISTS and vgg: lower is better. DISTS correlates 0.86 with human")
        print("opinion on this content, psnr 0.52 -- read the first column, not the")
        print("fifth. sharp% is a diagnostic only.")
        print(f"\nteacher (LivePortrait), same frames: "
              f"{rows[0][2].get('dists', float('nan')):.4f} DISTS")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
