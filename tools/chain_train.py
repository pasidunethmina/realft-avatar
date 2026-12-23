# coding: utf-8
"""Wait for the teacher pass to finish, then start training -- unattended.

The teacher pass takes most of a day and finishes at an hour nobody wants to sit up for.
This watches it, checks that training can actually start, and starts it. One command,
launched once, and the next thing you look at is a training curve.

    cd /home/pasindu
    setsid nohup ./lite-venv/bin/python -I "Lightweight model/tools/chain_train.py" \\
        > /mnt/pasindu_drive/chain.log 2>&1 < /dev/null &

What it does, in order:

  1. **Preflight now, not later.** Every reason training could fail to start is checked
     before the wait begins, so a problem surfaces while you are awake rather than at 4am
     against a finished teacher pass. Use `--check` to run only this and exit.
  2. **Wait** for the teacher pass: the authoritative signal is `clips_done == clips_total`,
     not the supervisor exiting. If the supervisor dies early, that is a failure, and
     training does *not* start on partial data unless `--start-anyway` says to.
  3. **Run the stages** in order, each resuming from the last one's checkpoint. A stage
     that exits non-zero stops the chain -- stage 2 on a broken stage 1 is wasted days.

Stages come from TRAINING.md section 3: stage 1 (no GAN) -> stage 2 (GAN fine-tune).
Stage 3, the optional 512 head, is not chained by default: whether it is worth training
is a decision to make after looking at stage 2, not in advance.

Nothing here is destructive and nothing is lost by stopping it. The chain holds no state
of its own -- training's own `last.pt` is the state -- so Ctrl-C or SIGTERM at any point
leaves a resumable run behind. Progress appears on the dashboard either way, because the
run directory lives under `--runs`, which `tools/monitor.py` scans.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train.py")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".webm", ".mkv")

_STOP = False


def _on_term(signum, frame):
    global _STOP
    _STOP = True
    print("\n  [chain] stop requested -- will not start another stage", flush=True)


def log(msg):
    print(f"  [{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ the teacher pass
def clips_done(out):
    """A clip counts as done when its first source has motion.npz -- same test the
    teacher pass itself uses to decide what to skip, so the two can never disagree."""
    d = os.path.join(out, "clips")
    if not os.path.isdir(d):
        return 0
    return sum(1 for c in os.listdir(d)
               if os.path.isfile(os.path.join(d, c, "pairs", "src0000", "motion.npz")))


def clips_total(videos):
    if not os.path.isdir(videos):
        return 0
    return sum(1 for f in os.listdir(videos) if f.lower().endswith(VIDEO_EXT))


def teacher_running():
    """-> pid of the supervisor or a worker, or None. Checked by cmdline, not by a pid
    file, so it still works when the pass was started by hand."""
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "run_teacher.py" in cmd or "teacher_pass.py" in cmd:
            return int(pid)
    return None


# --------------------------------------------------------------------- preflight
def vgg_cached():
    """torchvision downloads VGG-19 on first use. In an unattended chain that download
    is a single point of failure, so we require it up front instead."""
    home = os.path.expanduser("~")
    for base in (os.environ.get("TORCH_HOME"), os.path.join(home, ".cache", "torch")):
        if not base:
            continue
        d = os.path.join(base, "hub", "checkpoints")
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith("vgg19-") and f.endswith(".pth"):
                    p = os.path.join(d, f)
                    if os.path.getsize(p) > 400 * 1024 * 1024:
                        return p
    return None


def pick_device(spec):
    """Resolve `--device best` to the emptiest card, at the moment a stage starts.

    The chain starts hours after it is launched, so the right GPU is not knowable now:
    `auto` would take cuda:0, which on this machine is usually somebody else's. This
    ranks by free memory first, then by how idle the card is, and returns a fixed
    `cuda:N` so the whole stage stays on one card.
    """
    if spec != "best":
        return spec
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        if q.returncode != 0:
            return "auto"
        cards = []
        for ln in q.stdout.splitlines():
            c = [x.strip() for x in ln.split(",")]
            if len(c) < 4 or not c[0].isdigit():
                continue
            idx, tot, used, util = int(c[0]), float(c[1]), float(c[2]), float(c[3])
            cards.append((tot - used, -util, idx))
        if not cards:
            return "auto"
        cards.sort(reverse=True)
        free, negutil, idx = cards[0]
        log(f"    device best -> cuda:{idx} ({free:.0f} MB free, {-negutil:.0f}% busy)")
        return f"cuda:{idx}"
    except (OSError, subprocess.SubprocessError):
        return "auto"


def free_gb(path):
    try:
        s = os.statvfs(path)
        return s.f_bavail * s.f_frsize / 1e9
    except OSError:
        return -1.0


def preflight(args):
    """-> list of problems. Empty means training can start."""
    bad = []
    log("preflight:")

    total = clips_total(args.videos)
    done = clips_done(args.data_root)
    if total == 0:
        bad.append(f"no videos found in {args.videos}")
    log(f"    data        {done}/{total} clips done in {args.data_root}")

    if not os.path.isfile(TRAIN):
        bad.append(f"missing {TRAIN}")

    # The training script imports the whole stack; if an import is broken we want to know
    # now. --help exercises the imports without touching a GPU.
    try:
        r = subprocess.run([sys.executable, "-I", TRAIN, "--help"],
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            bad.append("train.py --help failed:\n" + (r.stderr or "")[-600:])
        else:
            log("    imports     train.py loads")
    except (OSError, subprocess.SubprocessError) as e:
        bad.append(f"could not run train.py: {e}")

    if args.no_pretrained_vgg:
        log("    vgg         SKIPPED (--no-pretrained-vgg: perceptual loss is meaningless)")
    else:
        p = vgg_cached()
        if p:
            log(f"    vgg         cached ({os.path.getsize(p)/1e6:.0f} MB)")
        else:
            bad.append("VGG-19 is not in the torch cache. Training's perceptual loss "
                       "needs it (~550 MB). Either pre-download it:\n"
                       "        ./lite-venv/bin/python -c \"from torchvision.models import "
                       "vgg19, VGG19_Weights; vgg19(weights=VGG19_Weights.IMAGENET1K_V1)\"\n"
                       "      or pass --no-pretrained-vgg to train without it.")

    g = free_gb(args.runs)
    log(f"    disk        {g:.0f} GB free where runs are written")
    if 0 <= g < args.need_gb:
        bad.append(f"only {g:.0f} GB free for checkpoints, want {args.need_gb:.0f} GB")

    try:
        import torch
        if torch.cuda.is_available():
            log(f"    gpu         {torch.cuda.device_count()} visible, "
                f"device={args.device}")
        else:
            bad.append("torch reports no CUDA device")
    except Exception as e:
        bad.append(f"torch unusable: {e}")

    return bad


# ------------------------------------------------------------------------ stages
def stage_cmd(stage, args, resume):
    out = os.path.join(args.runs, f"w{args.width}_stage{stage}")
    cmd = [sys.executable, "-I", TRAIN,
           "--data-root", args.data_root, "--width", str(args.width),
           "--stage", str(stage), "--out", out,
           "--device", pick_device(args.device)]
    if stage == 1:
        cmd += ["--batch", str(args.batch), "--steps", str(args.steps1)]
    elif stage == 2:
        cmd += ["--batch", str(max(1, args.batch // 2)), "--steps", str(args.steps2),
                "--lr", "1e-4"]
    elif stage == 3:
        cmd += ["--batch", str(max(1, args.batch // 4)), "--steps", str(args.steps3)]
    if args.no_pretrained_vgg:
        cmd.append("--no-pretrained-vgg")
    # Resume beats --resume-from-last: if this stage already has a checkpoint (the chain
    # was restarted), continue it rather than starting over.
    own = os.path.join(out, "last.pt")
    if os.path.isfile(own):
        cmd += ["--resume", own]
        log(f"    stage {stage} already has a checkpoint -- continuing it")
    elif resume:
        cmd += ["--resume", resume]
    elif args.resume_from:
        # Starting the chain partway through, e.g. --stages 2 after stage 1 was cut
        # short by hand. Without this the stage would start from random weights, which
        # for a GAN fine-tune is silently wrong rather than loudly broken.
        cmd += ["--resume", args.resume_from]
        log(f"    stage {stage} resuming from {args.resume_from}")
    cmd += args.extra
    return cmd, out


def run_stage(stage, args, resume):
    cmd, out = stage_cmd(stage, args, resume)
    os.makedirs(out, exist_ok=True)
    logp = os.path.join(out, "stdout.log")
    log(f"stage {stage}: starting -> {out}")
    log(f"    {' '.join(cmd)}")
    log(f"    output: {logp}")
    t0 = time.time()
    with open(logp, "a", buffering=1) as f:
        f.write(f"\n=== stage {stage} started {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait()
        except KeyboardInterrupt:
            p.terminate()
            rc = p.wait()
    mins = (time.time() - t0) / 60
    ck = os.path.join(out, "last.pt")
    if rc == 0 and mins < 1.0:
        # A stage that exits 0 in under a minute did not train. This has happened for
        # real: a resumed step counter past the stage's budget made the loop empty, and
        # train.py exited reporting success. Trusting rc alone would then hand random
        # weights to the next stage and waste a day before anyone noticed.
        log(f"stage {stage}: exited 0 after only {mins*60:.0f}s -- it cannot have "
            f"trained. Treating this as a failure; see {logp}")
        return None, False
    if rc == 0:
        log(f"stage {stage}: finished in {mins/60:.1f} h")
        return (ck if os.path.isfile(ck) else None), True
    log(f"stage {stage}: FAILED (exit {rc}) after {mins:.0f} min -- see {logp}")
    log(f"    last lines:")
    try:
        with open(logp) as f:
            for ln in f.read().splitlines()[-12:]:
                log(f"      {ln}")
    except OSError:
        pass
    return (ck if os.path.isfile(ck) else None), False


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--videos", default="/mnt/pasindu_drive/hdtf_raw")
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--runs", default="/mnt/pasindu_drive/lite_runs")
    ap.add_argument("--stages", default="1,2",
                    help="stages to run in order (default 1,2; 3 is opt-in)")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32,
                    help="stage 1 batch; stage 2 halves it, stage 3 quarters it")
    ap.add_argument("--steps1", type=int, default=200000)
    ap.add_argument("--steps2", type=int, default=60000)
    ap.add_argument("--steps3", type=int, default=30000)
    ap.add_argument("--device", default="best",
                    help="best picks the emptiest card when a stage starts; cuda:N pins "
                         "one; auto takes cuda:0, which on this machine is often busy")
    ap.add_argument("--no-pretrained-vgg", action="store_true",
                    help="train without the VGG download (perceptual loss meaningless)")

    ap.add_argument("--min-clips", type=int, default=0,
                    help="start once this many clips exist, without waiting for all")
    ap.add_argument("--resume-from", default=None,
                    help="checkpoint for the FIRST stage in --stages, when starting "
                         "partway through (later stages chain from it as usual)")
    ap.add_argument("--start-anyway", action="store_true",
                    help="train on partial data if the teacher pass stops early")
    ap.add_argument("--need-gb", type=float, default=20.0)
    ap.add_argument("--poll", type=float, default=120.0)
    ap.add_argument("--check", action="store_true", help="preflight only, then exit")
    ap.add_argument("--no-wait", action="store_true", help="skip the wait, start now")
    ap.add_argument("extra", nargs="*", default=[],
                    help="extra arguments passed through to train.py")
    args = ap.parse_args()

    for k in ("videos", "data_root", "runs"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    stages = [int(s) for s in args.stages.split(",") if s.strip()]
    os.makedirs(args.runs, exist_ok=True)

    signal.signal(signal.SIGINT, _on_term)
    signal.signal(signal.SIGTERM, _on_term)

    print("=" * 76)
    print("CHAIN -- wait for the teacher pass, then train")
    print("=" * 76)
    log(f"stages {stages} | width {args.width} | runs under {args.runs}")

    bad = preflight(args)
    if bad:
        print()
        log(f"preflight found {len(bad)} problem(s); not waiting:")
        for b in bad:
            print(f"      - {b}")
        print("=" * 76)
        return 1
    log("preflight: all clear")

    if args.check:
        log("--check given; exiting without waiting")
        return 0

    # ---- wait for the teacher pass ----
    if not args.no_wait:
        total = clips_total(args.videos)
        target = args.min_clips if args.min_clips > 0 else total
        log(f"waiting for {target}/{total} clips "
            f"(checking every {args.poll:.0f}s; Ctrl-C is safe)")
        last = -1
        while not _STOP:
            done = clips_done(args.data_root)
            pid = teacher_running()
            if done >= target:
                log(f"teacher pass complete: {done}/{total} clips")
                break
            if pid is None:
                if args.start_anyway:
                    log(f"teacher pass is not running and {done}/{total} done -- "
                        f"--start-anyway given, training on what exists")
                    break
                log(f"teacher pass is NOT running but only {done}/{total} clips are done.")
                log("    It stopped early. Restart it, or pass --start-anyway to train")
                log("    on partial data. Not starting training.")
                return 1
            if done != last:
                last = done
                pct = 100 * done / max(total, 1)
                log(f"    {done}/{total} clips ({pct:.1f}%), teacher pid {pid}")
            time.sleep(args.poll)
        if _STOP:
            log("stopped before training started")
            return 130

    # The split is written by build_datasets on the first run and is deterministic by
    # video id, so it now covers the full dataset rather than the partial one.
    sp = os.path.join(args.data_root, "split.json")
    if os.path.isfile(sp):
        try:
            with open(sp) as f:
                s = json.load(f)
            log(f"note: an earlier split.json covers {len(s.get('train', []))} train "
                f"videos; train.py rewrites it for the full dataset")
        except (OSError, ValueError):
            pass

    # ---- run the stages ----
    resume = None
    for st in stages:
        if _STOP:
            log("stopping before stage " + str(st))
            break
        resume, ok = run_stage(st, args, resume)
        if not ok:
            log("chain stopped: a stage failed, so later stages are not run")
            print("=" * 76)
            return 1

    print("=" * 76)
    log("chain done")
    for st in stages:
        ck = os.path.join(args.runs, f"w{args.width}_stage{st}", "last.pt")
        if os.path.isfile(ck):
            log(f"    stage {st}: {ck}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
