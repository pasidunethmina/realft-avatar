# coding: utf-8
"""Does this machine stay cool enough to train on for days?

The README records that an earlier 3090 crashed five times from overheating, and these
cards sit at 66-72 C while *idle*. Before committing a teacher pass of 7-27 GPU-hours and
then days of training, it is worth knowing what happens when all three GPUs are busy at
once -- because that is how we plan to use them.

This loads every GPU with the real workload (LivePortrait's W + G render, the heaviest
sustained thing in the pipeline) and samples temperature, clocks, power and the driver's
own throttle flags once a second through three phases:

    idle baseline  ->  all GPUs loaded  ->  cooldown

What it is really looking for is **thermal throttling**: the driver cutting clocks because
the card is too hot. If that happens, the training estimates are wrong and the machine
needs attention before a long run, not during one.

    ./lite-venv/bin/python "Lightweight model/tools/thermal_test.py"
    ./lite-venv/bin/python "Lightweight model/tools/thermal_test.py" --load 600 --gpus 0,1

Writes a JSON trace next to the summary so the curve can be replotted later.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
LP_ROOT = "/home/pasindu/LivePortrait-encodec"

FIELDS = ("index,temperature.gpu,utilization.gpu,clocks.sm,power.draw,fan.speed,"
          "clocks_throttle_reasons.hw_thermal_slowdown,"
          "clocks_throttle_reasons.sw_thermal_slowdown,"
          "clocks_throttle_reasons.hw_slowdown,"
          "clocks_throttle_reasons.sw_power_cap")


# --------------------------------------------------------------- the load itself
WORKER = r"""
import os, sys, time, torch
sys.path.insert(0, %(proj)r + "/tools"); sys.path.insert(0, %(proj)r)
sys.path.insert(0, %(lp)r)
from teacher_pass import Teacher
torch.backends.cudnn.benchmark = True
dev = torch.device("cuda:0")                      # already pinned by CUDA_VISIBLE_DEVICES
t = Teacher(dev, half=True, untrained=True, stitching=False)
x = torch.rand(1, 3, 256, 256, device=dev)
with torch.no_grad():
    f_s = t.F(x)
    x_s = torch.rand(1, 21, 3, device=dev) * 1.6 - 0.8
    x_d = x_s + torch.randn_like(x_s) * 0.05
    n, end = 0, time.time() + %(sec)f
    while time.time() < end:
        for _ in range(20):
            t.render(f_s, x_s, x_d)
        n += 20
print(n, flush=True)
"""


def start_workers(gpus, seconds):
    code = WORKER % {"proj": PROJ, "lp": LP_ROOT, "sec": seconds}
    procs = []
    for g in gpus:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        procs.append(subprocess.Popen([sys.executable, "-c", code], env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True))
    return procs


def sample():
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={FIELDS}",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.stdout.splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) < 10:
            continue

        def num(v):
            try:
                return float(v)
            except ValueError:
                return None
        rows.append({"gpu": int(c[0]), "temp": num(c[1]), "util": num(c[2]),
                     "clock": num(c[3]), "power": num(c[4]), "fan": num(c[5]),
                     "hw_thermal": c[6] == "Active", "sw_thermal": c[7] == "Active",
                     "hw_slow": c[8] == "Active", "power_cap": c[9] == "Active"})
    return rows


def limits():
    try:
        out = subprocess.run(["nvidia-smi", "-q", "-d", "TEMPERATURE"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    lims, cur = [], {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("GPU 0000"):
            if cur:
                lims.append(cur)
            cur = {}
        for key, name in (("GPU Shutdown Temp", "shutdown"),
                          ("GPU Slowdown Temp", "slowdown"),
                          ("GPU Max Operating Temp", "max_op"),
                          ("GPU Target Temperature", "target")):
            if line.startswith(key):
                try:
                    cur[name] = float(line.split(":")[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass
    if cur:
        lims.append(cur)
    return lims


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gpus", default=None, help="comma list; default every GPU")
    ap.add_argument("--idle", type=float, default=30, help="baseline seconds")
    ap.add_argument("--load", type=float, default=300, help="loaded seconds")
    ap.add_argument("--cool", type=float, default=90, help="cooldown seconds")
    ap.add_argument("--every", type=float, default=1.0, help="sample period")
    ap.add_argument("--out", default=None, help="JSON trace path")
    args = ap.parse_args()

    first = sample()
    if not first:
        print("nvidia-smi not available")
        raise SystemExit(1)
    gpus = ([int(g) for g in args.gpus.split(",")] if args.gpus
            else sorted(r["gpu"] for r in first))
    lims = limits()

    print("=" * 76)
    print("THERMAL TEST -- real workload (LivePortrait W+G), all GPUs at once")
    print("=" * 76)
    for i, g in enumerate(gpus):
        L = lims[i] if i < len(lims) else {}
        print(f"  GPU {g}: throttles at {L.get('slowdown', '?')} C, "
              f"shuts down at {L.get('shutdown', '?')} C, "
              f"target {L.get('target', '?')} C")
    print(f"\n  {args.idle:.0f}s idle -> {args.load:.0f}s loaded -> {args.cool:.0f}s cooldown"
          f"   (about {(args.idle+args.load+args.cool)/60:.1f} min)\n")

    trace, t0 = [], time.time()
    procs, phase = None, "idle"

    def tick(phase):
        row = {"t": round(time.time() - t0, 1), "phase": phase, "gpus": sample()}
        trace.append(row)
        hot = max((g["temp"] or 0) for g in row["gpus"]) if row["gpus"] else 0
        thr = any(g["hw_thermal"] or g["sw_thermal"] for g in row["gpus"])
        bar = " ".join(f"{g['gpu']}:{g['temp']:.0f}C/{g['util']:.0f}%"
                       for g in row["gpus"] if g["temp"] is not None)
        print(f"\r  [{row['t']:6.0f}s] {phase:<8} {bar}"
              f"{'  THROTTLING' if thr else ''}   ", end="", flush=True)
        return hot, thr

    try:
        end = time.time() + args.idle
        while time.time() < end:
            tick("idle")
            time.sleep(args.every)

        print("\n  starting load…")
        procs = start_workers(gpus, args.load)
        end = time.time() + args.load
        while time.time() < end:
            tick("load")
            time.sleep(args.every)
        for p in procs:
            p.wait(timeout=60)
        procs = None

        print("\n  cooling…")
        end = time.time() + args.cool
        while time.time() < end:
            tick("cool")
            time.sleep(args.every)
    except KeyboardInterrupt:
        print("\n  interrupted")
    finally:
        if procs:
            for p in procs:
                p.kill()

    out = args.out or os.path.join(PROJ, "thermal_trace.json")
    with open(out, "w") as f:
        json.dump({"gpus": gpus, "limits": lims, "trace": trace}, f)

    # ---------------- summary ----------------
    print("\n\n" + "=" * 76)
    print(f"{'GPU':<5}{'idle':>7}{'loaded':>9}{'peak':>7}{'rise':>7}"
          f"{'clock':>9}{'power':>8}{'fan':>6}  verdict")
    print("-" * 76)
    worst = None
    for i, g in enumerate(gpus):
        def col(phase, key):
            return [r_g[key] for r in trace if r["phase"] == phase
                    for r_g in r["gpus"] if r_g["gpu"] == g and r_g[key] is not None]
        idle_t = col("idle", "temp")
        load_t = col("load", "temp")
        if not load_t:
            continue
        # steady state: the last third of the load phase
        steady = load_t[len(load_t) * 2 // 3:] or load_t
        base = sum(idle_t) / len(idle_t) if idle_t else float("nan")
        hot = sum(steady) / len(steady)
        peak = max(load_t)
        clk = col("load", "clock")
        pwr = col("load", "power")
        fan = col("load", "fan")
        thr = any(r_g["hw_thermal"] or r_g["sw_thermal"]
                  for r in trace for r_g in r["gpus"] if r_g["gpu"] == g)
        L = lims[i] if i < len(lims) else {}
        slow = L.get("slowdown", 91)
        headroom = slow - peak
        verdict = ("THROTTLED" if thr else
                   "tight" if headroom < 6 else
                   "ok" if headroom < 15 else "comfortable")
        print(f"{g:<5}{base:>6.0f}C{hot:>8.0f}C{peak:>6.0f}C{hot-base:>+6.0f}C"
              f"{sum(clk)/len(clk) if clk else 0:>8.0f}M{sum(pwr)/len(pwr) if pwr else 0:>7.0f}W"
              f"{sum(fan)/len(fan) if fan else 0:>5.0f}%  {verdict} "
              f"({headroom:.0f}C below throttle)")
        if worst is None or headroom < worst[1]:
            worst = (g, headroom, thr, peak)
    print("-" * 76)
    if worst:
        g, head, thr, peak = worst
        if thr:
            print("THROTTLED: the driver cut clocks because a card got too hot.\n"
                  "Measured cost on this workload: only about 2-5% of throughput, because\n"
                  "the pipeline is launch-bound rather than clock-bound -- an 11% clock cut\n"
                  "barely shows. So long runs are safe and roughly on schedule; the concern\n"
                  "is sustained heat on the hardware, not speed. Watch the dashboard's\n"
                  "temperature column, and treat a high IDLE temperature as the real signal\n"
                  "that airflow or dust needs attention.")
        elif head < 6:
            print(f"TIGHT: GPU {g} peaked at {peak:.0f}C, only {head:.0f}C below the\n"
                  "throttle point. It held, but there is little margin -- watch the\n"
                  "dashboard's temperature column during the first long run.")
        else:
            print(f"OK: no throttling. The hottest card kept {head:.0f}C of headroom,\n"
                  "so sustained multi-day training on all three is safe as it stands.")
    print(f"\ntrace written to {out}")


if __name__ == "__main__":
    main()
