# coding: utf-8
"""Run the teacher pass on whatever GPUs happen to be free, and keep adapting.

`aberdeen` has seven users. At the time of writing another user's training job held GPUs
0 and 1 at 97% with 16 GB each, while GPU 2 sat completely idle. A fixed plan -- "three
workers, one per GPU" -- would either fight that job for memory or sit waiting for it.

So this supervises instead of scheduling:

  * start a worker on every GPU that currently has room
  * when a GPU frees up, add a worker to it
  * when somebody else needs a GPU we are on, stop our worker **gracefully** (it finishes
    the clip it is on, then exits) and give the card back
  * if a worker dies, restart it

Work is shared through claim files in the output directory, so workers can come and go
without duplicating or dropping a clip. The pass is resumable: a clip whose
`src0000/motion.npz` exists is skipped, so stopping and restarting this at any time is
safe and loses at most the clip in flight.

    ./lite-venv/bin/python "Lightweight model/tools/run_teacher.py" \\
        --videos /mnt/pasindu_drive/hdtf_raw --out /mnt/pasindu_drive/lite_data \\
        --fps 10 --sources-per-clip 2 --crop

Being a good neighbour is the point of `--need-free-mb` and `--yield-below-mb`: we only
take a GPU with real headroom, and we hand it back before anyone else runs out. Set
`--gpus` to restrict it to certain cards, or `--reserve 0` to allow ours to be the only
job on a card.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TEACHER = os.path.join(HERE, "teacher_pass.py")


def gpus_now():
    """-> {index: {"free_mb", "total_mb", "util", "temp", "others_mb"}}"""
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,"
                           "temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    if q.returncode != 0:
        return {}
    out = {}
    for line in q.stdout.splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) < 5:
            continue
        try:
            idx, used, total, util, temp = int(c[0]), float(c[1]), float(c[2]), \
                float(c[3]), float(c[4])
        except ValueError:
            continue
        out[idx] = {"used_mb": used, "total_mb": total, "free_mb": total - used,
                    "util": util, "temp": temp}
    return out


def our_usage(pids):
    """How much of each GPU is ours, so 'somebody else needs it' means somebody else."""
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        u = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid",
                            "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    uuid_to_idx = {}
    for line in u.stdout.splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) == 2 and c[0].isdigit():
            uuid_to_idx[c[1]] = int(c[0])
    mine = {}
    for line in q.stdout.splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) < 3:
            continue
        idx = uuid_to_idx.get(c[0])
        try:
            pid, mem = int(c[1]), float(c[2])
        except ValueError:
            continue
        if idx is not None and pid in pids:
            mine[idx] = mine.get(idx, 0.0) + mem
    return mine


class Worker:
    def __init__(self, gpu, args):
        self.gpu = gpu
        self.started = time.time()
        self.stopping = False
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, TEACHER, "--videos", args.videos, "--out", args.out,
               "--fps", str(args.fps), "--sources-per-clip", str(args.sources_per_clip),
               "--quality", str(args.quality)]
        if args.crop:
            cmd.append("--crop")
        if args.no_teacher_render:
            cmd.append("--no-teacher-render")
        if args.max_frames:
            cmd += ["--max-frames", str(args.max_frames)]
        self.log_path = os.path.join(args.out, f"worker_gpu{gpu}.log")
        os.makedirs(args.out, exist_ok=True)
        self.log = open(self.log_path, "a", buffering=1)
        self.log.write(f"\n=== worker started on GPU {gpu} at "
                       f"{time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log,
                                     stderr=subprocess.STDOUT)

    @property
    def pid(self):
        return self.proc.pid

    def alive(self):
        return self.proc.poll() is None

    def ask_to_stop(self):
        """SIGTERM: teacher_pass finishes its current clip, then exits."""
        if not self.stopping and self.alive():
            self.stopping = True
            try:
                self.proc.terminate()
            except OSError:
                pass

    def close(self):
        try:
            self.log.close()
        except Exception:
            pass


def count_done(out):
    d = os.path.join(out, "clips")
    if not os.path.isdir(d):
        return 0
    n = 0
    for c in os.listdir(d):
        if os.path.isfile(os.path.join(d, c, "pairs", "src0000", "motion.npz")):
            n += 1
    return n


def count_total(videos):
    if os.path.isdir(videos):
        return sum(1 for f in os.listdir(videos)
                   if f.lower().endswith((".mp4", ".mov", ".avi", ".webm", ".mkv")))
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--videos", default="/mnt/pasindu_drive/hdtf_raw")
    ap.add_argument("--out", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--sources-per-clip", type=int, default=2)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--crop", action="store_true",
                    help="face-align (required for HDTF -- see TRAINING.md)")
    ap.add_argument("--no-teacher-render", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)

    ap.add_argument("--gpus", default=None, help="comma list; default every GPU")
    ap.add_argument("--need-free-mb", type=float, default=6000,
                    help="only start on a GPU with at least this much free")
    ap.add_argument("--yield-below-mb", type=float, default=2500,
                    help="hand a GPU back if free memory (ignoring ours) falls below this")
    ap.add_argument("--max-util", type=float, default=40,
                    help="do not take a GPU somebody else already has busier than this")
    ap.add_argument("--share-busy", action="store_true",
                    help="use a GPU even when another job is already working it hard")
    ap.add_argument("--max-workers", type=int, default=3)
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between decisions")
    ap.add_argument("--once", action="store_true",
                    help="start on what is free now and exit when the work is done")
    args = ap.parse_args()

    args.videos = os.path.abspath(args.videos)
    args.out = os.path.abspath(args.out)
    allowed = ([int(g) for g in args.gpus.split(",")] if args.gpus
               else sorted(gpus_now().keys()))
    total = count_total(args.videos)

    print("=" * 76)
    print("TEACHER PASS -- flexible: uses whatever GPUs are free, yields when they are not")
    print("=" * 76)
    print(f"  videos    {args.videos}  ({total} clips)")
    print(f"  out       {args.out}")
    print(f"  gpus      {allowed}   crop={'on' if args.crop else 'OFF'}   "
          f"sources/clip={args.sources_per_clip}")
    print(f"  take a GPU with >{args.need_free_mb:.0f} MB free, "
          f"give it back below {args.yield_below_mb:.0f} MB")
    print(f"  per-worker logs: {args.out}/worker_gpu<N>.log")
    print("=" * 76, flush=True)

    workers = {}
    stop_all = {"v": False}

    def on_sig(signum, frame):
        stop_all["v"] = True
        print("\n  stopping: asking workers to finish their current clip…", flush=True)
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    t_last = 0.0
    start_done = count_done(args.out)
    t0 = time.time()
    try:
        while True:
            # reap finished or dead workers
            for g, w in list(workers.items()):
                if not w.alive():
                    w.close()
                    del workers[g]

            done = count_done(args.out)
            if stop_all["v"]:
                for w in workers.values():
                    w.ask_to_stop()
                if not workers:
                    break
            elif done >= total:
                print(f"\n  all {total} clips done.")
                for w in workers.values():
                    w.ask_to_stop()
                if not workers:
                    break
            else:
                state = gpus_now()
                mine = our_usage({w.pid for w in workers.values()})
                for g in allowed:
                    st = state.get(g)
                    if st is None:
                        continue
                    others_free = st["free_mb"] + mine.get(g, 0.0)
                    if g in workers:
                        # somebody else moved in: give the card back
                        if st["free_mb"] < args.yield_below_mb and not workers[g].stopping:
                            print(f"  GPU {g}: only {st['free_mb']:.0f} MB free -- "
                                  f"handing it back", flush=True)
                            workers[g].ask_to_stop()
                    elif len(workers) < args.max_workers:
                        # Two separate questions. Memory: is there room for us? Utilisation:
                        # is somebody already working this card hard? Taking a GPU that a
                        # neighbour has at 97% slows them down and crawls for us, so by
                        # default we leave it alone. The utilisation test applies only to a
                        # card we are NOT on -- once our worker is running, the load is ours
                        # and only the memory test should decide whether to hand it back.
                        if others_free < args.need_free_mb:
                            continue
                        if st["util"] > args.max_util and not args.share_busy:
                            continue
                        workers[g] = Worker(g, args)
                        print(f"  GPU {g}: {st['free_mb']:.0f} MB free, "
                              f"{st['util']:.0f}% busy -- started worker "
                              f"pid {workers[g].pid}", flush=True)

            if time.time() - t_last >= 60 or t_last == 0:
                t_last = time.time()
                el = (time.time() - t0) / 3600
                made = done - start_done
                rate = made / el if el > 0.02 else 0
                eta = (total - done) / rate if rate > 0 else None
                on = ",".join(str(g) for g in sorted(workers)) or "none"
                if stop_all["v"] or any(w.stopping for w in workers.values()):
                    # Say what we are actually doing. A normal progress line here reads as
                    # "still working", and a clip can take minutes to finish, so it looks
                    # like the stop was ignored.
                    waiting = ",".join(str(g) for g, w in sorted(workers.items())
                                       if w.stopping) or "none"
                    print(f"  [{time.strftime('%H:%M:%S')}] STOPPING -- waiting for GPU "
                          f"{waiting} to finish the clip in progress "
                          f"(can take a few minutes) | {done}/{total} done", flush=True)
                else:
                    print(f"  [{time.strftime('%H:%M:%S')}] {done}/{total} clips "
                          f"({100*done/max(total,1):.1f}%) | workers on GPU {on} | "
                          f"{rate:.0f} clips/h"
                          + (f" | ETA {eta:.1f} h" if eta else ""), flush=True)

            if args.once and not workers and done < total:
                print("  nothing free and --once given; exiting")
                break
            time.sleep(args.poll)
    finally:
        for w in workers.values():
            w.ask_to_stop()
        deadline = time.time() + 900
        for w in workers.values():
            try:
                w.proc.wait(timeout=max(5, deadline - time.time()))
            except Exception:
                try:
                    w.proc.kill()
                except OSError:
                    pass
            w.close()

    done = count_done(args.out)
    print("=" * 76)
    print(f"{done}/{total} clips done under {args.out}")
    if done < total:
        print("resumable: run this again and it picks up where it stopped")


if __name__ == "__main__":
    main()
