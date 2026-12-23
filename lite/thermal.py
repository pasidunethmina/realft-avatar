# coding: utf-8
"""A thermal guard for long training runs: pause when the GPU is too hot, resume when
it has cooled.

Why this exists. `tools/thermal_test.py` measured this machine under the real workload:
with all three GPUs busy the cards settle at 84-88 C, two of them cross the driver's
thermal-slowdown point, and the RTX 5000's fan runs at 92-96% with nothing left to give.
Nothing came near the 94 C shutdown, and the measured speed cost was only 2-5%, so this
is not a crisis -- but a run lasts days, the room's temperature is not constant, and the
README records an earlier card dying of heat.

The guard is deliberately **not** a control on the dashboard. A web button only helps if
somebody is watching, and the dashboard is reachable from the internet behind nothing but
a token. This sits inside the training process instead: it reacts in seconds, works at
3am, needs no network, and the worst it costs is time.

What it does, once a `--thermal-every` interval has passed:

    temperature above `pause_above` continuously for `hold` seconds
        -> stop feeding the GPU, sleep until it drops below `resume_below`
        -> carry on from exactly where it stopped

Nothing is lost by pausing: the optimiser, the data iterator and the step counter are all
untouched. The run simply takes a little longer. Both the pause and the resume are written
to `log.jsonl`, so the dashboard can show that it happened.

A single hot *sample* never pauses anything -- the temperature has to stay high for the
whole `hold` window, so a brief spike is ignored.
"""

import json
import os
import subprocess
import time


class ThermalGuard:
    """Watches this process's own GPU and blocks while it is too hot.

    pause_above:   C, sustained, that triggers a pause (0 disables the guard)
    resume_below:  C the card must fall back to before training continues
    hold:          seconds the temperature must stay high before pausing
    check_every:   seconds between temperature readings (nvidia-smi costs ~30 ms)
    """

    def __init__(self, device=None, pause_above=90.0, resume_below=80.0, hold=60.0,
                 check_every=10.0, log_path=None, verbose=True, max_wait=1800.0):
        self.pause_above = float(pause_above)
        self.resume_below = float(resume_below)
        self.hold = float(hold)
        self.check_every = float(check_every)
        self.log_path = log_path
        self.verbose = verbose
        self.max_wait = float(max_wait)

        self.index = self._physical_index(device)
        self.enabled = self.pause_above > 0 and self.index is not None
        self.reason = None
        if self.pause_above > 0 and self.index is None:
            self.reason = "could not identify this process's GPU; guard disabled"

        self._hot_since = None
        self._last_check = 0.0
        self.pauses = 0
        self.paused_seconds = 0.0
        self.last_temp = None

    # ---------------------------------------------------------------- plumbing
    @staticmethod
    def _smi(query, extra=None):
        cmd = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
        if extra:
            cmd[1:1] = extra
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None

    def _physical_index(self, device):
        """Which card nvidia-smi calls ours.

        `CUDA_VISIBLE_DEVICES` renumbers devices, so torch's index is not nvidia-smi's.
        Matching on the UUID is correct whatever that variable is set to.
        """
        uuid = None
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            i = device.index if getattr(device, "index", None) is not None else \
                torch.cuda.current_device()
            uuid = str(getattr(torch.cuda.get_device_properties(i), "uuid", "") or "")
        except Exception:
            uuid = None

        table = self._smi("gpu=index,uuid")
        if table is None:
            return None
        rows = [[c.strip() for c in ln.split(",")] for ln in table.splitlines() if ln.strip()]
        if uuid:
            for idx, u in rows:
                if uuid.lower() in u.lower():
                    return int(idx)
        # fall back to CUDA_VISIBLE_DEVICES, then to the only GPU there is
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            first = vis.split(",")[0].strip()
            if first.isdigit():
                return int(first)
        return int(rows[0][0]) if len(rows) == 1 else None

    def temperature(self):
        out = self._smi("gpu=temperature.gpu", extra=["-i", str(self.index)])
        if not out:
            return None
        try:
            return float(out.strip().splitlines()[0])
        except (ValueError, IndexError):
            return None

    def _log(self, payload):
        if not self.log_path:
            return
        try:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(payload) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------- main
    def check(self, step=None):
        """Call once per training step. Returns seconds spent paused (0 almost always).

        Cheap: it only reads the temperature every `check_every` seconds, so the cost
        per step is a comparison of two floats.
        """
        if not self.enabled:
            return 0.0
        now = time.time()
        if now - self._last_check < self.check_every:
            return 0.0
        self._last_check = now

        t = self.temperature()
        self.last_temp = t
        if t is None:
            return 0.0

        if t < self.pause_above:
            self._hot_since = None
            return 0.0

        if self._hot_since is None:
            self._hot_since = now
            return 0.0
        if now - self._hot_since < self.hold:
            return 0.0

        return self._pause(step, t)

    def _pause(self, step, temp):
        start = time.time()
        self.pauses += 1
        if self.verbose:
            print(f"\n  [thermal] GPU {self.index} at {temp:.0f} C for "
                  f"{self.hold:.0f}s -- pausing until it falls below "
                  f"{self.resume_below:.0f} C", flush=True)
        self._log({"step": step, "event": "thermal_pause", "gpu": self.index,
                   "temp": temp, "pause_above": self.pause_above,
                   "resume_below": self.resume_below, "t": start})

        last = temp
        while time.time() - start < self.max_wait:
            time.sleep(5.0)
            cur = self.temperature()
            if cur is not None:
                last = cur
                if cur <= self.resume_below:
                    break
        waited = time.time() - start
        self.paused_seconds += waited
        self._hot_since = None
        self._last_check = time.time()

        timed_out = waited >= self.max_wait
        if self.verbose:
            print(f"  [thermal] {'giving up waiting' if timed_out else 'cooled'} at "
                  f"{last:.0f} C after {waited:.0f}s -- resuming\n", flush=True)
        self._log({"step": step, "event": "thermal_resume", "gpu": self.index,
                   "temp": last, "paused_sec": round(waited, 1),
                   "timed_out": timed_out, "t": time.time()})
        return waited

    def summary(self):
        if not self.enabled:
            return f"thermal guard off ({self.reason or 'disabled'})"
        return (f"thermal guard on GPU {self.index}: pause above {self.pause_above:.0f} C "
                f"held {self.hold:.0f}s, resume below {self.resume_below:.0f} C"
                + (f" | {self.pauses} pause(s), {self.paused_seconds/60:.1f} min total"
                   if self.pauses else ""))
