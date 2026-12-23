# coding: utf-8
"""Run the motion extractor off the render path, so its cost stops setting the p95.

Why this exists
---------------
`HoldScheduler` halves the motion stage and improves the endpoint's **mean** frame time
by 26%. It improves the **p95 by 4%** (ARCHITECTURE_V2.md 5.5), because a schedule makes
frame time bimodal and p95 samples the expensive mode: an analysed frame still costs
exactly what it always did. Since 20 fps is a *floor* accepted at p95, that is not enough.

The fix follows from the scheduler rather than replacing it. Holding a code already means
the renderer tolerates a **stale** code -- so the analysis does not have to finish inside
the frame that triggered it. Hand the crop to a worker thread, render with whatever code
is newest, and the extractor overlaps instead of adding. A latency spike becomes a
throughput cost, which is the trade a floor wants.

The staleness this adds is bounded by one analysis interval and is the same kind of error
`hold` already charges for, so +0.0023 DISTS at ``every=2`` is an upper bound on the new
cost, not something to add to it.

The honest risk, stated before measuring
----------------------------------------
The motion stage is **74% kernel-launch overhead** (5.3), and launch overhead is CPU-side
work that holds the GIL. CUDA kernels release it; issuing them does not. So two Python
threads may serialise on the GIL exactly where this needs them to overlap, and the gain
could be small or nil. A separate CUDA stream lets the *device* work overlap, which is
the other 26%.

Whether it helps therefore depends on how much slack the render loop has:

* **Paced by a camera** (frames arrive every 33-40 ms, server finishes sooner): there is
  real idle time for the extractor to hide in, and this should move the p95.
* **Saturated** (frames arrive as fast as they can be served): there is no slack, and
  this can only shift work, not remove it. Expect little.

A real call is the first case. Measure both.
"""
from __future__ import annotations

import threading
import time

import torch

__all__ = ["AsyncMotion"]


class AsyncMotion:
    """One worker thread, a one-slot mailbox, and the newest code.

    The mailbox holds at most one frame: if the extractor is still busy when the next
    analysis is due, the frame is dropped rather than queued. Queueing would build a
    backlog whose codes are stale by the time they are used, which is strictly worse than
    skipping -- the scheduler's whole premise is that a slightly old code is fine and a
    late one is not.

    Usage::

        am = AsyncMotion(engine, every=2)
        am.prime(ref, first_crop)          # blocking, once per reference
        for crop in frames:
            am.offer(ref, crop)            # returns immediately
            drv, composed = am.current()   # never blocks after prime()
    """

    def __init__(self, engine, every=2, device=None):
        self.engine = engine
        self.every = int(every)
        self.device = device or engine.device
        self._stream = (torch.cuda.Stream(device=self.device)
                        if self.device.type == "cuda" else None)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._code = None            # (drv, composed) -- the newest completed analysis
        self._mail = None            # (ref, crop) waiting to be analysed
        self._busy = False
        self._stop = False
        self._n = 0                  # frames offered since prime
        self.analysed = 0
        self.dropped = 0             # analyses skipped because the worker was still busy
        self.held = 0
        self._worker = threading.Thread(target=self._loop, daemon=True,
                                        name="async-motion")
        self._worker.start()

    # ---- the render thread calls these -------------------------------------
    @torch.no_grad()
    def prime(self, ref, crop):
        """Analyse one frame synchronously. Call once per reference, before offer()."""
        self._code = self._analyse(ref, crop)
        self.analysed += 1
        self._n = 1
        return self._code

    def offer(self, ref, crop):
        """Hand this frame to the worker if one is due. Returns True if it was taken.

        Never blocks and never waits for a result.
        """
        due = (self._n % self.every) == 0
        self._n += 1
        if not due:
            self.held += 1
            return False
        with self._lock:
            if self._busy or self._mail is not None:
                self.dropped += 1
                return False
            self._mail = (ref, crop)
            self._cv.notify()
        return True

    def current(self):
        """The newest completed code. Not None once prime() has run."""
        with self._lock:
            return self._code

    def stats(self):
        total = self.analysed + self.held + self.dropped
        return {"analysed": self.analysed, "held": self.held, "dropped": self.dropped,
                "rate": round(self.analysed / total, 3) if total else 0.0}

    def close(self):
        with self._lock:
            self._stop = True
            self._cv.notify_all()
        self._worker.join(timeout=2.0)

    def reset(self):
        """Drop the held code. Call when the reference changes -- a code composed against
        the old reference would warp the new source by the old reference's offsets."""
        with self._lock:
            self._code = None
            self._mail = None
            self._n = 0
            self.analysed = self.held = self.dropped = 0

    # ---- the worker thread -------------------------------------------------
    @torch.no_grad()
    def _analyse(self, ref, crop):
        drv = self.engine.teacher.kp_info(self.engine.teacher.prepare(crop))
        composed = self.engine.teacher.compose(ref["info"], drv, ref["x_s"])
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return (drv, composed)

    def _loop(self):
        while True:
            with self._lock:
                while self._mail is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                ref, crop = self._mail
                self._mail = None
                self._busy = True
            try:
                if self._stream is not None:
                    with torch.cuda.stream(self._stream):
                        code = self._analyse(ref, crop)
                    self._stream.synchronize()
                else:
                    code = self._analyse(ref, crop)
                with self._lock:
                    self._code = code
                    self.analysed += 1
            except Exception:
                pass          # a dropped analysis just means the last code is held longer
            finally:
                with self._lock:
                    self._busy = False
