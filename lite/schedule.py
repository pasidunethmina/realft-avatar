# coding: utf-8
"""Run the motion extractor on only some frames, and fill in the rest.

The measurement that decided this
---------------------------------
`tools/motion_rate.py` on the final weights, 12 held-out videos x 40 consecutive frames,
DISTS cost against analysing every frame:

================  ====================  ==========================  ======================
M runs            **hold** (causal)     extrapolate (causal)        centred (not shippable)
================  ====================  ==========================  ======================
every 2nd         **+0.0023**           +0.0039                     +0.0011
every 3rd         +0.0041               +0.0075                      +0.0020
every 4th         +0.0059               +0.0104                      +0.0032
================  ====================  ==========================  ======================

Two things to take from it.

**Holding beats predicting, by about 2x at every rate.** Repeating the last analysed code is
better than continuing its velocity, because talking-head motion is jittery about a slowly
moving mean -- first-order extrapolation amplifies that jitter rather than seeing through it.
This was the opposite of what was originally proposed, and it is lucky: hold is also the
cheapest possible fill, a reference copy with no arithmetic and no state beyond the last
code.

**`centred` is not an option, however good it looks.** It blends the analysed frames on
either side, so it cannot emit a frame until the *next* analysis -- 40 ms of added latency
per hop at 25 fps. It is the upper bound on what any fill could achieve, nothing more. An
earlier version of this project's plan quoted its +0.0011 as the cost of half-rate
extraction; the shippable number is +0.0023.

Latency, explicitly: this class **never waits**. `step()` returns a code for every frame it
is given, on the frame it is given.
"""
from __future__ import annotations


class HoldScheduler:
    """Decide whether to analyse this frame, and hold the last code when not.

    ``every=2`` analyses frames 0, 2, 4, ... and repeats the previous code between them,
    removing about 37% of an endpoint's per-frame cost for +0.0023 DISTS.

    Usage, sender side::

        sched = HoldScheduler(every=2)
        for frame in camera:
            if sched.should_analyse():
                code = motion_extractor(frame)     # the expensive call
                sched.submit(code)
            payload = sched.current()               # always valid, never None after frame 0

    The first frame is always analysed, so ``current()`` is never None once ``step`` has been
    called at least once with an analysis. ``should_analyse`` is deliberately separate from
    ``submit``: the caller owns the model, and this class owns only the schedule.
    """

    def __init__(self, every=2):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.every = int(every)
        self.n = 0              # frames seen
        self._code = None
        self.analysed = 0
        self.held = 0

    def should_analyse(self):
        """True on frames the extractor must run. Always true for the first frame."""
        if self._code is None:
            return True
        return self.n % self.every == 0

    def submit(self, code):
        """Hand over the freshly analysed code. Call only after `should_analyse()` was True."""
        self._code = code
        self.analysed += 1

    def current(self):
        """The code to send for this frame: the newest analysis, held if this frame skipped.

        Returns the same object rather than a copy. Nothing downstream mutates the code, and
        copying 70 values per frame to defend against a bug that does not exist is the kind
        of cost this whole class exists to remove.
        """
        return self._code

    def advance(self):
        """Mark the end of a frame. Call once per frame, after `current()`."""
        if not (self._code is not None and self.n % self.every == 0):
            self.held += 1
        self.n += 1

    def rate(self):
        """Fraction of frames that ran the extractor. Should converge to 1/every."""
        total = self.analysed + self.held
        return self.analysed / total if total else 0.0

    def reset(self):
        self.n = 0
        self._code = None
        self.analysed = 0
        self.held = 0


class AdaptiveScheduler(HoldScheduler):
    """Analyse more often when the face is moving fast. **Measure before trusting this.**

    Rationale: a fixed rate pays the same cost whether the subject is still or turning their
    head, and the fill is weakest exactly during fast motion. The motion signal is nearly
    free -- the landmark tracker already runs on *every* frame to produce the crop, so
    frame-to-frame landmark displacement costs nothing extra.

    Status: **proposed, unmeasured.** `ARCHITECTURE_V2.md` 3.2 says to establish the fixed
    half-rate baseline first. The thresholds below are placeholders, not findings: they must
    be fitted on a clip set that actually contains fast head motion, which HDTF does not
    (held-out HDTF spans only -16.8 to +16.9 degrees of yaw).

    A real risk worth naming: a rate that changes with motion makes the endpoint's frame
    time vary with the subject's behaviour. Since 20 fps is a *floor* and must hold at P95,
    the adaptive schedule must be budgeted at its **worst** rate (every frame), not its
    average. It buys average power, not peak latency.
    """

    def __init__(self, slow=3, normal=2, fast=1, slow_below=0.5, fast_above=2.0):
        super().__init__(every=normal)
        self.rates = {"slow": slow, "normal": normal, "fast": fast}
        self.slow_below = slow_below      # px of mean landmark motion per frame
        self.fast_above = fast_above
        self.regime = "normal"

    def observe_motion(self, px_per_frame):
        """Feed mean landmark displacement in pixels, from the tracker you already ran."""
        if px_per_frame < self.slow_below:
            self.regime = "slow"
        elif px_per_frame > self.fast_above:
            self.regime = "fast"
        else:
            self.regime = "normal"
        self.every = self.rates[self.regime]
        return self.every
