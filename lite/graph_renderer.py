# coding: utf-8
"""Replay LiteRenderer's per-frame path as a captured CUDA graph.

Why this and not a smaller model
--------------------------------
The renderer is launch-bound, not compute-bound. Measured at batch 1 against batch 8
on an idle card (ARCHITECTURE_V2.md 5.3):

    DenseMotion25D   1.50x for 8x the work  ->  93% of its time is launch overhead
    GeneratorLite    4.49x for 8x the work  ->  50%
    whole renderer                          ->  ~75%

A CUDA graph records the kernel launches once and replays them with a single call,
so it attacks exactly that 75% and nothing else. It changes no weights and no
arithmetic, so there is no quality cost to measure -- unlike every other lever in
this project.

It also lowers EVERY frame by the same amount, which is what a 20 fps *floor* needs.
The motion scheduler improved the mean by 26% and the P95 by 4%, because it makes
frame time bimodal rather than cheaper (RESULTS.md section 4).

What is static and what is not
------------------------------
Per frame only three things change: x_d, R_d and scale_d -- 70 fp16 values, the
packet itself. The feature pyramid and the motion reference depend only on the
reference portrait and are constant for the whole call. So both are held in static
buffers and the graph is captured ONCE, not once per reference: `set_reference`
copies new values into the existing buffers instead of allocating, which keeps the
captured pointers valid. Re-capturing per reference would cost more than it saves.

Two caveats that matter at the call site
----------------------------------------
1. **The output buffer is reused.** `replay()` overwrites it, so consume or clone the
   returned tensor before the next frame. `__call__(clone=True)` does that for you.
2. **Capture is not free** (tens of ms, plus a warm-up). Do it while the reference is
   being chosen, not on the first rendered frame.

Correctness is checked, not assumed: `verify()` compares a graphed frame against the
eager one and returns the max absolute difference, which should be 0 -- the same
kernels run in the same order on the same data.
"""

import torch


def _static_like(obj):
    """Mirror a tensor / dict / list structure with freshly allocated buffers."""
    if torch.is_tensor(obj):
        return torch.empty_like(obj)
    if isinstance(obj, dict):
        return {k: _static_like(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_static_like(v) for v in obj)
    return obj


def _copy_into(dst, src):
    """Copy src into dst in place, preserving the captured pointers."""
    if torch.is_tensor(dst):
        if dst.shape != src.shape:
            raise RuntimeError(
                f"a graphed buffer cannot change shape: {tuple(dst.shape)} -> "
                f"{tuple(src.shape)}. Build a new GraphedRenderer instead.")
        dst.copy_(src)
        return dst
    if isinstance(dst, dict):
        for k in dst:
            _copy_into(dst[k], src[k])
        return dst
    if isinstance(dst, (list, tuple)):
        for a, b in zip(dst, src):
            _copy_into(a, b)
        return dst
    return dst


class GraphedRenderer:
    """A LiteRenderer whose per-frame forward is replayed from a CUDA graph.

        g = GraphedRenderer(model, device)
        g.set_reference(call, x_s, R_s, scale_s)   # once per reference
        frame = g(x_d, R_d, scale_d)               # per frame
    """

    def __init__(self, model, device, warmup=3):
        self.model = model
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("CUDA graphs need a CUDA device")
        self.warmup = warmup
        self.graph = None
        self._s = {}          # static buffers
        self.captured = False

    # ---- once per reference -------------------------------------------------

    def set_reference(self, call, x_s, R_s, scale_s, x_d=None, R_d=None, scale_d=None):
        """Install a reference. Captures the graph the first time; after that it only
        refreshes the static buffers, so changing reference mid-call is cheap.

        `call` is LiteRenderer.prepare_call(...)'s dict. x_d/R_d/scale_d are only used
        to size the per-frame buffers on the first call; any valid packet will do.
        """
        if not self.captured:
            if x_d is None:
                x_d, R_d, scale_d = x_s.clone(), R_s.clone(), scale_s.clone()
            self._s["call"] = _static_like(call)
            self._s["x_s"] = _static_like(x_s)
            self._s["R_s"] = _static_like(R_s)
            self._s["scale_s"] = _static_like(scale_s)
            self._s["x_d"] = _static_like(x_d)
            self._s["R_d"] = _static_like(R_d)
            self._s["scale_d"] = _static_like(scale_d)

        _copy_into(self._s["call"], call)
        _copy_into(self._s["x_s"], x_s)
        _copy_into(self._s["R_s"], R_s)
        _copy_into(self._s["scale_s"], scale_s)

        if not self.captured:
            _copy_into(self._s["x_d"], x_d)
            _copy_into(self._s["R_d"], R_d)
            _copy_into(self._s["scale_d"], scale_d)
            self._capture()
        return self

    def _run_eager(self):
        s = self._s
        return self.model(s["call"]["pyramid"], s["x_s"], s["x_d"],
                          s["R_s"], s["R_d"], s["scale_s"], s["scale_d"],
                          ref=s["call"])

    def _capture(self):
        # Warm up on a side stream first. Capture on the default stream records
        # whatever cuBLAS/cuDNN picks, so the algorithm choice must already be
        # settled or the graph records a one-off autotuning path.
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(self.warmup):
                self._run_eager()
        torch.cuda.current_stream(self.device).wait_stream(side)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self._s["out"] = self._run_eager()
        self.captured = True

    # ---- every frame --------------------------------------------------------

    def __call__(self, x_d, R_d, scale_d, clone=False):
        if not self.captured:
            raise RuntimeError("call set_reference() before rendering")
        s = self._s
        s["x_d"].copy_(x_d)
        s["R_d"].copy_(R_d)
        s["scale_d"].copy_(scale_d.reshape(s["scale_d"].shape))
        self.graph.replay()
        # NOTE: this buffer is overwritten by the next replay.
        return s["out"].clone() if clone else s["out"]

    # ---- correctness --------------------------------------------------------

    @torch.no_grad()
    def verify(self, x_d, R_d, scale_d):
        """Max absolute difference between the graphed and the eager frame.

        Should be exactly 0: a graph replays the same kernels on the same data. A
        non-zero value means something in the forward is not actually static.
        """
        graphed = self(x_d, R_d, scale_d, clone=True)
        s = self._s
        eager = self.model(s["call"]["pyramid"], s["x_s"], s["x_d"],
                           s["R_s"], s["R_d"], s["scale_s"], s["scale_d"],
                           ref=s["call"])
        return float((graphed - eager).abs().max().item())
