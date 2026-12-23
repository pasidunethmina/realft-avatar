# coding: utf-8
"""Landmark-tracker diagnostics, and one optimisation that did NOT work.

Profiled 11 Dec 2026: the crop+track stage is 9.2 ms and **39% of the v2 endpoint
budget**. Where it goes, on a Quadro RTX 6000:

    landmark.onnx session.run      7.87 ms   86%   GPU (ONNX, CUDA EP)
    crop_image (affine warp)       2.35 ms   26%   CPU  [called TWICE per frame -- see below]
    cv2.resize -> 512 cubic        0.09 ms    1%   CPU
    ------------------------------------------------
    steady-state stage             9.20 ms
    face detector                 17.35 ms         GPU, FIRST FRAME ONLY (then tracking)

So the stage is one ONNX session and little else. `landmark.onnx` is 114 MB, 585 nodes,
of which only 58 are Conv or MatMul -- the rest is LayerNorm, GELU and elementwise glue.
That node profile *looks* launch-bound, the same shape as DenseMotion25D (93% launch
overhead), so CUDA graph capture should have been a large free win.

**It is not. Measured honestly, it is 1.12x at the median and 1.02x at p10.**

An isolated benchmark first suggested 1.71x. That was an artifact of measurement order:
three sessions were built and timed sequentially in one process, and the later ones
inherited cuBLAS/cuDNN autotuning caches warmed by the earlier ones. An interleaved A/B
in the real `Cropper` -- 12 blocks of 15 calls per arm, alternating -- removes that and
leaves nothing. `accelerate_landmark_runner` is kept, correct and safe, but **do not
budget a speedup for it.** The lesson is general: never compare two configurations
measured one after the other on a shared GPU; alternate them.

What is still worth doing to this stage, in order:

1. **TensorRT is NOT installed on this machine.** ORT advertises
   `TensorrtExecutionProvider` and then falls back to CUDA. TRT fuses the glue into the
   matmuls and runs fp16, which is a different mechanism from graph replay and is the
   one untested lever left. Install it before the 2050 benchmark.
2. **`crop_image` runs twice per frame** -- once inside `LandmarkRunner.run` (dsize 224,
   scale 1.5) and once in `webapp/server.py:LiveCropper` (dsize 512, scale 2.3) -- on the
   full 720x1280 frame both times, for 3.0 ms of CPU in total. One warp producing both
   crops would save ~1 ms, on the CPU, which matters more on a laptop than on this box.
3. The input frame size barely affects the warp (0.66 ms at 720x1280 vs 0.61 ms at half
   that), so downscaling the camera feed first will not help.

**The genuinely valuable find here is a deployment landmine, not a speedup.** ORT's
CUDAExecutionProvider needs `libcublasLt.so.13`, which is NOT on this system's library
path -- it ships inside the torch wheel. Import torch before onnxruntime and the EP
loads; import onnxruntime alone and it *silently* falls back to CPU, where this model
takes **82.8 ms instead of 4.9 -- a 17x regression whose only symptom is a slow call.**
The webapp works today only because it happens to import torch first.
`check_landmark_device()` turns that silence into a loud failure; call it at startup.
"""
from __future__ import annotations

import numpy as np

__all__ = ["accelerate_landmark_runner", "check_landmark_device"]


def check_landmark_device(runner, warn_ms: float = 20.0) -> str:
    """Raise if the landmark session fell back to CPU. Call this at startup.

    A CPU fallback is a 17x slowdown on this model and the only symptom is a slow call,
    so it is easy to ship by accident. `get_providers()` is not enough on its own --
    ORT lists CPUExecutionProvider as a fallback even when CUDA loaded fine -- so this
    checks that CUDA is *first*.
    """
    provs = runner.session.get_providers()
    if not provs or "CUDA" not in provs[0]:
        raise RuntimeError(
            f"landmark.onnx is running on {provs}, not CUDA. This model costs 82.8 ms "
            f"on CPU against 4.9 ms on CUDA -- a 17x regression that no other symptom "
            f"reports. Most likely cause: onnxruntime was imported before torch, so it "
            f"could not find libcublasLt.so.13 (which ships inside the torch wheel and "
            f"is not on this system's library path). Import torch first.")
    return provs[0]


def accelerate_landmark_runner(runner, device_id: int = 0, verbose: bool = True):
    """Replace `runner.session` with a graph-captured one and rebind `runner._run`.

    **Measured gain: 1.12x median, 1.02x at p10 -- i.e. nothing.** See the module
    docstring. Correct and harmless, but not a speedup; do not budget for it.

    `runner` is a `src.utils.human_landmark_runner.LandmarkRunner`. Its `run()` is left
    alone: it calls `self._run(inp)`, so swapping that one method keeps the crop, the
    normalisation and the point transform exactly as they were.

    Falls back to the original session, with a message, if capture is unsupported --
    graph capture needs static shapes and a fixed input address, and this model's input
    is fixed at (1,3,224,224), so it should hold, but a driver or ORT version can
    refuse and that must not take the call down.
    """
    import onnxruntime as ort

    ckpt = getattr(runner, "_ckpt_path", None)
    if ckpt is None:                     # LandmarkRunner does not keep the path
        ckpt = runner.session._model_path
    old_session, old_run = runner.session, runner._run

    try:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            ckpt, sess_options=so,
            providers=[("CUDAExecutionProvider",
                        {"device_id": device_id, "enable_cuda_graph": True})])

        name = sess.get_inputs()[0].name
        shape = tuple(sess.get_inputs()[0].shape)
        # Capture requires the input to stay at one device address, so allocate it once
        # and copy into it each frame rather than binding a fresh array.
        staging = ort.OrtValue.ortvalue_from_numpy(
            np.zeros(shape, dtype=np.float32), "cuda", device_id)
        binding = sess.io_binding()
        binding.bind_ortvalue_input(name, staging)
        for o in sess.get_outputs():
            binding.bind_output(o.name, "cuda", device_id)

        def _run(inp):
            staging.update_inplace(np.ascontiguousarray(inp, dtype=np.float32))
            sess.run_with_iobinding(binding)
            return [o.numpy() for o in binding.get_outputs()]

        _run(np.zeros(shape, dtype=np.float32))     # capture happens on the first call
        runner.session, runner._run = sess, _run
        if verbose:
            print("  landmark: CUDA graph capture on (measured 1.12x, not the 1.7x an "
                  "isolated benchmark suggested)")
        return runner

    except Exception as e:
        runner.session, runner._run = old_session, old_run
        if verbose:
            print(f"  landmark: graph capture unavailable ({type(e).__name__}: "
                  f"{str(e)[:90]}); using the session as shipped")
        return runner
