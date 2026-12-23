# coding: utf-8
"""Live semantic video pipeline, served to a browser.

The browser captures the webcam and sends JPEG frames. This server crops the face,
runs LivePortrait's motion extractor to get the semantic code, renders with
LiteRenderer, and sends the result back. The page shows the camera on the left and the
render on the right.

**What this demo does and does not prove.** The frames travel to the server as JPEG,
so the link carries video, not a semantic code. That is a property of running the
camera on one machine and the GPU on another, not of the method. The server therefore
reports BOTH numbers every frame: the JPEG it actually received, and the semantic code
that a real sender would have transmitted instead (expression 21x3, head angles,
translation, scale -- about 140 bytes at fp16). The ratio between them is the claim;
the demo shows the renderer, and the counter shows what the link would carry.

Reaching it. `getUserMedia` only works in a secure context, so a browser will refuse
the camera on http://<server-ip>:8800. Use an SSH tunnel and open it as localhost:

    # on the server
    /home/pasindu/lite-venv/bin/python "Lightweight model/webapp/server.py"

    # on the laptop
    ssh -N -L 8800:127.0.0.1:8800 pasindu@<server>

    # then open http://127.0.0.1:8800

--host 0.0.0.0 binds publicly and prints a token URL, but the camera will still be
blocked by the browser unless you put HTTPS in front of it. The tunnel is the path
that works.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import secrets
import signal
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
LP_ROOT = "/home/pasindu/LivePortrait-encodec"
sys.path.insert(0, PROJ)
sys.path.insert(0, LP_ROOT)
sys.path.insert(0, os.path.join(PROJ, "tools"))

import cv2  # noqa: E402
import torch  # noqa: E402

from lite.model import LiteRenderer  # noqa: E402
from src.utils.camera import get_rotation_matrix  # noqa: E402
from src.utils.crop import crop_image  # noqa: E402
from lite.schedule import HoldScheduler  # noqa: E402
from lite.async_motion import AsyncMotion  # noqa: E402
from lite.graph_renderer import GraphedRenderer  # noqa: E402
from lite.fast_landmark import check_landmark_device  # noqa: E402
from teacher_pass import Teacher  # noqa: E402
from src.utils.retargeting_utils import (calc_eye_close_ratio,  # noqa: E402
                                         calc_lip_close_ratio)


def encode_rgb(t_u8, quality):
    """JPEG-encode a uint8 CHW RGB tensor that is still on the device.

    The win here is the **dtype**, not the device. The old path did
    `pred.float().clamp(0,1).permute(...).cpu().numpy() * 255` -- copying a float32 frame
    off the GPU, 3.1 MB at 512x512, and converting on the CPU. Rounding to uint8 on the
    device first makes that copy 0.79 MB, a 4x reduction, and the endpoint's `encode_ms`
    at 512 fell from 16.7 ms to ~10.6 ms.

    **nvJPEG was tried for the encode itself and rejected**, on two measurements taken
    interleaved (sequential arms on a shared GPU are not comparable):

        size  quality   nvJPEG   cv2    speedup   nvJPEG KiB   cv2 KiB
         256       75   1.31    0.49     0.37x         80.6      38.9
         512       90   1.65    2.28     1.38x        478.1     229.5

    It is **2-3x slower at 256**, which is the deployment resolution, and it emits
    **~2x the bytes** at the same nominal quality -- its quality scale is not libjpeg's.
    Doubling the wire bytes is the wrong trade in a project whose contribution is
    bandwidth, for 1.4x on an encode that is no longer the bottleneck.
    """
    a = t_u8.permute(1, 2, 0).cpu().numpy() if hasattr(t_u8, "permute") else t_u8
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return enc.tobytes() if ok else None


# --------------------------------------------------------------------------- crop
class LiveCropper:
    """Face crop for a live stream: detect once, then track.

    Running the detector on every frame lets it re-pick a face independently each time;
    measured on a held-out clip that made the crop box jump 14.8x its own median step at
    8 frames out of 250. Tracking removed every one of those and was 1.9x faster,
    because it skips the detector. See tools/teacher_pass.py:read_frames_tracked.
    """

    def __init__(self, crop_cfg, cropper, redetect_after=30):
        self.cfg, self.c, self.prev = crop_cfg, cropper, None
        self.redetect_after = redetect_after   # frames of failure before giving up
        self.misses = 0

    def reset(self):
        self.prev, self.misses = None, 0

    def __call__(self, rgb, size=512):
        try:
            if self.prev is None:
                faces = self.c.face_analysis_wrapper.get(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    flag_do_landmark_2d_106=True, direction=self.cfg.direction,
                    max_face_num=self.cfg.max_face_num)
                if not faces:
                    self.misses += 1
                    return None
                lmk = self.c.human_landmark_runner.run(rgb, faces[0].landmark_2d_106)
            else:
                lmk = self.c.human_landmark_runner.run(rgb, self.prev)
            self.prev, self.misses = lmk, 0
            d = crop_image(rgb, lmk, dsize=self.cfg.dsize, scale=self.cfg.scale,
                           vx_ratio=self.cfg.vx_ratio, vy_ratio=self.cfg.vy_ratio,
                           flag_do_rot=self.cfg.flag_do_rot)
            crop = cv2.resize(d["img_crop"], (size, size),
                              interpolation=cv2.INTER_CUBIC)
            return crop, lmk
        except Exception:
            self.misses += 1
            if self.misses > self.redetect_after:
                self.reset()                    # tracking is lost: detect again
            return None


def frame_scores(crop, lmk, angles):
    """Raw measurements of how good a frame is as a REFERENCE face.

    Same four as tools/pick_demo.py: eyes open, mouth shut, head frontal, image sharp.
    The reference is encoded once and reused for every rendered frame, so a blink or a
    blurred turn caught here degrades the whole call. Grabbing frame 0 -- which is what
    this did first -- is how the offline demos ended up with soft eyes.
    """
    l = np.asarray(lmk)[None]
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return {"eye": float(np.mean(calc_eye_close_ratio(l))),
            "lip": float(calc_lip_close_ratio(l)[0, 0]),
            "sharp": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
            "tilt": float(sum(abs(a) for a in angles))}


def rank_candidates(cands):
    """Standardise across the candidates collected, then combine. Returns the index
    of the best and a 0-100 confidence for the page to show."""
    def z(key, log=False):
        v = np.array([np.log1p(c[key]) if log else c[key] for c in cands], float)
        sd = v.std()
        return np.zeros_like(v) if sd < 1e-9 else (v - v.mean()) / sd
    # Eyes TYPICAL-open, not widest -- see tools/pick_demo.py:score_source. Picking
    # the widest frame bakes a stare into every rendered frame (measured 1.53x too
    # wide; a typical frame gave 1.13x).
    ev = np.array([c["eye"] for c in cands], float)
    target = float(np.median(ev))
    dev = np.abs(ev - target)
    sd = dev.std()
    eye_term = np.zeros_like(dev) if sd < 1e-9 else -(dev - dev.mean()) / sd
    score = (1.0 * eye_term - 0.8 * z("lip")
             + 0.7 * z("sharp", log=True) - 1.0 * z("tilt"))
    best = int(np.argmax(score))
    spread = float(score.max() - score.min())
    conf = 100.0 if spread < 1e-6 else float(
        100.0 * (score[best] - score.min()) / spread)
    return best, conf


# --------------------------------------------------------------------------- engine
class Engine:
    """Everything that touches the GPU. One instance, one worker thread."""

    def __init__(self, checkpoint, device, half=True, motion_every=2,
                 motion_async=True, cuda_graph=True):
        self.device = torch.device(device)
        # Replay the per-frame renderer from a captured CUDA graph. Measured
        # interleaved: 2.19x on the median and 2.02x at P95, with bit-identical
        # output (max abs difference exactly 0). It lowers every frame by the same
        # amount, which is what a 20 fps FLOOR needs -- unlike the scheduler, which
        # moves the mean and not the floor. See lite/graph_renderer.py.
        self.cuda_graph = bool(cuda_graph) and self.device.type == "cuda"
        # How often the motion extractor runs. 2 is the plan of record: it halves
        # the largest stage of the endpoint for +0.0023 DISTS, and it beat every
        # distilled student that was tried (ARCHITECTURE_V2.md 3.1, 3.2).
        self.motion_every = int(motion_every)
        # Run the extractor off the render path. The scheduler fixes the MEAN
        # frame time and barely touches the p95, because an analysed frame still
        # costs what it always did; moving it off-thread fixes the p95, which is
        # what a 20 fps FLOOR is accepted on. ARCHITECTURE_V2.md 5.5.
        self.motion_async = bool(motion_async)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        self.cfg = cfg
        self.model = LiteRenderer(
            width=cfg.get("width", 32), upscale=cfg.get("upscale", 1),
            motion_block_expansion=cfg.get("motion_block_expansion", 32),
            motion_num_blocks=cfg.get("motion_num_blocks", 4)).to(self.device).eval()
        own = self.model.state_dict()
        self.model.load_state_dict(
            {k: v for k, v in ck["model"].items()
             if k in own and own[k].shape == v.shape}, strict=False)
        # The renderer ran in fp32 until 11 Dec 2026 while only the teacher was
        # halved. Eager that costs nothing -- the pipeline is launch-bound, so
        # precision does not reach the critical path. Once the CUDA graph removes
        # the launch overhead the model becomes compute-bound enough for fp16 to
        # pay: 2.92 -> 1.99 ms, a further 1.47x. Measured cost on 100 driving
        # frames: +0.0003 DISTS, eyes -0.0001, mean pixel difference 0.24/255.
        self.model_dtype = (torch.float16
                            if half and self.device.type == "cuda"
                            else torch.float32)
        self.model = self.model.to(self.model_dtype)
        self.out_size = 256 * cfg.get("upscale", 1)
        self.step = ck.get("step", "?")
        self.teacher = Teacher(self.device, half=half)

        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        self.crop_cfg = CropConfig()
        self.cropper_impl = Cropper(crop_cfg=self.crop_cfg)
        # The landmark ONNX session falls back to CPU SILENTLY if onnxruntime cannot find
        # libcublasLt.so.13 (it ships inside the torch wheel, not on the system path).
        # That is 82.8 ms per frame instead of 4.9 -- 17x -- with no other symptom. Fail
        # loudly here rather than serve a call at 10 fps. See lite/fast_landmark.py.
        check_landmark_device(self.cropper_impl.human_landmark_runner)

        # Captured on the first set_reference, then only refreshed -- the pyramid and
        # the motion reference live in static buffers, so changing reference mid-call
        # does not re-capture.
        self.graph = GraphedRenderer(self.model, self.device) if self.cuda_graph else None

    def new_cropper(self):
        return LiveCropper(self.crop_cfg, self.cropper_impl)

    @torch.no_grad()
    def head_angles(self, rgb512):
        info = self.teacher.kp_info(self.teacher.prepare(rgb512))
        return [float(info[k].reshape(-1)[0]) for k in ("pitch", "yaw", "roll")]

    # ---- reference, encoded once per call ----
    @torch.no_grad()
    def set_reference(self, rgb512):
        info = self.teacher.kp_info(self.teacher.prepare(rgb512))
        x_s = self.teacher.transform_keypoint(info)
        R_s = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
        scale_s = info["scale"].reshape(1, 1)
        t = torch.from_numpy(cv2.resize(rgb512, (256, 256))).permute(2, 0, 1)[None]
        src_t = (t.float() / 255.).to(self.device).to(self.model_dtype)
        x_s = x_s.to(self.model_dtype)
        R_s = R_s.to(self.model_dtype)
        scale_s = scale_s.to(self.model_dtype)
        call = self.model.prepare_call(src_t, x_s)
        if self.graph is not None:
            # Any valid packet sizes the per-frame buffers; the reference's own
            # keypoints are one. Capture happens here, while the reference is being
            # chosen, rather than on the first rendered frame.
            self.graph.set_reference(call, x_s, R_s, scale_s,
                                     x_s, R_s, scale_s.reshape(1, 1))
        return {"info": info, "x_s": x_s, "R_s": R_s, "scale_s": scale_s,
                "call": call}

    def _forward(self, ref, x_d, R_d, scale_d):
        """One rendered frame, from the CUDA graph when it is available.

        The graph's output buffer is reused by the next replay, so the caller must
        consume it before rendering again. `render` converts to uint8 immediately,
        which allocates, so the single-threaded render path is safe.
        """
        if self.graph is not None:
            # copy_ into the static buffers casts, so the caller need not.
            return self.graph(x_d, R_d, scale_d.reshape(1, 1))
        d = self.model_dtype
        return self.model(ref["call"]["pyramid"], ref["x_s"], x_d.to(d), ref["R_s"],
                          R_d.to(d), ref["scale_s"],
                          scale_d.reshape(1, 1).to(d), ref=ref["call"])

    # ---- one driving frame ----
    @torch.no_grad()
    def render(self, ref, rgb512, sched=None):
        """Render one frame. `sched` is a HoldScheduler, or None to analyse every frame.

        The whole motion stage is skipped on a held frame, compose included: compose is
        deterministic given a fixed reference, so holding the composed (x_d, R_d, scale_d)
        is identical to holding the raw code and composing again, minus 1.8 ms. The
        renderer still runs on every frame -- it is the picture, not the code.

        Cost of holding, measured on 12 held-out videos x 40 consecutive frames
        (tools/motion_rate.py, `hold` fill): +0.0023 DISTS at every=2, +0.0041 at every=3,
        against the student's own 0.0022 gap to its teacher. See lite/schedule.py.
        """
        t0 = time.perf_counter()
        if isinstance(sched, AsyncMotion):
            # The extractor runs on its own thread and stream; this frame renders with
            # whatever code is newest. See lite/async_motion.py for why that is sound:
            # `hold` already established that a slightly stale code is acceptable, and
            # a late one is not. The motion cost does not appear in this frame at all.
            analysed = sched.offer(ref, rgb512)
            drv, composed = sched.current()
            x_d, R_d, scale_d = composed
            t1 = time.perf_counter()
            pred = self._forward(ref, x_d, R_d, scale_d)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            # Stay on the device: the caller encodes here, so the float frame never
            # crosses the bus. See encode_rgb().
            out = (pred[0].float().clamp(0, 1) * 255).round().to(torch.uint8)
            return (out, (t1 - t0) * 1000, (t2 - t1) * 1000, drv, analysed)
        analysed = sched is None or sched.should_analyse()
        if analysed:
            drv = self.teacher.kp_info(self.teacher.prepare(rgb512))
            composed = self.teacher.compose(ref["info"], drv, ref["x_s"])
            if sched is not None:
                sched.submit((drv, composed))
        else:
            drv, composed = sched.current()
        x_d, R_d, scale_d = composed
        if sched is not None:
            sched.advance()
        if self.device.type == "cuda" and analysed:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = self._forward(ref, x_d, R_d, scale_d)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        # Stay on the device: the caller encodes here, so the float frame never crosses
        # the bus. See encode_rgb().
        out = (pred[0].float().clamp(0, 1) * 255).round().to(torch.uint8)
        return (out, (t1 - t0) * 1000, (t2 - t1) * 1000, drv, analysed)

    @staticmethod
    def code_bytes(drv):
        """Bytes a real sender would transmit for this frame, at fp16.

        The semantic code is the driving frame's expression, head rotation,
        translation and scale -- not the picture. Counted from the tensors the motion
        extractor actually produced, so the number cannot drift away from the model.
        """
        n = 0
        for k in ("exp", "pitch", "yaw", "roll", "t", "scale"):
            v = drv.get(k)
            if v is not None:
                n += int(np.prod(tuple(v.shape))) if hasattr(v, "shape") else 1
        return n * 2        # fp16


# --------------------------------------------------------------------------- session
class Session:
    def __init__(self, engine, search_n=20):
        self.engine = engine
        self.cropper = engine.new_cropper()
        # One scheduler per connection, like the cropper: its state is the last analysed
        # code, which is per-caller. Reset whenever the reference changes.
        self.sched = (AsyncMotion(engine, every=engine.motion_every)
                      if engine.motion_async
                      else HoldScheduler(every=engine.motion_every))
        self.ref = None
        self.want_crop = True         # send back the aligned input too
        self.search_n = search_n      # frames to look at before choosing a reference
        self.cands = []               # (crop, metrics) while searching
        self.ref_jpg = None           # thumbnail of the chosen reference
        self.ref_conf = None
        self.start_search()

    def start_search(self):
        self.cands = []
        self.searching = True
        # The held code is COMPOSED against a particular reference (relative expression,
        # relative scale, R_d @ R_ref^T @ R_s). Carried across a reference change it is not
        # merely stale, it is wrong -- it would warp the new source by the old reference's
        # offsets. Clearing is cheap: the next frame is analysed unconditionally, because
        # should_analyse() is always True while there is no code.
        self.sched.reset()

    def handle(self, jpeg: bytes, quality: int, want_crop: bool = True,
               send_ref: bool = False):
        """Runs on the worker thread. Returns (stats, render jpeg, crop jpeg)."""
        t_in = time.perf_counter()
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "bad jpeg"}, None, None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_dec = time.perf_counter()

        got = self.cropper(rgb, 512)
        if got is None:
            return {"error": "no face", "recv_bytes": len(jpeg)}, None, None
        crop, lmk = got
        t_crop = time.perf_counter()

        # ---- choosing the reference ----
        if self.searching:
            angles = self.engine.head_angles(crop)
            self.cands.append((crop, frame_scores(crop, lmk, angles)))
            if len(self.cands) < self.search_n:
                return ({"searching": self.search_n - len(self.cands),
                         "recv_bytes": len(jpeg),
                         "crop_ms": round((t_crop - t_dec) * 1000, 2)}, None, None)
            best, conf = rank_candidates([m for _, m in self.cands])
            chosen, met = self.cands[best]
            self.ref = self.engine.set_reference(chosen)
            if isinstance(self.sched, AsyncMotion):
                # offer() never blocks, so the first frame would have no code at all.
                # Analyse the reference frame inline, once, to seed it.
                self.sched.prime(self.ref, chosen)
            self.ref_conf = round(conf, 1)
            okr, encr = cv2.imencode(".jpg", cv2.cvtColor(
                cv2.resize(chosen, (160, 160)), cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            self.ref_jpg = encr.tobytes() if okr else None
            self.ref_metrics = {k: round(v, 3) for k, v in met.items()}
            self.cands, self.searching = [], False
        if self.ref is None:
            self.start_search()
            return ({"searching": self.search_n, "recv_bytes": len(jpeg)}, None, None)

        out, motion_ms, render_ms, drv, analysed = self.engine.render(
            self.ref, crop, self.sched)
        enc = encode_rgb(out, quality)
        if enc is None:
            return {"error": "encode failed"}, None, None
        # The same crop the renderer saw. Without it the page compares a wide webcam
        # shot against a tight face crop, which flatters or damns the model for
        # nothing but framing.
        crop_jpg = None
        if want_crop:
            okc, encc = cv2.imencode(
                ".jpg", cv2.cvtColor(cv2.resize(crop, (self.engine.out_size,) * 2),
                                     cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if okc:
                crop_jpg = encc.tobytes()
        t_end = time.perf_counter()
        return ({
            "decode_ms": round((t_dec - t_in) * 1000, 2),
            "crop_ms": round((t_crop - t_dec) * 1000, 2),
            "motion_ms": round(motion_ms, 2),
            "render_ms": round(render_ms, 2),
            "encode_ms": round((t_end - t_crop) * 1000 - motion_ms - render_ms, 2),
            "server_ms": round((t_end - t_in) * 1000, 2),
            "recv_bytes": len(jpeg),
            "sent_bytes": len(enc),
            "code_bytes": self.engine.code_bytes(drv) if analysed else 0,
            "analysed": analysed,
            "motion_every": self.sched.every,
            "analysed_rate": (self.sched.stats()["rate"]
                              if isinstance(self.sched, AsyncMotion)
                              else round(self.sched.rate(), 3)),
            "motion_async": isinstance(self.sched, AsyncMotion),
            "motion_dropped": (self.sched.dropped
                               if isinstance(self.sched, AsyncMotion) else 0),
            "out_size": self.engine.out_size,
            "render_bytes": len(enc),
            "crop_bytes": len(crop_jpg or b""),
            "ref_conf": self.ref_conf,
            "ref_metrics": getattr(self, "ref_metrics", None),
            "ref_jpg_b64": (base64.b64encode(self.ref_jpg).decode()
                            if self.ref_jpg and send_ref else None),
        }, enc, crop_jpg)


# --------------------------------------------------------------------------- serving
def read_static(name):
    with open(os.path.join(HERE, name), "rb") as fh:
        return fh.read()


async def main_async(args):
    print("loading model…", flush=True)
    engine = Engine(args.checkpoint, args.device, half=not args.fp32,
                    motion_every=args.motion_every,
                    motion_async=not args.motion_sync,
                    cuda_graph=not args.no_cuda_graph)
    print(f"  {os.path.basename(os.path.dirname(args.checkpoint))} step {engine.step}"
          f" | width {engine.cfg.get('width')} | out {engine.out_size}px"
          f" | {args.device}", flush=True)
    if engine.motion_every > 1:
        cost = {2: 0.0023, 3: 0.0041, 4: 0.0059}.get(engine.motion_every)
        print(f"  motion extractor every {engine.motion_every} frames, last code held "
              f"between" + (f" (+{cost:.4f} DISTS)" if cost else "")
              + (", OFF the render thread" if engine.motion_async else ", inline"),
              flush=True)

    pool = ThreadPoolExecutor(max_workers=1)   # one GPU, one worker
    loop = asyncio.get_running_loop()

    async def handler(ws):
        session = Session(engine, search_n=args.search_frames)
        pending = {"frame": None}
        busy = {"v": False}
        sent_ref = {"v": False}      # the thumbnail only needs to go once
        peer = getattr(ws, "remote_address", None)
        print(f"  client connected {peer}", flush=True)

        async def pump():
            """Render the LATEST frame only. A backlog would add latency with every
            frame and never recover; dropping is what a call does."""
            while True:
                if pending["frame"] is None:
                    await asyncio.sleep(0.002)
                    continue
                jpeg, client_t = pending["frame"]
                pending["frame"] = None
                busy["v"] = True
                try:
                    send_ref = not sent_ref["v"]
                    stats, out, crop = await loop.run_in_executor(
                        pool, session.handle, jpeg, args.quality,
                        session.want_crop, send_ref)
                    if stats.get("ref_jpg_b64"):
                        sent_ref["v"] = True
                    if stats.get("searching"):
                        sent_ref["v"] = False
                except Exception as e:                      # keep the call alive
                    stats, out, crop = {"error": f"{type(e).__name__}: {e}"}, None, None
                busy["v"] = False
                stats["client_t"] = client_t
                head = json.dumps(stats).encode()
                payload = (struct.pack(">I", len(head)) + head
                           + (out or b"") + (crop or b""))
                try:
                    await ws.send(payload)
                except Exception:
                    return

        task = asyncio.create_task(pump())
        try:
            async for msg in ws:
                if isinstance(msg, str):
                    try:
                        cmd = json.loads(msg)
                    except Exception:
                        continue
                    if cmd.get("cmd") == "set_reference":
                        session.start_search()
                        session.ref = None
                        print("  searching for a new reference", flush=True)
                    elif cmd.get("cmd") == "want_crop":
                        session.want_crop = bool(cmd.get("on", True))
                    continue
                # binary: 8-byte client timestamp (ms) then JPEG
                if len(msg) < 8:
                    continue
                client_t = struct.unpack(">d", msg[:8])[0]
                pending["frame"] = (msg[8:], client_t)
        finally:
            task.cancel()
            print(f"  client gone {peer}", flush=True)

    token = args.token or ("" if args.host in ("127.0.0.1", "localhost")
                           else secrets.token_urlsafe(12))

    async def process_request(connection, request):
        path = request.path.split("?")[0]
        if path == "/ws":
            return None                      # let the websocket handshake proceed
        if token and token not in request.path and path != "/healthz":
            return Response(401, "Unauthorized",
                            Headers({"Content-Type": "text/plain"}), b"need token\n")
        if path in ("/", "/index.html"):
            body = read_static("index.html")
            return Response(200, "OK", Headers({
                "Content-Type": "text/html; charset=utf-8",
                "Cache-Control": "no-store",
                "Content-Length": str(len(body))}), body)
        if path == "/healthz":
            return Response(200, "OK", Headers({"Content-Type": "text/plain",
                                                "Content-Length": "3"}), b"ok\n")
        return Response(404, "Not Found", Headers({"Content-Type": "text/plain",
                                                   "Content-Length": "10"}),
                        b"not found\n")

    async with serve(handler, args.host, args.port, process_request=process_request,
                     max_size=8 * 1024 * 1024, ping_interval=20):
        url = f"http://{args.host}:{args.port}/"
        if token:
            url += f"?t={token}"
        print("=" * 72)
        print(f"serving on {url}")
        if args.host not in ("127.0.0.1", "localhost"):
            print("NOTE: browsers block the webcam on plain http from a remote host.")
            print("      Use the tunnel instead:")
        print(f"  ssh -N -L {args.port}:127.0.0.1:{args.port} pasindu@<server>")
        print(f"  then open http://127.0.0.1:{args.port}")
        print("=" * 72, flush=True)
        # Wait on an event that the signal handlers set, not on a never-finishing
        # Future. Ctrl+C into the Future raises KeyboardInterrupt from inside the
        # serve() block, so asyncio closes the loop while websockets still holds
        # handler coroutines for closed connections -- which prints a wall of
        # "Exception ignored in: <coroutine ...> RuntimeError: no running event loop"
        # that looks like a crash during a demo. Exiting the block normally lets
        # serve() close its connections first.
        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError):
                pass                      # not POSIX, or no handler slot: Ctrl+C still works
        await stop.wait()
        print("\nclosing…", flush=True)
    pool.shutdown(wait=False, cancel_futures=True)
    print("stopped", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--quality", type=int, default=85,
                    help="JPEG quality of the rendered frame sent back")
    ap.add_argument("--token", default=None)
    ap.add_argument("--search-frames", type=int, default=20,
                    help="frames examined before picking the reference face")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--motion-sync", action="store_true",
                    help="Run the motion extractor inline on the render thread, "
                         "as v1 did. The default runs it on its own thread and "
                         "CUDA stream (lite/async_motion.py), which halves the "
                         "p95 frame time -- the statistic a 20 fps floor is "
                         "accepted on.")
    ap.add_argument("--motion-every", type=int, default=2,
                    help="Run the motion extractor on every Nth frame and hold "
                         "the last code between (lite/schedule.py). 1 analyses "
                         "every frame. 2 is the default and the plan of record: "
                         "it removes ~37%% of endpoint cost for +0.0023 DISTS, "
                         "about the size of the student's whole gap to its "
                         "teacher. 3 costs +0.0041 and halves the stage again.")
    ap.add_argument("--no-cuda-graph", action="store_true",
                    help="Do not replay the renderer from a captured CUDA graph. "
                         "The graph is 2.19x on the median and 2.02x at P95 with "
                         "bit-identical output, so this is for debugging only.")
    args = ap.parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
