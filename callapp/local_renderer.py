# coding: utf-8
"""RealFT Call local renderer: draws the other participants' faces on THIS computer's GPU.

With it, a call is end-to-end semantic: once per person, the call server sends a small avatar package (the tracking
result of their enrolment photo, about 1-1.5 MB); after that only their face MOTION reaches this laptop, 97 bytes a
frame, and this program turns it into their face with the same models the benchmarks use (GAGAvatar head + one of
our refiners, 9 px anchor and colour gain, ARKit -> FLAME map v3d, photo calibration). The call page's Model menu
switches between them live: r23a (the final model, 29 Dec), r15, r13, r10 (50k-splat head) and GAGAvatar itself, for
comparison. The sender lip fix runs here too (lipfix_live.py: the sender's real lip opening sets the jaw, 29 Dec); the
eye fix still runs on recorded video only.

The call page (index.html, "Draw faces on this computer" ticked) talks to it on ws://127.0.0.1:8791:
  page -> here   'V' <u16 id> <u32 json_len> <json> <16-bit PNG of the tracked photo>     a person's avatar, once
                 'M' <u16 id> <u32 t_ms> <52 x u8 blendshapes> <9 x f32 rotation> <u16 lip>  their motion, every frame
                 {"t": "drop", "id": n}                                                   they left
                 {"t": "model", "name": "r23a"}                                           draw faces with this model
  here -> page   'F' <u16 id> <u32 t_ms> <JPEG>                                           their face, drawn here
                 {"t": "local", ...}                                                      build progress and speed

    Laptop (the RTX 4050 kit's venv):   .venv\\Scripts\\python.exe local_renderer.py
    Server (for the equivalence test):  /mnt/pasindu_drive/semface/.venv-train/bin/python -I callapp/local_renderer.py
"""
import argparse
import asyncio
import json
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if (HERE / "repo" / "semface").is_dir():                       # inside the laptop kit
    REPO = HERE / "repo"
    WEIGHTS = {k: HERE / "weights" / f"{k}.pt" for k in ("r23a", "r15", "r13", "r10")}
    os.environ.setdefault("TORCH_HOME", str(HERE / "torch_home"))
    sys.path[:0] = [str(HERE), str(REPO), str(HERE / "site_extras")]
else:                                                         # on the server
    REPO = Path("/mnt/pasindu_drive/semface")
    RUNS = Path("/home/pasindu/lite_runs/realft")
    WEIGHTS = {"r23a": RUNS / "r23a/final.pt", "r15": RUNS / "r15/final.pt", "r13": RUNS / "r13/final.pt", "r10": RUNS / "r10/chosen.pt"}
    sys.path[:0] = [str(HERE), "/home/pasindu/callapp_libs", str(REPO),
                    str(REPO / "third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311")]
MAP = REPO / "weights" / "arkit_to_flame" / "gagavatar_synth_v3d.npz"
# name -> (menu label, refiner checkpoint or None for GAGAvatar's own refiner, which splat it was trained and benchmarked on)
MODELS = {"r23a": ("Ours r23a (final)", WEIGHTS["r23a"], "full"),
          "r15": ("Ours r15", WEIGHTS["r15"], "full"),
          "r13": ("Ours r13", WEIGHTS["r13"], "full"),
          "r10": ("Ours r10 (light splat)", WEIGHTS["r10"], "sparse"),
          "gagavatar": ("GAGAvatar (original, slow)", None, "full")}

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lipfix_live import aperture_from_u16  # noqa: E402


# ---- the avatar package (built by server.py's avatar_package(), read here) ----
def decode_package(buf):
    """bytes after 'V' -> (id, info dict, tracked dict for GAGAvatarRenderer.build_from_tracked)"""
    pid, n = struct.unpack_from("<HI", buf, 0)
    info = json.loads(buf[6:6 + n].decode())
    img16 = cv2.imdecode(np.frombuffer(buf[6 + n:], np.uint8), cv2.IMREAD_UNCHANGED)        # 512x512x3 uint16, BGR
    image = (cv2.cvtColor(img16, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535.0).transpose(2, 0, 1)
    tracked = {"image": image, "shapecode": np.asarray(info["shapecode"], np.float32),
               "transform_matrix": np.asarray(info["transform_matrix"], np.float32).reshape(3, 4)}
    return pid, info, tracked


# ---- exact copies of the benchmark's helpers (files/multiview-bench/render.py, files/profile-benchmark/render.py) ----
def rodrigues(v):
    return cv2.Rodrigues(np.asarray(v, np.float64).reshape(3, 1))[0]


def view_poses(global_pose, yaw_deg, pitch_deg, yaw_sign, pitch_sign):
    Ry = rodrigues([0, np.deg2rad(yaw_sign * yaw_deg), 0])
    Rx = rodrigues([np.deg2rad(pitch_sign * pitch_deg), 0, 0])
    return np.asarray([cv2.Rodrigues(Rx @ Ry @ rodrigues(g))[0].ravel() for g in global_pose], np.float32)


def apply_calibration(global_pose, C):
    return np.asarray([cv2.Rodrigues(rodrigues(g) @ C)[0].ravel() for g in global_pose], np.float32)


def sparse_avatar(avatar, budget, n_flame_verts):
    gs = avatar.state["gs"]
    opacity = gs["opacities"][0, n_flame_verts:, 0]
    count = min(budget - n_flame_verts, len(opacity))
    idx = (torch.topk(opacity, count).indices + n_flame_verts).sort().values
    idx = torch.cat((torch.arange(n_flame_verts, device=idx.device), idx))
    out = copy(avatar)
    out.state = dict(avatar.state, gs={k: v.index_select(1, idx) for k, v in gs.items()})
    return out


class Anchored(torch.nn.Module):
    def __init__(self, model, px=9):
        super().__init__()
        self.model, self.gain, self.px = model, None, px

    def forward(self, x):
        y = self.model(x)
        cov = torch.nn.functional.max_pool2d((x[:, :3].amax(1, keepdim=True) > 4 / 255).to(y.dtype), 2 * self.px + 1, 1, self.px)
        y = y * cov
        return y if self.gain is None else y * self.gain.to(y.dtype)


def anchored(model, renderer, full, arm, px=9, yaw_sign=-1.0, pitch_sign=1.0):
    a = Anchored(model, px)
    gp = [view_poses(np.zeros((1, 3), np.float32), yaw, 0.0, yaw_sign, pitch_sign)[0] for yaw in (-20.0, 0.0, 20.0)]
    zero = dict(expression=np.zeros(100, np.float32), jaw_pose=np.zeros(3, np.float32), eye_pose=np.zeros(6, np.float32))
    num = den = 0
    for g in gp:
        renderer.student = None
        ref = renderer.render_flame_tensor(full, dict(zero, global_pose=g))
        renderer.student = a
        ours = renderer.render_flame_tensor(arm, dict(zero, global_pose=g))
        k = (ref.amax(0) > 12 / 255).float()[None, None]
        k = 1 - torch.nn.functional.max_pool2d(1 - k, 25, 1, 12)
        k[..., 330:, :] = 0
        num, den = num + (ref * k[0]).sum((1, 2)), den + (ours * k[0]).sum((1, 2))
    a.gain = (num / den.clamp(min=1)).clamp(0.8, 1.25)[None, :, None, None]
    return a


class LocalEngine:
    """Everything on the GPU, used from ONE worker thread (the renderer is not thread-safe)."""

    def __init__(self, model="r23a", size=512, quality=90, lipfix=True):
        from semface.code.arkit_to_flame import ArkitToFlame
        from semface.render.fast_refiner import load_student
        from semface.render.gagavatar import N_FLAME_VERTS, GAGAvatarRenderer
        self.nfv = N_FLAME_VERTS
        self.r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=None)
        self.r.load()
        self.refiners = {}
        for name, (_, ck, _) in MODELS.items():
            if ck is None:
                self.refiners[name] = None
            elif Path(ck).exists():
                self.refiners[name] = load_student(Path(ck), self.r.device, half=True)
            else:
                print(f"model {name}: {ck} not found, left out of the menu", flush=True)
        self.model = model if model in self.refiners else next(iter(self.refiners))
        self.map = ArkitToFlame.load(MAP)
        self.size, self.quality = size, quality
        self.people = {}
        self.lipfix = lipfix              # live lip retargeting (lipfix_live.py), on unless --no-lipfix
        # JPEG on the GPU (nvJPEG through torchvision): ~0.3 ms instead of ~3 ms on the CPU, and only the compressed
        # bytes cross to the CPU. Falls back to OpenCV where this torchvision build has no GPU encoder.
        self.gpu_jpeg = False
        try:
            from torchvision.io import encode_jpeg
            encode_jpeg(torch.zeros(3, 16, 16, dtype=torch.uint8, device="cuda"), quality=quality).cpu()
            self.encode_jpeg, self.gpu_jpeg = encode_jpeg, True
        except Exception as ex:
            print(f"GPU JPEG not available ({type(ex).__name__}), using OpenCV", flush=True)

    def add(self, pid, info, tracked):
        from semface.tracker import smoothing
        t0 = time.time()
        with torch.inference_mode():
            full = self.r.build_from_tracked(tracked)
        full.state.pop("student", None)
        p = SimpleNamespace(full=full, sparse=None, views={}, C=np.asarray(info["C"], np.float64).reshape(3, 3),
                            transpose=bool(info["transpose"]), names=info.get("names"),
                            pose_f=smoothing.pose_filter(), blend_f=smoothing.blend_filter())
        from lipfix_live import LiveLipFix
        p.lip = LiveLipFix(self.r.flame, full.state["shape"]) if self.lipfix else None
        v = self.view(p, self.model)
        self.people[pid] = p
        st = v.state.get("student")
        return time.time() - t0, (st.gain.flatten().float().cpu().numpy().round(3).tolist() if st is not None else None)

    @torch.inference_mode()
    def view(self, p, name):
        """person p as drawn by model `name`: the splat that model was benchmarked on, with that model's refiner anchored
        to this person (built once per person and model, then kept)"""
        v = p.views.get(name)
        if v is None:
            _, ck, splat = MODELS[name]
            if splat == "sparse" and p.sparse is None:
                p.sparse = sparse_avatar(p.full, 50000, self.nfv)
            arm = p.sparse if splat == "sparse" else p.full
            student = None
            if ck is not None:
                student = anchored(self.refiners[name], self.r, p.full, arm)
            self.r.student = None                  # anchored() leaves its refiner here; GAGAvatar views need it empty
            v = copy(arm)
            v.state = dict(arm.state, student=student)
            p.views[name] = v
        return v

    def set_model(self, name):
        """switch every face to model `name`; prepares it for everyone already in the call"""
        t0 = time.time()
        self.model = name
        for p in self.people.values():
            self.view(p, name)
        return time.time() - t0

    def drop(self, pid):
        self.people.pop(pid, None)
        torch.cuda.empty_cache()

    def motion(self, p, raw01, rot9):
        """the call server's per-frame conversion (server.py handler 'M' + Engine.render), unchanged; raw01 = the 52
        blendshape bytes / 255 (here possibly interpolated between two packets by the playout buffer)"""
        from semface.tracker.convert import names_scores_to_arkit
        raw = np.asarray(raw01, np.float32)
        blend = names_scores_to_arkit(p.names, raw) if p.names else raw
        return blend, np.asarray(rot9, np.float64).reshape(3, 3)

    @torch.inference_mode()
    def render(self, pid, blend, rot, t_ms, jpeg=True, aperture=float("nan")):
        from semface.tracker.convert import angles_from_matrix
        p = self.people[pid]
        R = rot.T if p.transpose else rot
        M = np.eye(4); M[:3, :3] = R
        pose = np.zeros(6, np.float32); pose[:3] = angles_from_matrix(M)
        t = t_ms / 1000.0
        pose = p.pose_f(pose, t).astype(np.float32)
        blend = np.clip(p.blend_f(blend, t), 0, 1).astype(np.float32)
        fl = self.map(blend[None], pose[None])
        gp = apply_calibration(fl["global_pose"], p.C)[0]
        jaw = fl["jaw_pose"][0]
        if p.lip is not None:                 # the sender's real lip opening -> the jaw angle (lipfix_live.py)
            jaw = p.lip(fl["expression"][0], jaw, fl["eye_pose"][0], aperture)
        params = dict(expression=fl["expression"][0], jaw_pose=jaw, eye_pose=fl["eye_pose"][0], global_pose=gp)
        img = self.r.render_flame_tensor(self.view(p, self.model), params)
        if self.size != 512:
            img = torch.nn.functional.interpolate(img[None], size=self.size, mode="area")[0]
        if jpeg and self.gpu_jpeg:
            return self.encode_jpeg(img.mul(255).round().byte(), quality=self.quality).cpu().numpy().tobytes()
        rgb = img.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        if not jpeg:
            return rgb
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return jpg.tobytes()


class Playout:
    """One person's jitter buffer. Motion packets reach this laptop unevenly (the network delivers them late or in
    bunches), so instead of drawing each packet the moment it lands, samples are kept on the SENDER's clock (t_ms)
    and played out on a steady local clock, a little behind: at local time `now` the face shows the motion the sender
    had at  now - delay,  interpolated between the two packets around that instant (blendshapes linearly, the head
    rotation by a normalised blend of the two matrices). `delay` follows the network: the smallest transit seen in
    the last few seconds plus the 95th percentile of the extra delay on top of it (+8 ms), clamped to 15-150 ms, and
    it moves by at most 2 ms per frame so the motion never visibly speeds up or stalls when it adapts."""

    WINDOW = 4.0          # seconds of packet arrivals used for the delay estimate
    QUIET = 0.5           # stop drawing a face this long after its last packet (camera off, sender gone)

    def __init__(self):
        self.buf = []                     # (t_ms, raw01 float32[52], rot float64[3,3], lip aperture or nan), increasing t_ms
        self.hist = []                    # (arrival s, transit ms = arrival ms - t_ms)
        self.delay = None                 # playout offset, ms
        self.last_ts = None
        self.extra = 0.0                  # the jitter margin in use, ms (for the page's status line)

    def push(self, t_ms, raw_u8, rot9, now, aperture=float("nan")):
        if self.buf and t_ms < self.buf[-1][0] - 2000:          # the sender's clock restarted (page reloaded)
            self.buf, self.hist, self.delay, self.last_ts = [], [], None, None
        if self.buf and t_ms <= self.buf[-1][0]:                # duplicate or out of order
            return
        self.buf.append((t_ms, np.asarray(raw_u8, np.float32) / 255.0, np.asarray(rot9, np.float64).reshape(3, 3), aperture))
        self.hist.append((now, now * 1000.0 - t_ms))
        while self.hist and self.hist[0][0] < now - self.WINDOW:
            self.hist.pop(0)
        if self.last_ts is not None:                            # keep one sample older than what was last shown
            while len(self.buf) > 2 and self.buf[1][0] <= self.last_ts:
                self.buf.pop(0)
        if len(self.buf) > 200:
            del self.buf[:-200]

    def sample(self, now):
        """(t_ms, raw01, rot, lip aperture) to draw at local time `now`, or None when there is nothing new to show"""
        if not self.buf or now - self.hist[-1][0] > self.QUIET:
            return None
        d = np.asarray([x for _, x in self.hist])
        base = float(d.min())
        self.extra = float(np.clip(np.percentile(d - base, 95) + 8.0, 15.0, 150.0))
        target = base + self.extra
        self.delay = target if self.delay is None else self.delay + float(np.clip(target - self.delay, -2.0, 2.0))
        ts = now * 1000.0 - self.delay
        if self.last_ts is not None and ts <= self.last_ts:
            ts = self.last_ts + 1.0
        self.last_ts = ts
        b = self.buf
        if ts <= b[0][0]:
            return int(ts), b[0][1], b[0][2], b[0][3]
        if ts >= b[-1][0]:                                      # late: hold the newest pose until more arrives
            return int(ts), b[-1][1], b[-1][2], b[-1][3]
        i = next(k for k in range(1, len(b)) if b[k][0] >= ts)
        (t0, r0, R0, a0), (t1, r1, R1, a1) = b[i - 1], b[i]
        w = (ts - t0) / max(t1 - t0, 1e-6)
        R = (1 - w) * R0 + w * R1
        u, _, vt = np.linalg.svd(R)                              # back to the nearest rotation
        R = u @ vt
        ap = (1 - w) * a0 + w * a1 if np.isfinite(a0) and np.isfinite(a1) else (a1 if w >= 0.5 else a0)
        return int(ts), (1 - w) * r0 + w * r1, R, ap


class Session:
    """One call page connected to this renderer. Motion packets go into a playout buffer per person; a clock thread
    draws every face on a steady schedule (--fps) and hands the frames to the page."""

    def __init__(self, ws, engine, pool, fps):
        self.ws, self.e, self.pool, self.period = ws, engine, pool, 1.0 / fps
        self.play = {}                             # pid -> Playout
        self.lock = threading.Lock()               # play is filled on the event loop and read by the clock thread
        self.sending = False
        self.pending = {}                          # newest finished frame per person, waiting to be sent
        self.ms = []
        self.drawn = 0
        self.stop = threading.Event()
        self.loop = None

    async def send_json(self, m):
        try:
            await self.ws.send(json.dumps(m))
        except Exception:
            pass

    def queue_frame(self, pid, frame):
        """on the event loop: send the newest frame of each person, one send at a time, never dropping a person"""
        self.pending[pid] = frame
        if self.sending:
            return
        self.sending = True

        async def go():
            try:
                while self.pending:
                    await self.ws.send(self.pending.pop(next(iter(self.pending))))
            except Exception:
                pass
            finally:
                self.sending = False
        asyncio.ensure_future(go())

    def clock(self):
        """the steady drawing clock, in its own thread: time.perf_counter and time.sleep are precise on Windows from
        Python 3.11, while asyncio's loop clock there has a 15.6 ms resolution, which would bunch the frames again"""
        nxt = time.perf_counter()
        while not self.stop.is_set():
            nxt += self.period
            wait = nxt - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                nxt = time.perf_counter()                       # drawing overran a frame: restart the schedule
            now = time.perf_counter()
            with self.lock:
                jobs = [(pid, pb.sample(now)) for pid, pb in self.play.items()]
            jobs = [(pid, smp) for pid, smp in jobs if smp is not None]
            if not jobs:
                continue

            def work():
                out = []
                for pid, (t_ms, raw, rot, ap) in jobs:
                    if pid not in self.e.people:
                        continue
                    t0 = time.perf_counter()
                    blend, R = self.e.motion(self.e.people[pid], raw, rot)
                    jpg = self.e.render(pid, blend, R, t_ms, aperture=ap)
                    out.append((pid, t_ms, jpg, (time.perf_counter() - t0) * 1000))
                return out
            try:
                out = self.pool.submit(work).result()           # the engine's one thread (also builds and switches)
            except Exception as ex:
                print(f"render failed: {ex!r}", flush=True)
                continue
            for pid, t_ms, jpg, ms in out:
                self.ms.append(ms); self.drawn += 1
                self.loop.call_soon_threadsafe(self.queue_frame, pid, b"F" + struct.pack("<HI", pid, t_ms & 0xFFFFFFFF) + jpg)

    async def stats(self):
        while True:
            await asyncio.sleep(2)
            if self.ms:
                ms = np.asarray(self.ms); self.ms = []
                with self.lock:
                    buf = [pb.extra for pb in self.play.values() if pb.delay is not None]
                await self.send_json({"t": "local", "state": "stats", "people": len(self.e.people), "model": self.e.model,
                                      "render_ms": round(float(np.median(ms)), 1), "fps": round(len(ms) / 2, 1),
                                      "buffer_ms": round(float(np.mean(buf))) if buf else None})

    async def run(self):
        loop = asyncio.get_running_loop()
        await self.send_json({"t": "local", "state": "hello", "gpu": torch.cuda.get_device_name(0), "model": self.e.model,
                              "models": [{"name": n, "label": MODELS[n][0]} for n in self.e.refiners]})
        ticker = asyncio.ensure_future(self.stats())
        self.loop = loop
        th = threading.Thread(target=self.clock, daemon=True)
        th.start()
        try:
            async for msg in self.ws:
                if isinstance(msg, str):
                    m = json.loads(msg)
                    if m.get("t") == "drop":
                        pid = int(m.get("id", -1))
                        with self.lock:
                            self.play.pop(pid, None)
                        await loop.run_in_executor(self.pool, self.e.drop, pid)
                    elif m.get("t") == "model" and m.get("name") in self.e.refiners:
                        name = m["name"]
                        try:
                            secs = await loop.run_in_executor(self.pool, self.e.set_model, name)
                        except Exception as ex:
                            await self.send_json({"t": "local", "state": "error", "msg": f"could not switch to {name}: {ex}"})
                            continue
                        self.ms = []
                        print(f"model -> {name} ({secs:.1f} s to prepare)", flush=True)
                        await self.send_json({"t": "local", "state": "model", "name": name, "label": MODELS[name][0],
                                              "secs": round(secs, 1)})
                    continue
                tag = msg[:1]
                if tag == b"M" and len(msg) >= 1 + 2 + 4 + 52 + 36:
                    pid, t_ms = struct.unpack_from("<HI", msg, 1)
                    with self.lock:
                        pb = self.play.get(pid)
                        if pb is None:
                            pb = self.play[pid] = Playout()
                        ap = aperture_from_u16(struct.unpack_from("<H", msg, 95)[0]) if len(msg) >= 97 else float("nan")
                        pb.push(t_ms, np.frombuffer(msg, np.uint8, 52, 7), np.frombuffer(msg, "<f4", 9, 59), time.perf_counter(), ap)
                elif tag == b"V":
                    try:
                        pid, info, tracked = decode_package(msg[1:])
                    except Exception as ex:
                        await self.send_json({"t": "local", "state": "error", "msg": f"bad avatar package: {ex}"})
                        continue
                    if pid in self.e.people:
                        continue
                    await self.send_json({"t": "local", "id": pid, "state": "building",
                                          "msg": f"building {info.get('name', '?')}'s head on this GPU"})
                    try:
                        secs, gain = await loop.run_in_executor(self.pool, self.e.add, pid, info, tracked)
                    except Exception as ex:
                        await self.send_json({"t": "local", "id": pid, "state": "error", "msg": f"build failed: {ex}"})
                        continue
                    print(f"built {info.get('name')!r} (id {pid}) in {secs:.1f} s, colour gain {gain}", flush=True)
                    await self.send_json({"t": "local", "id": pid, "state": "ready", "secs": round(secs, 1)})
        finally:
            self.stop.set()
            th.join(timeout=2)
            ticker.cancel()
            for pid in list(self.e.people):
                await loop.run_in_executor(self.pool, self.e.drop, pid)


async def main_async(a):
    from websockets.asyncio.server import serve
    pool = ThreadPoolExecutor(max_workers=1)
    loop = asyncio.get_running_loop()
    print("loading GAGAvatar and our models ...", flush=True)
    engine = await loop.run_in_executor(pool, LocalEngine, a.model, a.size, a.quality, not a.no_lipfix)
    print("models in the menu: " + ", ".join(engine.refiners) + f"; starting with {engine.model}", flush=True)
    active = {"n": 0}

    async def handler(ws):
        if active["n"]:
            await ws.close(1013, "another call page is already using this renderer")
            return
        active["n"] += 1
        print("call page connected", flush=True)
        try:
            await Session(ws, engine, pool, a.fps).run()
        finally:
            active["n"] -= 1
            print("call page disconnected", flush=True)

    async with serve(handler, "127.0.0.1", a.port, max_size=16 * 1024 * 1024, compression=None):
        print("=" * 64)
        print(f"local renderer ready on ws://127.0.0.1:{a.port}  ({torch.cuda.get_device_name(0)})")
        print("open the call page and tick 'Draw faces on this computer'")
        print("=" * 64, flush=True)
        await asyncio.Future()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--model", default="r23a", choices=list(MODELS), help="model the faces start with (the page can switch)")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="faces drawn per second, on a steady clock (the senders' camera rate); motion between packets is "
                         "interpolated, so this does not depend on when the network delivers them")
    ap.add_argument("--no-lipfix", action="store_true", help="draw the jaw exactly as mapped, without live lip retargeting")
    ap.add_argument("--size", type=int, default=512, help="side of the drawn face (512 = full resolution)")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality handed to the page (local, so high)")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    try:
        asyncio.run(main_async(a))
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
