# coding: utf-8
"""RealFT Call: a browser video call where only face MOTION leaves each laptop.

Each browser runs MediaPipe's face landmarker locally and sends, per frame, 52 blendshape scores (1 byte each)
and the head rotation (9 floats): about 90 bytes. It sends one photo, once, at enrolment. This server builds each
participant's 3D head from that photo (GAGAvatar_track -> Gaussian head) and draws every frame with one of our
refiners, exactly as the benchmarks do: ARKit -> FLAME map v3d, photo calibration of the head pose, the 9 px anchor and
colour gain. The page's Model menu picks it for the whole room: r23a (the final model, default), r15, r13, r10 (50k-splat head) or
GAGAvatar itself, for comparison.
The rendered faces go back to everyone in the room as JPEG. Microphone audio is relayed as 16 kHz PCM.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I callapp/server.py --port 8790

Wire format (binary messages start with one ASCII tag byte):
  client -> server  'E' <u32 json_len> <json: {"matrix": [16 floats]}> <JPEG>     enrolment photo
                    'M' <u32 t_ms> <52 x u8 blendshapes, MediaPipe order> <9 x f32 rotation, row-major>
                        <u16 lip opening x 10000, 65535 = none>   (optional: older pages send 93 B without it)
                    'A' <PCM s16le mono 16 kHz, 20 ms>
  server -> client  'F' <u16 id> <u32 t_ms of the motion it shows> <JPEG>                    (server-drawn viewers)
                    'A' <u16 id> <PCM>
                    'V' <u16 id> <u32 json_len> <json> <16-bit PNG>   a person's avatar, once      (local-drawn viewers,
                    'M' <u16 id> <u32 t_ms> <52 u8> <9 f32> <u16>    their motion, every frame     joined with "local": true)
  A viewer that joins with "local": true draws the faces itself (local_renderer.py on its own GPU): after the one-time
  avatar package it receives only the 97-byte motion packets. If nobody in a room draws on the server, it draws nothing.
  JSON both ways for join / roster / status / chat / model ({"t": "model", "name": "r15"}: switch the room's model).
"""
import argparse
from copy import copy
import asyncio
import io
import json
import os
import secrets
import ssl
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SEM = Path("/mnt/pasindu_drive/semface")
sys.path[:0] = [str(Path(__file__).resolve().parent), "/home/pasindu/callapp_libs", str(ROOT), str(ROOT / "files/profile-benchmark"), str(SEM),
                str(SEM / "third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lipfix_live import aperture_from_u16  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.http11 import Response  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = Path("/home/pasindu/lite_runs/realft")
# name -> (menu label, refiner checkpoint or None for GAGAvatar's own refiner, which splat it was trained and benchmarked on)
MODELS = {"r23a": ("Ours r23a (final)", RUNS / "r23a/final.pt", "full"),
          "r15": ("Ours r15", RUNS / "r15/final.pt", "full"),
          "r13": ("Ours r13", RUNS / "r13/final.pt", "full"),
          "r10": ("Ours r10 (light splat)", RUNS / "r10/chosen.pt", "sparse"),
          "gagavatar": ("GAGAvatar (original, slow)", None, "full")}
MP_MODEL = SEM / "weights/mediapipe/face_landmarker.task"


def load_mv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mvrender", ROOT / "files/multiview-bench/render.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def head_crop(rgb, landmarks):
    """The square head crop every benchmark enrols from (files/hdtf-bench/hdtf_common.square_crop, copied): side 3.2
    face heights, clipped to the frame. GAGAvatar_track on the whole frame instead gave an avatar whose mouth opened
    half as much on one phone clip (my_video: 0.51 of the real lip opening against 0.97 from the crop, 29 Dec 2026).
    The head-pose calibration still uses MediaPipe on the whole photo, the same view as the live frames."""
    h, w = rgb.shape[:2]
    lm = np.asarray(landmarks)[:, :2] * (w, h)
    side = int(min(h, w, round(3.2 * float(np.ptp(lm[:, 1])))))
    x0 = int(np.clip(round(float(lm[:, 0].mean()) - side / 2), 0, w - side))
    y0 = int(np.clip(round(float(lm[:, 1].mean()) - 0.45 * side), 0, h - side))
    return x0, y0, side


class Engine:
    """Everything on the GPU. Used from ONE worker thread only (the renderer is not thread-safe)."""

    def __init__(self, out_size, quality, lipfix=True):
        from semface.code.arkit_to_flame import ArkitToFlame
        from semface.render.fast_refiner import load_student
        from semface.render.gagavatar import GAGAvatarRenderer
        self.mv = load_mv()
        cache = Path.home() / ".cache/lightweight-model/callapp_track.pt"
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=cache)
        self.r.load()
        self.refiners = {}
        for name, (_, ck, _) in MODELS.items():
            if ck is None:
                self.refiners[name] = None
            elif ck.exists():
                self.refiners[name] = load_student(ck, self.r.device, half=True)
            else:
                print(f"model {name}: {ck} not found, left out of the menu", flush=True)
        self.map = ArkitToFlame.load(SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
        self.out_size, self.quality = out_size, quality
        self.args = SimpleNamespace(anchor_px=9, yaw_sign=-1.0, pitch_sign=1.0)
        self.lipfix = lipfix                     # live lip retargeting (lipfix_live.py), on unless --no-lipfix

    def enroll(self, rgb, js_matrix, model):
        """photo -> a person: full splat (+ the 50k one when a model needs it), refiners anchored to this person per model,
        pose calibration, which matrix layout the browser uses"""
        from semface.code.pose_utils import orthonormalize
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
        t0 = time.time()
        tr = MediaPipeTracker(mode="image", smoothing=False)
        res = tr.process(np.ascontiguousarray(rgb), 0)
        tr.close()
        if res.matrix is None or res.landmarks is None:
            raise ValueError("no face found in the photo")
        x0, y0, side = head_crop(rgb, res.landmarks)           # the benchmarks' square head crop (29 Dec, README)
        tracked, _, cached = self.r.track(np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side]))  # ~60 s new, then cached
        with torch.inference_mode():
            avatar = self.r.build_from_tracked(tracked)
        avatar.state.pop("student", None)
        r_mp = orthonormalize(np.asarray(res.matrix, np.float64)[:3, :3])
        r_flame = orthonormalize(np.diag([-1., 1., -1.]) @ np.asarray(tracked["transform_matrix"], np.float64)[:3, :3].T)
        C = r_mp.T @ r_flame                                      # render.py calibration(), same photo
        transpose = False
        if js_matrix is not None and len(js_matrix) == 16:       # the browser's matrix for the same photo: row- or column-major?
            m = np.asarray(js_matrix, np.float64).reshape(4, 4)[:3, :3]
            transpose = np.abs(m.T - r_mp).sum() < np.abs(m - r_mp).sum()
        from semface.tracker import smoothing
        p = SimpleNamespace(full=avatar, sparse=None, views={}, C=C, transpose=transpose, pose_f=smoothing.pose_filter(),
                            blend_f=smoothing.blend_filter(), seconds=time.time() - t0, cached=cached,
                            tracked={k: tracked[k] for k in ("image", "shapecode", "transform_matrix")}, pkg=None)
        from lipfix_live import LiveLipFix
        p.lip = LiveLipFix(self.r.flame, avatar.state["shape"]) if self.lipfix else None
        self.view(p, model)
        p.seconds = time.time() - t0
        return p

    @torch.inference_mode()
    def view(self, p, name):
        """person p as drawn by model `name`: the splat that model was benchmarked on, with that model's refiner anchored
        to this person (built once per person and model, then kept)"""
        v = p.views.get(name)
        if v is None:
            _, ck, splat = MODELS[name]
            if splat == "sparse" and p.sparse is None:
                p.sparse, _ = self.mv.sparse_avatar(p.full, 50000)
            arm = p.sparse if splat == "sparse" else p.full
            student = None
            if ck is not None:
                student = self.mv.anchored(self.refiners[name], self.r, p.full, arm, self.args)
            self.r.student = None                  # anchored() leaves its refiner here; GAGAvatar views need it empty
            v = copy(arm)
            v.state = dict(arm.state, student=student)
            p.views[name] = v
        return v

    @torch.inference_mode()
    def render(self, p, blend, rot, t_ms, model, aperture=float("nan")):
        from semface.tracker.convert import angles_from_matrix
        R = rot.T if p.transpose else rot
        M = np.eye(4); M[:3, :3] = R
        pose = np.zeros(6, np.float32); pose[:3] = angles_from_matrix(M)
        t = t_ms / 1000.0
        pose = p.pose_f(pose, t).astype(np.float32)
        blend = np.clip(p.blend_f(blend, t), 0, 1).astype(np.float32)
        fl = self.map(blend[None], pose[None])
        gp = self.mv.apply_calibration(fl["global_pose"], p.C)[0]
        jaw = fl["jaw_pose"][0]
        if getattr(p, "lip", None) is not None:          # the sender's real lip opening -> the jaw angle (lipfix_live.py)
            jaw = p.lip(fl["expression"][0], jaw, fl["eye_pose"][0], aperture)
        params = dict(expression=fl["expression"][0], jaw_pose=jaw, eye_pose=fl["eye_pose"][0], global_pose=gp)
        img = self.r.render_flame_tensor(self.view(p, model), params)
        if self.out_size != 512:
            img = torch.nn.functional.interpolate(img[None], size=self.out_size, mode="area")[0]
        rgb = img.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return jpg.tobytes()


class Person:
    _ids = iter(range(1, 65535))

    def __init__(self, ws, room, name):
        self.id, self.ws, self.room, self.name = next(Person._ids), ws, room, name
        self.state, self.mic, self.cam = "lobby", True, True
        self.local = False                       # draws faces itself (local_renderer.py): gets 'V' + 'M', not 'F'
        self.has = set()                         # ids whose avatar package this local viewer already has
        self.av = None
        self.motion = None                       # latest (blend, rot, t_ms, lip aperture or nan)
        self.busy = False                        # a render for this person is queued or running
        self.sending = False                     # a frame to THIS viewer is still being written
        self.last_render = 0.0
        self.bytes_in, self.frames_in, self.t0 = 0, 0, time.time()

    def info(self):
        return {"id": self.id, "name": self.name, "state": self.state, "mic": self.mic, "cam": self.cam}


class Server:
    def __init__(self, args):
        self.args = args
        self.rooms = {}                           # room -> {id: Person}
        self.saved = {}                           # (room, name) -> enrolled avatar, so a rejoin skips the photo
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.engine = None
        self.min_dt = 1.0 / args.fps
        self.names = None
        self.room_model = {}                      # room -> model name the server draws that room's faces with

    async def start_engine(self):
        loop = asyncio.get_running_loop()
        self.engine = await loop.run_in_executor(self.pool, Engine, self.args.size, self.args.quality, not self.args.no_lipfix)
        if self.args.model not in self.engine.refiners:
            self.args.model = next(iter(self.engine.refiners))
        print("engine ready; models: " + ", ".join(self.engine.refiners) + f"; default {self.args.model}", flush=True)

    def model_of(self, room):
        return self.room_model.get(room, self.args.model)

    def model_list(self):
        return [{"name": n, "label": MODELS[n][0]} for n in self.engine.refiners]

    # ---- helpers
    def peers(self, p):
        return self.rooms.get(p.room, {}).values()

    async def send_json(self, p, msg):
        try:
            await p.ws.send(json.dumps(msg))
        except Exception:
            pass

    async def roster(self, room):
        people = [q.info() for q in self.rooms.get(room, {}).values()]
        await asyncio.gather(*(self.send_json(q, {"t": "roster", "people": people}) for q in self.rooms.get(room, {}).values()))

    def push(self, viewer, data):
        """send unless this viewer is still busy with the previous frame (a backlog only adds delay)"""
        if viewer.sending:
            return
        viewer.sending = True

        async def go():
            try:
                await viewer.ws.send(data)
            except Exception:
                pass
            finally:
                viewer.sending = False
        asyncio.ensure_future(go())

    # ---- local-drawn viewers: one avatar package per person, then motion only
    def avatar_package(self, p):
        """'V' message for person p: the tracking result of their photo (16-bit PNG + shape and camera), the
        photo-to-MediaPipe pose calibration and the blendshape order their browser sends. Built once, kept."""
        av = p.av
        if av.pkg is None:
            tr = av.tracked
            img = np.asarray(tr["image"], np.float32).transpose(1, 2, 0)
            ok, png = cv2.imencode(".png", cv2.cvtColor(np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16), cv2.COLOR_RGB2BGR))
            info = json.dumps({"name": p.name, "C": np.asarray(av.C).ravel().tolist(), "transpose": bool(av.transpose),
                               "names": getattr(p, "names", None),
                               "shapecode": np.asarray(tr["shapecode"], np.float32).ravel().tolist(),
                               "transform_matrix": np.asarray(tr["transform_matrix"], np.float32).ravel().tolist()}).encode()
            av.pkg = (info, png.tobytes())
        info, png = av.pkg
        return b"V" + struct.pack("<HI", p.id, len(info)) + info + png

    async def share_avatars(self, room):
        """every local-drawn viewer gets the package of every ready person it does not have yet (itself included)"""
        people = list(self.rooms.get(room, {}).values())
        for q in people:
            if not q.local:
                continue
            for p in people:
                if p.av is not None and p.id not in q.has:
                    q.has.add(p.id)
                    await self._safe_send(q, self.avatar_package(p))

    # ---- rendering
    def kick(self, p):
        if p.busy or p.av is None or p.motion is None or not p.cam:
            return
        if not any(not q.local for q in self.peers(p)):
            p.motion = None                       # every viewer draws this face itself
            return
        now = time.time()
        if now - p.last_render < self.min_dt:
            asyncio.get_running_loop().call_later(self.min_dt - (now - p.last_render), self.kick, p)
            return
        p.busy, p.last_render = True, now
        blend, rot, t_ms, ap = p.motion
        p.motion = None
        fut = asyncio.get_running_loop().run_in_executor(self.pool, self.engine.render, p.av, blend, rot, t_ms, self.model_of(p.room), ap)

        def done(f):
            p.busy = False
            try:
                jpg = f.result()
            except Exception as e:
                print(f"render failed for {p.name}: {e!r}", flush=True)
                return
            data = b"F" + struct.pack("<HI", p.id, t_ms) + jpg
            for q in list(self.peers(p)):
                if not q.local:
                    self.push(q, data)
            self.kick(p)
        fut.add_done_callback(done)              # asyncio futures call back on the event loop

    # ---- one connection
    async def handler(self, ws):
        p = None
        try:
            async for msg in ws:
                if isinstance(msg, str):
                    m = json.loads(msg)
                    t = m.get("t")
                    if t == "join" and p is None:
                        room = str(m.get("room", "lobby"))[:40] or "lobby"
                        name = str(m.get("name", "guest"))[:30] or "guest"
                        p = Person(ws, room, name)
                        if m.get("names"):
                            p.names = list(m["names"])
                        p.local = bool(m.get("local"))
                        self.rooms.setdefault(room, {})[p.id] = p
                        saved = self.saved.get((room, name.lower()))
                        await self.send_json(p, {"t": "welcome", "id": p.id, "can_reuse": saved is not None,
                                                 "fps": self.args.fps, "size": self.args.size,
                                                 "models": self.model_list(), "model": self.model_of(room)})
                        await self.roster(room)
                        await self.share_avatars(room)
                        print(f"join {name!r} room {room!r} (id {p.id}){' draws locally' if p.local else ''}", flush=True)
                    elif p is None:
                        continue
                    elif t == "reuse":
                        saved = self.saved.get((p.room, p.name.lower()))
                        if saved is not None:
                            p.av, p.state = saved, "ready"
                            await self.send_json(p, {"t": "enroll", "state": "ready", "msg": "using your earlier photo"})
                            await self.roster(p.room)
                            await self.share_avatars(p.room)
                    elif t == "status":
                        p.mic, p.cam = bool(m.get("mic", p.mic)), bool(m.get("cam", p.cam))
                        await self.roster(p.room)
                    elif t == "chat":
                        text = str(m.get("text", ""))[:500]
                        await asyncio.gather(*(self.send_json(q, {"t": "chat", "from": p.name, "text": text}) for q in self.peers(p)))
                    elif t == "ping":
                        await self.send_json(p, {"t": "pong", "c": m.get("c")})
                    elif t == "model" and m.get("name") in self.engine.refiners:
                        name = m["name"]                   # the server draws one version of each face: the choice is the room's
                        self.room_model[p.room] = name
                        msg2 = {"t": "model", "name": name, "label": MODELS[name][0], "by": p.name}
                        await asyncio.gather(*(self.send_json(q, msg2) for q in self.peers(p)))
                        print(f"room {p.room!r}: {p.name!r} switched the model to {name}", flush=True)
                    continue
                if p is None or not msg:
                    continue
                tag = msg[:1]
                if tag == b"M":
                    if len(msg) < 1 + 4 + 52 + 36:
                        continue
                    t_ms = struct.unpack_from("<I", msg, 1)[0]
                    raw = np.frombuffer(msg, np.uint8, 52, 5).astype(np.float32) / 255.0
                    rot = np.frombuffer(msg, "<f4", 9, 57).astype(np.float64).reshape(3, 3)
                    n = 4 + 52 + 36 + (2 if len(msg) >= 1 + 4 + 52 + 36 + 2 else 0)     # + the lip aperture (29 Dec), if sent
                    ap = aperture_from_u16(struct.unpack_from("<H", msg, 93)[0]) if n > 92 else float("nan")
                    from semface.tracker.convert import names_scores_to_arkit
                    blend = names_scores_to_arkit(p.names, raw) if getattr(p, "names", None) else raw
                    p.bytes_in += len(msg); p.frames_in += 1
                    if p.av is not None and p.cam:
                        relay = b"M" + struct.pack("<H", p.id) + msg[1:1 + n]
                        for q in list(self.peers(p)):
                            if q.local and p.id in q.has:
                                asyncio.ensure_future(self._safe_send(q, relay))    # 97 B: never dropped
                    p.motion = (blend, rot, t_ms, ap)
                    self.kick(p)
                elif tag == b"A":
                    if not p.mic:
                        continue
                    data = b"A" + struct.pack("<H", p.id) + msg[1:]
                    for q in list(self.peers(p)):
                        if q is not p:
                            asyncio.ensure_future(self._safe_send(q, data))
                elif tag == b"E":
                    n = struct.unpack_from("<I", msg, 1)[0]
                    meta = json.loads(msg[5:5 + n].decode() or "{}")
                    bgr = cv2.imdecode(np.frombuffer(msg[5 + n:], np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        await self.send_json(p, {"t": "enroll", "state": "error", "msg": "could not read the photo"})
                        continue
                    p.state = "enrolling"
                    await self.roster(p.room)
                    await self.send_json(p, {"t": "enroll", "state": "tracking",
                                             "msg": "building your 3D head (about a minute the first time)"})
                    try:
                        av = await asyncio.get_running_loop().run_in_executor(
                            self.pool, self.engine.enroll, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), meta.get("matrix"), self.model_of(p.room))
                    except Exception as e:
                        p.state = "lobby"
                        await self.send_json(p, {"t": "enroll", "state": "error", "msg": f"enrolment failed: {e}"})
                        await self.roster(p.room)
                        continue
                    p.av, p.state = av, "ready"
                    self.saved[(p.room, p.name.lower())] = av
                    for q in self.peers(p):
                        q.has.discard(p.id)               # a new photo: local viewers need the new package
                    await self.send_json(p, {"t": "enroll", "state": "ready", "msg": f"ready in {av.seconds:.0f} s"})
                    await self.roster(p.room)
                    await self.share_avatars(p.room)
                    print(f"enrolled {p.name!r} in {av.seconds:.1f}s (tracking {'cached' if av.cached else 'fresh'}, "
                          f"matrix {'transposed' if av.transpose else 'as sent'})", flush=True)
        finally:
            if p is not None:
                self.rooms.get(p.room, {}).pop(p.id, None)
                if not self.rooms.get(p.room):
                    self.rooms.pop(p.room, None)
                else:
                    await self.roster(p.room)
                print(f"left {p.name!r}", flush=True)

    async def _safe_send(self, q, data):
        try:
            await q.ws.send(data)
        except Exception:
            pass


def static(path, token):
    files = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
             "/face_landmarker.task": (MP_MODEL, "application/octet-stream")}
    if path not in files:
        return None
    f, ctype = files[path]
    body = Path(f).read_bytes() if isinstance(f, Path) else (HERE / f).read_bytes()
    return Response(200, "OK", Headers({"Content-Type": ctype, "Content-Length": str(len(body)),
                                        "Cache-Control": "no-store" if f == "index.html" else "max-age=86400"}), body)


async def main_async(args):
    srv = Server(args)
    print("loading the renderer and our models ...", flush=True)
    await srv.start_engine()
    token = args.token if args.token is not None else ("" if args.host in ("127.0.0.1", "localhost") else secrets.token_urlsafe(8))

    async def process_request(connection, request):
        path, _, query = request.path.partition("?")
        if token and f"k={token}" not in query and path != "/face_landmarker.task":
            return Response(403, "Forbidden", Headers({"Content-Type": "text/plain", "Content-Length": "11"}), b"need token\n")
        if path == "/ws":
            return None
        r = static(path, token)
        return r or Response(404, "Not Found", Headers({"Content-Type": "text/plain", "Content-Length": "10"}), b"not found\n")

    ctx = None
    if args.tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(Path(args.tls) / "cert.pem", Path(args.tls) / "key.pem")
    async with serve(srv.handler, args.host, args.port, process_request=process_request, ssl=ctx,
                     max_size=16 * 1024 * 1024, ping_interval=20, ping_timeout=120, compression=None):   # enrolment (~25 s of tracking) starved the 20 s default (27 Dec)
        scheme = "https" if ctx else "http"
        print("=" * 70)
        print(f"RealFT Call on {scheme}://{args.host}:{args.port}/" + (f"?k={token}" if token else ""))
        if not ctx and args.host not in ("127.0.0.1", "localhost"):
            print("browsers give the camera only to https or localhost pages: use an SSH tunnel or --tls")
        print(f"  tunnel: ssh -N -L {args.port}:127.0.0.1:{args.port} pasindu@<server>  ->  http://localhost:{args.port}/")
        print("=" * 70, flush=True)
        await asyncio.Future()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--model", default="r23a", choices=list(MODELS), help="model a room starts with (the page can switch)")
    ap.add_argument("--fps", type=float, default=25.0, help="most frames per second drawn per person")
    ap.add_argument("--size", type=int, default=384, help="side of the JPEG sent to viewers (render is 512)")
    ap.add_argument("--quality", type=int, default=82, help="JPEG quality of the rendered faces")
    ap.add_argument("--no-lipfix", action="store_true", help="draw the jaw exactly as mapped, without live lip retargeting")
    ap.add_argument("--tls", default=None, help="folder with cert.pem and key.pem: serve https (camera works on remote hosts)")
    ap.add_argument("--token", default=None, help="access key needed in the URL (?k=...); default: none on localhost, random otherwise")
    args = ap.parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
