# coding: utf-8
"""Headless end-to-end check of laptop-side drawing.

Participant A enrols with frame 0 of a video and sends its face motion exactly as the browser does; A is a
server-drawn viewer, so it gets its own face back as JPEG from the call server. Participant B joins the same room
as a local-drawn viewer ("local": true) and bridges, as index.html does, between the call server and a running
local_renderer.py: avatar package and motion packets in, locally drawn faces out. The script then compares, frame by
frame for the same motion timestamp, the server's drawing with the local renderer's, and reports what B received
from the call server (bytes per frame once the avatar package is in).

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl /mnt/pasindu_drive/semface/.venv-train/bin/python -I \\
        callapp/localtest.py my_video.mp4 --url ws://127.0.0.1:8792/ws --local ws://127.0.0.1:8791 --out /tmp/lt.jpg
"""
import argparse
import asyncio
import json
import struct
import sys
import time

sys.path[:0] = [str(__import__("pathlib").Path(__file__).resolve().parent), "/home/pasindu/callapp_libs"]
import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from lipfix_live import aperture_mp, aperture_u16  # noqa: E402

MODEL = "/mnt/pasindu_drive/semface/weights/mediapipe/face_landmarker.task"


def landmarker():
    o = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL), running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return mp.tasks.vision.FaceLandmarker.create_from_options(o)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--url", default="ws://127.0.0.1:8792/ws")
    ap.add_argument("--local", default="ws://127.0.0.1:8791")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--out", default="/tmp/callapp_localtest.jpg")
    ap.add_argument("--model", default=None, help="switch both the room (server) and the local renderer to this model first")
    ap.add_argument("--no-aperture", action="store_true", help="send the old 93-byte packets (no lip aperture, so no lip fix)")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    lm = landmarker()
    frames, res = [], []
    for i in range(a.frames + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), int(i * 40))
        frames.append(bgr); res.append(r)
    names = [c.category_name for c in res[0].face_blendshapes[0]]
    server_f, local_f, t_sent = {}, {}, {}
    b_bytes = {"V": 0, "M": 0, "F": 0, "json": 0}
    b_count = {"V": 0, "M": 0}
    a_id = None
    ready = asyncio.Event()

    async with connect(a.url, max_size=None) as wa, connect(a.url, max_size=None) as wb, connect(a.local, max_size=None) as wl:
        # B: the local-drawn viewer, joined first
        await wb.send(json.dumps({"t": "join", "name": "viewer", "room": "localtest", "local": True}))
        print("B:", json.loads(await wb.recv()))
        print("local renderer:", json.loads(await wl.recv()))
        if a.model:
            await wl.send(json.dumps({"t": "model", "name": a.model}))
            print("local renderer:", json.loads(await wl.recv()))

        async def bridge_server_to_local():
            while True:
                m = await wb.recv()
                if isinstance(m, str):
                    b_bytes["json"] += len(m)
                    continue
                tag = m[:1].decode()
                if tag in ("V", "M"):
                    b_bytes[tag] += len(m); b_count[tag] += 1
                    await wl.send(m)
                elif tag == "F":
                    b_bytes["F"] += len(m)                     # must stay 0: B draws itself

        async def local_reader():
            while True:
                m = await wl.recv()
                if isinstance(m, str):
                    j = json.loads(m)
                    if j.get("state") != "stats":
                        print(f"local renderer: {j}")
                    else:
                        print(f"  local: {j['render_ms']} ms per face, {j['fps']} fps")
                    if j.get("state") == "ready":
                        ready.set()
                elif m[:1] == b"F":
                    pid, t_ms = struct.unpack_from("<HI", m, 1)
                    local_f[t_ms] = (time.time(), cv2.imdecode(np.frombuffer(m[7:], np.uint8), cv2.IMREAD_COLOR))

        tasks = [asyncio.create_task(bridge_server_to_local()), asyncio.create_task(local_reader())]

        # A: enrols and sends motion; a server-drawn viewer
        await wa.send(json.dumps({"t": "join", "name": "sender", "room": "localtest", "names": names}))
        w = json.loads(await wa.recv()); a_id = w["id"]; print("A:", w)
        if a.model:
            await wa.send(json.dumps({"t": "model", "name": a.model}))
        jpg = cv2.imencode(".jpg", frames[0], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        meta = json.dumps({"matrix": np.asarray(res[0].facial_transformation_matrixes[0]).ravel().tolist()}).encode()
        await wa.send(b"E" + struct.pack("<I", len(meta)) + meta + jpg)
        t0 = time.time()
        while True:
            m = await wa.recv()
            if isinstance(m, str) and json.loads(m).get("t") == "enroll":
                m = json.loads(m); print(f"{time.time() - t0:6.1f}s A enroll: {m}")
                if m["state"] in ("ready", "error"):
                    break
        if m["state"] == "error":
            return
        await asyncio.wait_for(ready.wait(), 300)

        async def a_reader():
            while True:
                m = await wa.recv()
                if isinstance(m, bytes) and m[:1] == b"F":
                    pid, t_ms = struct.unpack_from("<HI", m, 1)
                    if pid == a_id:
                        server_f[t_ms] = cv2.imdecode(np.frombuffer(m[7:], np.uint8), cv2.IMREAD_COLOR)
        tasks.append(asyncio.create_task(a_reader()))
        v_bytes = b_bytes["V"]; b_bytes["M"] = 0; b_count["M"] = 0
        start = time.time()
        sent = 0
        for i, r in enumerate(res[1:], 1):
            if not r.face_blendshapes:
                continue
            scores = np.clip(np.round(np.array([c.score for c in r.face_blendshapes[0]]) * 255), 0, 255).astype(np.uint8)
            M = np.asarray(r.facial_transformation_matrixes[0], np.float32)
            h, w = frames[i].shape[:2]
            lip = b"" if a.no_aperture else struct.pack("<H", aperture_u16(aperture_mp([(q.x, q.y, q.z) for q in r.face_landmarks[0]], w, h)))
            await wa.send(b"M" + struct.pack("<I", i * 40) + scores.tobytes() + M[:3, :3].astype("<f4").tobytes() + lip)
            t_sent[i * 40] = time.time(); sent += 1
            await asyncio.sleep(max(0, start + i * 0.04 - time.time()))
        await asyncio.sleep(2.0)
        dur = time.time() - start - 2.0
        for t in tasks:
            t.cancel()

    common = sorted(set(server_f) & set(local_f))
    if not common and local_f:            # the playout clock (fps fix) draws its own timestamps: pair each server frame
        lt = np.array(sorted(local_f))    # with the local frame nearest in sender time, within 5 ms
        for t in sorted(server_f):
            j = int(np.abs(lt - t).argmin())
            if abs(int(lt[j]) - t) <= 5:
                local_f[t] = local_f[int(lt[j])]; common.append(t)
    for t in common:                      # the server sends --size (384 by default), the local renderer draws 512
        if local_f[t][1].shape != server_f[t].shape:
            local_f[t] = (local_f[t][0], cv2.resize(local_f[t][1], server_f[t].shape[1::-1], interpolation=cv2.INTER_AREA))
    diffs = [np.abs(server_f[t].astype(np.float32) - local_f[t][1].astype(np.float32)) for t in common]
    mad = [float(d.mean()) for d in diffs]
    psnr = [float(10 * np.log10(255 ** 2 / max((d ** 2).mean(), 1e-9))) for d in diffs]
    lat = [local_f[t][0] - t_sent[t] for t in local_f if t in t_sent]
    print(f"\navatar package to B: {v_bytes / 1e6:.2f} MB, once")
    print(f"B received while streaming: {b_bytes['M'] / max(b_count['M'], 1):.0f} B per motion packet, "
          f"{b_bytes['M'] * 8 / dur / 1000:.1f} kbps; server-drawn frames to B: {b_bytes['F']} B")
    print(f"frames: sent {sent}, server drew {len(server_f)}, local drew {len(local_f)}, same timestamp {len(common)}")
    print(f"local vs server, same motion: mean abs diff {np.mean(mad):.2f} / 255 (max over frames {np.max(mad):.2f}), "
          f"PSNR median {np.median(psnr):.1f} dB")
    print(f"motion sent -> face drawn locally: median {1000 * np.median(lat):.0f} ms, p95 {1000 * np.percentile(lat, 95):.0f} ms")
    pick = [common[int(k)] for k in np.linspace(0, len(common) - 1, 5)]
    sq = lambda img: cv2.resize(img, (256, 256))
    cv2.imwrite(a.out, np.vstack([np.hstack([sq(server_f[t]) for t in pick]), np.hstack([sq(local_f[t][1]) for t in pick])]))
    print("saved", a.out, "(top: drawn by the call server, bottom: drawn by local_renderer.py)")
    # lip motion, end to end: MediaPipe lip opening on the drawn faces against the same measure on the real frames
    o = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
                                              running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1)
    img_lm = mp.tasks.vision.FaceLandmarker.create_from_options(o)

    def lip(bgr):
        q = img_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        return aperture_mp([(x.x, x.y, x.z) for x in q.face_landmarks[0]], bgr.shape[1], bgr.shape[0]) if q.face_landmarks else np.nan
    real, drawn = [], []
    for t in sorted(server_f):
        i = t // 40
        if i < len(res) and res[i].face_landmarks:
            h, w = frames[i].shape[:2]
            real.append(aperture_mp([(x.x, x.y, x.z) for x in res[i].face_landmarks[0]], w, h)); drawn.append(lip(server_f[t]))
    real, drawn = np.asarray(real), np.asarray(drawn)
    k = np.isfinite(real) & np.isfinite(drawn)
    if k.sum() > 10:
        print(f"lip opening, server-drawn face vs the real video ({k.sum()} frames): corr {np.corrcoef(real[k], drawn[k])[0, 1]:+.2f}, "
              f"amplitude {drawn[k].std() / real[k].std():.2f} (1.00 = opens as much as the real mouth)")


asyncio.run(main())
