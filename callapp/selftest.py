# coding: utf-8
"""Headless check of the call server: one participant enrols with a frame of a video, sends the video's face motion
exactly as the browser does (MediaPipe face landmarker -> 52 blendshapes as bytes + the 3x3 rotation), and saves the
rendered frames it gets back, with timings.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl /mnt/pasindu_drive/semface/.venv-train/bin/python -I \\
        callapp/selftest.py my_video.mp4 --out /tmp/selftest.mp4
"""
import argparse
import asyncio
import json
import struct
import sys
import time
from pathlib import Path

sys.path[:0] = ["/home/pasindu/callapp_libs"]
import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402

MODEL = "/mnt/pasindu_drive/semface/weights/mediapipe/face_landmarker.task"


def landmarker():
    o = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL), running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return mp.tasks.vision.FaceLandmarker.create_from_options(o)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--url", default="ws://127.0.0.1:8790/ws")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--skip", type=int, default=0, help="start the MOTION this many frames in (the photo is still frame 0)")
    ap.add_argument("--out", default="/tmp/callapp_selftest.mp4")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    lm = landmarker()
    frames, res = [], []
    for i in range(a.skip + a.frames + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 40))
        if i == 0 or i > a.skip:
            frames.append(bgr); res.append(r)
    names = [c.category_name for c in res[0].face_blendshapes[0]]
    got, t_sent = [], {}
    async with connect(a.url, max_size=None) as ws:
        await ws.send(json.dumps({"t": "join", "name": "selftest", "room": "selftest", "names": names}))
        print(json.loads(await ws.recv()))
        jpg = cv2.imencode(".jpg", frames[0], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        meta = json.dumps({"matrix": np.asarray(res[0].facial_transformation_matrixes[0]).ravel().tolist()}).encode()
        await ws.send(b"E" + struct.pack("<I", len(meta)) + meta + jpg)
        t0 = time.time()
        while True:
            m = await ws.recv()
            if isinstance(m, str):
                m = json.loads(m)
                if m.get("t") == "enroll":
                    print(f"{time.time() - t0:6.1f}s enroll: {m}")
                    if m["state"] in ("ready", "error"):
                        break
        if m["state"] == "error":
            return

        async def reader():
            while True:
                m = await ws.recv()
                if isinstance(m, bytes) and m[:1] == b"F":
                    pid, t_ms = struct.unpack_from("<HI", m, 1)
                    got.append((time.time(), t_ms, cv2.imdecode(np.frombuffer(m[7:], np.uint8), cv2.IMREAD_COLOR), len(m)))
        task = asyncio.create_task(reader())
        start = time.time()
        sizes = []
        for i, r in enumerate(res[1:], 1):
            if not r.face_blendshapes:
                continue
            scores = np.clip(np.round(np.array([c.score for c in r.face_blendshapes[0]]) * 255), 0, 255).astype(np.uint8)
            M = np.asarray(r.facial_transformation_matrixes[0], np.float32)
            pkt = b"M" + struct.pack("<I", i * 40) + scores.tobytes() + M[:3, :3].astype("<f4").tobytes()
            sizes.append(len(pkt)); t_sent[i * 40] = time.time()
            await ws.send(pkt)
            await asyncio.sleep(max(0, start + i * 0.04 - time.time()))
        await asyncio.sleep(1.5)
        task.cancel()
    lat = [t - t_sent[t_ms] for t, t_ms, _, _ in got if t_ms in t_sent]
    dur = got[-1][0] - got[0][0] if len(got) > 1 else 1
    print(f"motion packet {sizes[0]} B -> {np.mean(sizes) * 25 * 8 / 1000:.1f} kbps at 25 fps")
    print(f"got {len(got)} frames for {len(sizes)} sent: {len(got) / dur:.1f} fps; "
          f"latency median {1000 * np.median(lat):.0f} ms, p95 {1000 * np.percentile(lat, 95):.0f} ms; "
          f"frame {np.mean([g[3] for g in got]) / 1000:.1f} KB")
    def sq(img):                                   # centre square, 384 px
        h, w_ = img.shape[:2]; k = min(h, w_)
        return cv2.resize(img[(h - k) // 2:(h + k) // 2, (w_ - k) // 2:(w_ + k) // 2], (384, 384))
    w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (768, 384))
    for (_, t_ms, img, _) in got:
        w.write(np.hstack([sq(frames[t_ms // 40]), sq(img)]))
    w.release()
    pick = [got[int(k)] for k in np.linspace(0, len(got) - 1, 6)]
    cv2.imwrite(a.out.replace(".mp4", "_strip.jpg"), np.vstack([np.hstack([sq(frames[t // 40]) for _, t, _, _ in pick]),
                                                                  np.hstack([sq(g) for _, _, g, _ in pick])]))
    print("saved", a.out)


asyncio.run(main())
