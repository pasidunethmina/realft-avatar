"""Replay a stage-1 drive through GAGAvatar or SemFace's distilled refiner."""
import argparse
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.code.arkit_to_flame import ArkitToFlame
from semface.render.gagavatar import GAGAvatarRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--refiner-checkpoint", type=Path)
    parser.add_argument("--refiner-cuda-graph", action="store_true")
    parser.add_argument("--codec", choices=("mp4v", "FFV1"), default="mp4v")
    args = parser.parse_args()
    z = np.load(args.drive)
    match = re.search(r"#(\d+)$", str(z["avatar"]))
    if not match:
        parser.error("drive must name a reference frame from the source video")
    camera = cv2.VideoCapture(args.source)
    camera.set(cv2.CAP_PROP_POS_FRAMES, int(match.group(1)))
    ok, ref = camera.read()
    camera.release()
    if not ok:
        parser.error("cannot read the reference frame")
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True,
        refiner_ckpt=args.refiner_checkpoint, refiner_cuda_graph=args.refiner_cuda_graph,
        track_cache=Path.home()/".cache/lightweight-model/gagavatar_track.pt")
    renderer.load()
    tracked, _, _ = renderer.track(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB))
    avatar = renderer.build_from_tracked(tracked)
    mapping = ArkitToFlame.load(Path("/mnt/pasindu_drive/semface/weights/arkit_to_flame/gagavatar_synth_v3d.npz"))
    flame = mapping(z["blend"], z["pose"])
    expression = z["expression_code"]
    flame.update(expression=expression[:, :100], jaw_pose=expression[:, 100:103],
                 eye_pose=expression[:, 103:109])
    if args.refiner_checkpoint and renderer.student is None:
        raise RuntimeError("SemFace refiner failed to load")
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*args.codec), float(z["fps"]), (512,512))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {args.out}")
    durations = []
    torch = renderer.torch
    try:
        for i in range(len(expression)):
            torch.cuda.synchronize(renderer.device)
            start = time.perf_counter()
            image = renderer.render_flame_tensor(avatar, {k:v[i] for k,v in flame.items()})
            torch.cuda.synchronize(renderer.device)
            durations.append(1000 * (time.perf_counter() - start))
            image = image.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    steady = durations[10:] or durations
    print(f"renderer {len(steady)} frames: median {np.median(steady):.2f} ms, "
          f"P95 {np.percentile(steady, 95):.2f} ms")


if __name__ == "__main__":
    main()
