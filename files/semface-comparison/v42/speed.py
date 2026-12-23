"""Rotate all v4.2 options and SemFace on the four original drives."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from benchmark import GAGAvatarRenderer, prepare_lite, prepare_semface, verified_paths


@torch.inference_mode()
def measure(folder, weights, renderer):
    drive, avatar, flame = prepare_semface(renderer, folder)
    arms = {name: prepare_lite(ck, drive, fast_context=name.endswith("_fast"))
            for name, ck in weights.items()}
    arms["semface"] = lambda i: renderer.render_flame_tensor(avatar, {k: v[i] for k, v in flame.items()})
    labels = list(arms)
    frames = np.flatnonzero(drive["face"]).tolist()
    timings = {label: [] for label in labels}
    errors = []
    for step, index in enumerate(frames[:20] + frames):
        offset = step % len(labels)
        outputs = {}
        for label in labels[offset:] + labels[:offset]:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            outputs[label] = arms[label](index)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if step >= 20:
                timings[label].append(elapsed)
        if step >= 20:
            errors.append((outputs["flow"].float() - outputs["flow_fast"].float()).abs().mean().item())
    if not np.isfinite(errors).all():
        raise ValueError("Invalid optimized output")
    print(folder.name, {k: round(1000 / np.mean(v), 2) for k, v in timings.items()}, flush=True)
    return {"ms": timings, "fast_rgb_mae": float(np.mean(errors))}


def main():
    paths = verified_paths(HERE / "checkpoints.sha256")
    weights = {key: torch.load(path, map_location="cpu", weights_only=False)
               for key, path in zip(("v28", "eyes", "flow"), paths[:3])}
    weights["flow_fast"] = weights["flow"]
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True, refiner_ckpt=paths[3],
        refiner_cuda_graph=True, track_cache=Path.home()/".cache/lightweight-model/gagavatar_track.pt")
    renderer.load()
    if renderer.student is None:
        raise ValueError("Missing refiner")
    clips = {path.parent.name: measure(path.parent, weights, renderer)
             for path in sorted((HERE.parent/"first-run").glob("*/motion.json"))}
    (HERE / "speed.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "clips": clips}))


if __name__ == "__main__":
    main()
