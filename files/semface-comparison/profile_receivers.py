"""Three-way throughput with separate CUDA-event component profiling."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import GAGAvatarRenderer, prepare_lite, prepare_semface, verified_paths


@torch.inference_mode()
def sample(renderer, weights, folder, profile):
    drive, avatar, flame = prepare_semface(renderer, folder)
    events = {}
    arms = {}
    for label, checkpoint in weights.items():
        events[label] = {}
        arms[label] = prepare_lite(checkpoint, drive, events[label] if profile else None)
    events["semface"] = {}
    if profile:
        for name in ("flame_splat", "refiner"):
            events["semface"][name] = torch.cuda.Event(enable_timing=True)

    def semface(i):
        params = {k: v[i] for k, v in flame.items()}
        if not profile:
            return renderer.render_flame_tensor(avatar, params)
        raw = renderer.render_features(avatar, params)
        events["semface"]["flame_splat"].record()
        out = renderer.refine(raw).float().clamp(0, 1)[0]
        events["semface"]["refiner"].record()
        return out

    arms["semface"] = semface
    labels = list(arms)
    frames = np.flatnonzero(drive["face"]).tolist()
    if profile:
        frames = frames[::4]
    samples = {name: [] for name in labels}
    start = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for step, frame in enumerate(frames[:20] + frames):
            offset = step % 3
            for label in labels[offset:] + labels[:offset]:
                torch.cuda.synchronize()
                if profile:
                    start.record()
                t0 = time.perf_counter_ns()
                image = arms[label](frame)
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - t0) / 1e6
                if image.shape[-3:] != (3, 512, 512):
                    raise ValueError(image.shape)
                if step < 20:
                    continue
                if profile:
                    previous = start
                    row = {}
                    for key, event in events[label].items():
                        row[key] = previous.elapsed_time(event)
                        previous = event
                    samples[label].append(row)
                else:
                    samples[label].append(ms)
    return samples


def main():
    base, sem = verified_paths(HERE / "first-run/checkpoints.sha256")
    candidate, other = verified_paths(HERE / "v41/checkpoints.sha256")
    assert sem == other
    weights = {name: torch.load(path, map_location="cpu", weights_only=False)
               for name, path in (("v28", base), ("v41", candidate))}
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True, refiner_ckpt=sem,
        refiner_cuda_graph=True, track_cache=Path.home()/".cache/lightweight-model/gagavatar_track.pt")
    renderer.load()
    if renderer.student is None:
        raise RuntimeError("Missing student")
    output = {"gpu": torch.cuda.get_device_name(), "timings": {}, "profile": {}}
    for mode in ("timings", "profile"):
        for path in sorted((HERE / "first-run").glob("*/motion.json")):
            print(mode, path.parent.name, flush=True)
            output[mode][path.parent.name] = sample(renderer, weights, path.parent, mode == "profile")
    (HERE / "v41/profile.json").write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
