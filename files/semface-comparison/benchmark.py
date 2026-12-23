"""Interleaved render latency on the same drives and weights as the quality run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SEM = Path("/mnt/pasindu_drive/semface")
sys.path[:0] = [str(ROOT), str(SEM), str(SEM / "third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311")]
from lite.expression import architecture_options
from lite.model3d import LiteRenderer3D
from semface.code.arkit_to_flame import ArkitToFlame
from semface.render.gagavatar import GAGAvatarRenderer


def verified_paths(manifest):
    paths = []
    for entry in manifest.read_text().splitlines():
        expected, name = entry.split("  ", 1)
        path = ROOT / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed since quality evaluation: {path}")
        paths.append(path)
    return paths


def prepare_lite(checkpoint, drive, marks=None, fast_context=False):
    config = checkpoint["args"]
    arch = architecture_options(config)
    if config["size"] != 512:
        raise ValueError("Comparison requires a native 512 model")
    model = LiteRenderer3D(preset=checkpoint["preset"], num_kp=config["num_kp"],
                           upscale=512 // config["ref_size"], flow_refine=config["flow_refine"],
                           max_shift_px=config["max_shift_px"], **arch).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    if fast_context:
        model.optimize_context()
    size = 512 if arch["native_reference_detail"] else config["ref_size"]
    ref = cv2.resize(drive["ref_rgb"], (size, size), interpolation=cv2.INTER_AREA)
    image = torch.from_numpy(ref).permute(2, 0, 1).float().div_(255)[None].cuda()
    if config.get("eyelid_kp") and drive["keypoints"].shape[1] == 37:
        from lite.eyelids import extend_sample
        drive = dict(drive, expression=drive["expression_code"])
        extend_sample(drive)
    mean, std = [torch.as_tensor(checkpoint[k], dtype=torch.float32) for k in ("kp_mean", "kp_std")]
    source = ((torch.from_numpy(drive["kp_source"]) - mean) / std).cuda()
    rotation = torch.from_numpy(drive["rot_source"]).cuda()
    one = torch.ones(1, device="cuda")
    call = model.prepare_call(image, source)
    inputs = {"kp": (torch.from_numpy(drive["keypoints"]) - mean) / std,
              "rot": torch.from_numpy(drive["rotation"])}
    if arch["direct_expression"] or arch["personal_basis"]:
        inputs["blend"] = torch.from_numpy(drive["blend"]).float()
    if arch["expression_film"]:
        inputs["expression"] = torch.from_numpy(drive["expression_code"])
    if arch["anatomical_heatmaps"]:
        inputs["landmarks"] = torch.from_numpy(drive["face_landmarks"])
    static = {k: value[:1].cuda() for k, value in inputs.items()}
    conditions = {k: value for k, value in static.items() if k not in ("kp", "rot")}

    def render():
        with torch.autocast("cuda", cache_enabled=False):
            return model(call["pyramid"], source, static["kp"], rotation, static["rot"],
                         one, one, ref=call, **conditions)

    if marks is not None:
        def mark(name):
            event = torch.cuda.Event(enable_timing=True, external=True)
            marks[name] = event
            def record(*args):
                event.record()
            return record

        model.generator.register_forward_pre_hook(mark("motion"))
        model.generator.face_refine.register_forward_hook(mark("context_64"))
        model.generator.up1.register_forward_hook(mark("decode_128"))
        model.generator.up2.register_forward_hook(mark("decode_256"))
        model.generator.refine.register_forward_hook(mark("detail_256"))
        model.generator.register_forward_hook(mark("rgb_512"))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            render()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = render()

    def replay(index):
        # Keep the captured model, source and reference buffers alive via render.
        for name, value in static.items():
            value.copy_(inputs[name][index:index+1], non_blocking=True)
        graph.replay()
        return output[0] if isinstance(output, tuple) else output

    replay.keep_alive = render
    return replay


def prepare_semface(renderer, folder):
    drive_path, source, _ = verified_paths(folder / "inputs.sha256")
    with np.load(drive_path) as z:
        drive = dict(z)
    camera = cv2.VideoCapture(str(source))
    camera.set(cv2.CAP_PROP_POS_FRAMES, int(str(drive["avatar"]).rsplit("#", 1)[1]))
    ok, reference = camera.read()
    camera.release()
    if not ok:
        raise ValueError(f"Missing reference for {folder}")
    tracked, _, _ = renderer.track(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB))
    avatar = renderer.build_from_tracked(tracked)
    mapping = ArkitToFlame.load(SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    flame = mapping(drive["blend"], drive["pose"])
    codes = drive["expression_code"]
    flame.update(expression=codes[:, :100], jaw_pose=codes[:, 100:103], eye_pose=codes[:, 103:109])

    return drive, avatar, flame


def measure(renderer, checkpoint, folder):
    drive, avatar, flame = prepare_semface(renderer, folder)

    def semface(index):
        return renderer.render_flame_tensor(avatar, {k: v[index] for k, v in flame.items()})

    with torch.inference_mode():
        arms = [("lightweight", prepare_lite(checkpoint, drive)), ("semface", semface)]
        frames = np.flatnonzero(drive["face"]).tolist()
        if len(frames) < 20:
            raise ValueError("Expected at least 20 tracked frames")
        times = {label: [] for label, _ in arms}
        for step, index in enumerate(frames[:20] + frames):
            for label, render in (arms if step % 2 == 0 else reversed(arms)):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                output = render(index)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if output.shape[-3:] != (3, 512, 512):
                    raise ValueError(output.shape)
                if step >= 20:
                    times[label].append(elapsed)
    print(folder.name, {key: np.percentile(values, [50, 95]).round(3).tolist()
                        for key, values in times.items()}, flush=True)
    return {"frames": frames, "ms": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    lite_path, sem_path = verified_paths(root / "checkpoints.sha256")
    checkpoint = torch.load(lite_path, map_location="cpu", weights_only=False)
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True, refiner_ckpt=sem_path,
        refiner_cuda_graph=True, track_cache=Path.home()/".cache/lightweight-model/gagavatar_track.pt")
    renderer.load()
    if renderer.student is None:
        raise RuntimeError("Missing SemFace refiner")
    clips = {}
    for path in sorted(root.glob("*/motion.json")):
        clips[path.parent.name] = measure(renderer, checkpoint, path.parent)
    if not clips:
        parser.error("No completed clip evaluations")
    data = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "warmup": 20, "clips": clips}
    temp = root / "timings.json.tmp"
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(root / "timings.json")


if __name__ == "__main__":
    main()
