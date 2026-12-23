"""Render real-motion baselines and a controlled ±90° yaw sweep."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SEM = Path("/mnt/pasindu_drive/semface")
sys.path[:0] = [str(ROOT), str(SEM), str(SEM / "third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311")]
from lite.expression import facial_landmarks
from semface.code.arkit_to_flame import ArkitToFlame
from semface.render.gagavatar import FOCAL, N_FLAME_VERTS, GAGAvatarRenderer


def sparse_avatar(avatar, budget):
    """Keep every moving vertex and the strongest static splats in source order."""
    gs = avatar.state["gs"]
    opacity = gs["opacities"][0, N_FLAME_VERTS:, 0]
    count = min(budget - N_FLAME_VERTS, len(opacity))
    indices = (torch.topk(opacity, count).indices + N_FLAME_VERTS).sort().values
    indices = torch.cat((torch.arange(N_FLAME_VERTS, device=indices.device), indices))
    result = copy(avatar)
    result.state = dict(avatar.state, gs={k: v.index_select(1, indices) for k, v in gs.items()})
    return result, len(indices)


def sweep(renderer, avatar, drive, out):
    yaw = np.arange(-90, 91, 5, dtype=np.float32)
    anchor = int(str(drive["avatar"]).rsplit("#", 1)[1])
    expression = np.repeat(drive["expression_code"][anchor:anchor + 1], len(yaw), axis=0)
    angles = np.zeros((len(yaw), 3), np.float32)
    angles[:, 1] = np.deg2rad(yaw)
    device = renderer.device
    rot = renderer._emoca_to_p3d(torch.from_numpy(angles).to(device))[:, :3, :3].float()
    exp, jaw, eye = [torch.from_numpy(expression[:, sl]).to(device)
                     for sl in (slice(100), slice(100, 103), slice(103, 109))]
    vertices = renderer.flame(shape_params=avatar.state["shape"].expand(len(yaw), -1),
                              pose_params=torch.cat((torch.zeros_like(jaw), jaw), 1),
                              expression_params=exp, eye_pose_params=eye).float()
    translation = avatar.state["base_transform"][:, :3, 3].float().expand(len(yaw), -1)
    indices = json.loads(Path("/mnt/pasindu_drive/gaga_data/kp_indices.json").read_text())["indices"]
    keypoints = torch.einsum("bij,bkj->bki", rot, vertices[:, indices]) + translation[:, None]
    landmarks = facial_landmarks(renderer.flame, vertices, rot, translation, FOCAL)
    pose = np.zeros((len(yaw), 6), np.float32)
    pose[:, 0] = yaw
    np.savez_compressed(out / "sweep.npz", keypoints=keypoints.cpu().numpy(), rotation=rot.cpu().numpy(),
                        expression_code=expression, face_landmarks=landmarks.cpu().numpy(),
                        fps=np.float32(10), face=np.ones(len(yaw), bool), pose=pose,
                        **{k: drive[k] for k in ("kp_source", "rot_source", "ref_rgb", "avatar", "video")})
    return dict(expression=expression[:, :100], jaw_pose=expression[:, 100:103],
                eye_pose=expression[:, 103:109], global_pose=angles)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--refiner", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    drive_path, video, _ = [ROOT / l.split("  ", 1)[1] for l in args.manifest.read_text().splitlines()]
    with np.load(drive_path) as z:
        drive = dict(z)
    camera = cv2.VideoCapture(str(video))
    camera.set(cv2.CAP_PROP_POS_FRAMES, int(str(drive["avatar"]).rsplit("#", 1)[1]))
    ok, ref = camera.read()
    camera.release()
    if not ok:
        raise ValueError(f"Cannot read {video}")
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True,
        track_cache=Path.home()/".cache/lightweight-model/gagavatar_track.pt")
    renderer.load()
    tracked, _, _ = renderer.track(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB))
    avatar = renderer.build_from_tracked(tracked)
    sparse, count = sparse_avatar(avatar, 50000)
    orbit = sweep(renderer, avatar, drive, args.out)
    mapping = ArkitToFlame.load(SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    motion = mapping(drive["blend"], drive["pose"])
    exp = drive["expression_code"]
    motion.update(expression=exp[:, :100], jaw_pose=exp[:, 100:103], eye_pose=exp[:, 103:109])
    timings = {}

    def render(name, params, arm, fps):
        writer = cv2.VideoWriter(str(args.out / f"{name}.avi"), cv2.VideoWriter_fourcc(*"FFV1"), fps, (512,512))
        if not writer.isOpened():
            raise ValueError(f"Failed to open {name}")
        samples = []
        try:
            for i in range(len(params["expression"])):
                torch.cuda.synchronize()
                start = perf_counter()
                rgb = renderer.render_flame_tensor(arm, {k: v[i] for k, v in params.items()})
                torch.cuda.synchronize()
                samples.append(1000 * (perf_counter() - start))
                image = rgb.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        timings[name] = float(np.median(samples[5:]))
        print(name, timings[name], flush=True)

    for mode, params, fps in (("real", motion, float(drive["fps"])), ("sweep", orbit, 10.0)):
        render(mode + "-gagavatar", params, avatar, fps)
    from semface.render.fast_refiner import load_student
    renderer.student = load_student(args.refiner, renderer.device, half=True)
    renderer.cfg.refiner_cuda_graph = True
    for mode, params, fps in (("real", motion, float(drive["fps"])), ("sweep", orbit, 10.0)):
        render(mode + "-sparse", params, sparse, fps)
        if mode == "sweep":
            render(mode + "-semface", params, avatar, fps)
    (args.out / "render.json").write_text(json.dumps(dict(full=avatar.meta["n_gaussians"], sparse=count,
                                                          sequential_median_ms=timings), indent=2))


if __name__ == "__main__":
    main()
