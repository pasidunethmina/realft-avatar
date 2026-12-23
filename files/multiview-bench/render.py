"""Render every receiver at each Ava-256 camera's viewpoint, from one frontal reference.

Motion comes from the FRONTAL camera, where tracking is reliable (video_to_kp.py).
For a side camera at relative yaw/pitch (meta.json, measured in the head frame), the
tracked head rotation is pre-multiplied by that camera's rotation, so every model is
asked for exactly the view the real camera recorded at that instant:

    R_view = R_cam(yaw, pitch) @ R_head        (camera frame)

Writes, per camera:
    <bench>/renders/<cam>/gagavatar.avi    full GAGAvatar
    <bench>/renders/<cam>/semface.avi      GAGAvatar splat + SemFace student refiner
    <bench>/renders/<cam>/sparse.avi       50k-splat GAGAvatar + SemFace refiner
    <bench>/renders/<cam>/drive.npz        the same pose as student keypoints
                                           (render with tools/render_video3d.py)

The sign of the camera rotation is a convention between Ava-256's head frame and
FLAME's; --yaw-sign/--pitch-sign set it, and the first run is checked by eye.

    CUDA_VISIBLE_DEVICES=0 <semface venv>/python -I files/multiview-bench/render.py ~/ava256/bench/ADL311
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SEM = Path("/mnt/pasindu_drive/semface")
sys.path[:0] = [str(ROOT), str(ROOT / "files/profile-benchmark"), str(SEM),
                str(SEM / "third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311")]
from lite.expression import facial_landmarks
from semface.code.arkit_to_flame import ArkitToFlame
from semface.render.gagavatar import FOCAL, GAGAvatarRenderer, track_cache_key
from render import sparse_avatar   # files/profile-benchmark/render.py

REFINER = SEM / "weights/refiner/student_base.pt"


def rodrigues(v):
    return cv2.Rodrigues(np.asarray(v, np.float64).reshape(3, 1))[0]


def view_poses(global_pose, yaw_deg, pitch_deg, yaw_sign, pitch_sign):
    """Axis-angle head poses seen from a camera at (yaw, pitch) relative to the front."""
    Ry = rodrigues([0, np.deg2rad(yaw_sign * yaw_deg), 0])
    Rx = rodrigues([np.deg2rad(pitch_sign * pitch_deg), 0, 0])
    out = [cv2.Rodrigues(Rx @ Ry @ rodrigues(g))[0].ravel() for g in global_pose]
    return np.asarray(out, np.float32)


def calibration(ref_rgb, tracked):
    """Head-frame rotation C with R_flame = R_mediapipe @ C, from ONE photo of the person.

    MediaPipe and FLAME put "facing straight" at different angles, by an amount that depends on the
    face (2 to 13 degrees of pitch on the tuning people). GAGAvatar's own tracker already measures
    the photo's FLAME pose at enrolment, so the difference on that photo is the correction."""
    from semface.code.pose_utils import orthonormalize
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tracker = MediaPipeTracker(mode="image", smoothing=False)
    r = tracker.process(np.ascontiguousarray(ref_rgb), 0)
    tracker.close()
    if r.matrix is None:
        raise SystemExit("calibration: MediaPipe found no face in the reference photo")
    r_mp = orthonormalize(np.asarray(r.matrix, np.float64)[:3, :3])
    r_flame = orthonormalize(np.diag([-1., 1., -1.]) @ np.asarray(tracked["transform_matrix"], np.float64)[:3, :3].T)
    return r_mp.T @ r_flame


def apply_calibration(global_pose, C):
    return np.asarray([cv2.Rodrigues(rodrigues(g) @ C)[0].ravel() for g in global_pose], np.float32)


class Anchored(torch.nn.Module):
    """A refiner with two enrolment-time fixes (21 Dec 2026), no training:
    - nothing drawn more than 9 px outside the splat (the fine-tuned refiners glow there on ordinary video);
    - one RGB gain per person that gives its head GAGAvatar's colour, measured once at enrolment on three
      neutral poses rendered by both (no test frame, no real frame)."""

    def __init__(self, model, px=9):
        super().__init__()
        self.model, self.gain, self.px = model, None, px

    def forward(self, x):
        y = self.model(x)
        cov = torch.nn.functional.max_pool2d((x[:, :3].amax(1, keepdim=True) > 4 / 255).to(y.dtype), 2 * self.px + 1, 1, self.px)
        y = y * cov
        return y if self.gain is None else y * self.gain.to(y.dtype)


def anchored(model, renderer, full, arm, args):
    a = Anchored(model, args.anchor_px)
    gp = [view_poses(np.zeros((1, 3), np.float32), yaw, 0.0, args.yaw_sign, args.pitch_sign)[0] for yaw in (-20.0, 0.0, 20.0)]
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
    print("colour anchor gain RGB:", a.gain.flatten().cpu().numpy().round(3), flush=True)
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("--cams", default="", help="comma list; default all")
    ap.add_argument("--yaw-sign", type=float, default=-1.0)
    ap.add_argument("--pitch-sign", type=float, default=1.0)
    ap.add_argument("--head-pitch", type=float, default=0.0,
                    help="degrees added to the tracked head pitch, in the head frame (tilt-bias test, 19 Dec)")
    ap.add_argument("--calib", choices=("none", "photo"), default="none",
                    help="photo: per-person head-pose correction from the enrolment photo (calibration() below)")
    ap.add_argument("--models", default="gagavatar,semface,sparse")
    ap.add_argument("--anchor-px", type=int, default=9, help=":anchor arms draw nothing more than this many px outside the splat")
    ap.add_argument("--refiner", action="append", default=[], metavar="NAME=CKPT[:sparse]",
                    help="extra arm: a refiner checkpoint on the full (default) or the 50k sparse splat; repeatable")
    args = ap.parse_args()
    meta = json.loads((args.bench / "meta.json").read_text())
    with np.load(args.bench / "drive.npz") as z:
        drive = dict(z)
    cams = args.cams.split(",") if args.cams else list(meta["cameras"])
    models = [m for m in args.models.split(",") if m]
    extra = {}
    for spec in args.refiner:
        name, path = spec.split("=", 1)
        anchor = path.endswith(":anchor")
        path = path.removesuffix(":anchor")
        on_sparse = path.endswith(":sparse")
        extra[name] = (Path(path.removesuffix(":sparse")), on_sparse, anchor)
        models.append(name)

    # One tracking file per bench: the shared one was lost when two programs wrote it at once (21 Dec 2026).
    ref = cv2.cvtColor(cv2.imread(str(args.bench / "ref.png")), cv2.COLOR_BGR2RGB)
    own, shared, key = args.bench / "track.pt", Path.home() / ".cache/lightweight-model/gagavatar_track.pt", track_cache_key(ref)
    if not own.is_file() and shared.is_file():
        old = torch.load(shared, map_location="cpu", weights_only=False)
        if key in old:
            torch.save({key: old[key]}, own)
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=own)
    renderer.load()
    tracked, _, cached = renderer.track(ref)        # needs gradients when it is not cached
    print("tracking:", "cached" if cached else "fresh", flush=True)
    torch.inference_mode().__enter__()
    avatar = renderer.build_from_tracked(tracked)
    sparse, _ = sparse_avatar(avatar, 50000)

    mapping = ArkitToFlame.load(SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    motion = mapping(drive["blend"], drive["pose"])
    exp = drive["expression_code"]
    base = dict(expression=exp[:, :100], jaw_pose=exp[:, 100:103], eye_pose=exp[:, 103:109])
    indices = json.loads(Path("/mnt/pasindu_drive/gaga_data/kp_indices.json").read_text())["indices"]
    device = renderer.device
    n = len(exp)
    if args.calib == "photo":
        C = calibration(ref, tracked)
        print("photo calibration, degrees:", np.rad2deg(cv2.Rodrigues(C)[0].ravel()).round(1), flush=True)
        motion = dict(motion, global_pose=apply_calibration(motion["global_pose"], C))
    if args.head_pitch:
        Rx = rodrigues([np.deg2rad(args.head_pitch), 0, 0])
        motion = dict(motion, global_pose=np.asarray([cv2.Rodrigues(rodrigues(g) @ Rx)[0].ravel()
                                                      for g in motion["global_pose"]], np.float32))

    def write(path, frames):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (512, 512))
        for f in frames:
            w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        w.release()

    student = None
    loaded = {}

    def refiner_for(name):
        from semface.render.fast_refiner import load_student
        path = extra[name][0] if name in extra else REFINER
        key = (path, name in extra and extra[name][2])
        if key not in loaded:
            loaded[key] = load_student(path, device, half=True)
            if key[1]:
                loaded[key] = anchored(loaded[key], renderer, avatar, sparse if extra[name][1] else avatar, args)
        return loaded[key]

    for cam in cams:
        c = meta["cameras"][cam]
        out = args.bench / "renders" / cam
        out.mkdir(parents=True, exist_ok=True)
        gp = view_poses(motion["global_pose"], c["yaw"], c["pitch"], args.yaw_sign, args.pitch_sign)
        params = dict(base, global_pose=gp)

        # Student keypoints, posed exactly as the GAGAvatar arms (as profile-benchmark/render.py).
        rot = renderer._emoca_to_p3d(torch.from_numpy(gp).to(device))[:, :3, :3].float()
        e, j, y = [torch.from_numpy(exp[:, sl]).to(device) for sl in (slice(100), slice(100, 103), slice(103, 109))]
        verts = renderer.flame(shape_params=avatar.state["shape"].expand(n, -1),
                               pose_params=torch.cat((torch.zeros_like(j), j), 1),
                               expression_params=e, eye_pose_params=y).float()
        tr = avatar.state["base_transform"][:, :3, 3].float().expand(n, -1)
        kp = torch.einsum("bij,bkj->bki", rot, verts[:, indices]) + tr[:, None]
        lm = facial_landmarks(renderer.flame, verts, rot, tr, FOCAL)
        pose = drive["pose"].copy()
        pose[:, 0] += args.yaw_sign * c["yaw"]
        np.savez_compressed(out / "drive.npz", keypoints=kp.cpu().numpy(), rotation=rot.cpu().numpy(),
                            expression_code=exp, face_landmarks=lm.cpu().numpy(), fps=np.float32(25),
                            face=np.ones(n, bool), pose=pose,
                            **{k: drive[k] for k in ("kp_source", "rot_source", "ref_rgb", "avatar", "video")})

        for name in models:
            renderer.student = None if name == "gagavatar" else refiner_for(name)
            arm = sparse if name == "sparse" or (name in extra and extra[name][1]) else avatar
            frames = [renderer.render_flame_tensor(arm, {k: v[i] for k, v in params.items()})
                      .permute(1, 2, 0).mul(255).round().byte().cpu().numpy() for i in range(n)]
            write(out / f"{name}.avi", frames)
        print(f"{cam} yaw {c['yaw']:+6.1f} pitch {c['pitch']:+5.1f}: {', '.join(models)}", flush=True)


if __name__ == "__main__":
    main()
