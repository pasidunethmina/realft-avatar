"""Upper bound for a "view refresh": rebuild the avatar from a real photo of the SAME view.

For every side camera (|yaw| >= --min-yaw) of a benchmark person, the reference is the
neutral frame from that camera (the frame ref.png was taken from, at the frontal camera).
It is a different instant from the 40 scored speaking frames, so nothing of the targets
leaks in. The avatar is then driven exactly as in render.py and written next to the
other renders, so score.py scores it with the same alignment and masks:

    renders/<cam>/refresh_gaga.avi     GAGAvatar (full splat + StyleUNet), side-view reference
    renders/<cam>/refresh_sparse.avi   50k splat + SemFace's refiner, side-view reference
    renders/<cam>/refresh_lm.npy       the refresh avatar's projected landmarks (its framing
                                       differs, so score.py fits these renders on their own)

This is the best case for sending one real image of a new viewing angle during a call.

    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/refresh_oracle.py ~/ava256/bench/*/
"""
import argparse
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("mvrender", ROOT / "files/multiview-bench/render.py")
mv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mv)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.fast_refiner import load_student  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

AVA = Path.home() / "ava256"


def capture_dir(name):
    for d in (AVA / "data" / name, AVA / "data_test" / name):
        if d.is_dir():
            return d / "decoder"
    raise FileNotFoundError(name)


def write(path, frames):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (512, 512))
    for f in frames:
        w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    w.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", type=Path, nargs="+")
    ap.add_argument("--min-yaw", type=float, default=25.0)
    args = ap.parse_args()
    r = GAGAvatarRenderer(device="cuda:0", fp16=True,
                          track_cache=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    r.load()
    student = load_student(mv.REFINER, "cuda:0", half=True)
    mapping = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    log = []
    for bench in args.benches:
        meta = json.loads((bench / "meta.json").read_text())
        dec = capture_dir(meta["capture"])
        with np.load(bench / "drive.npz") as z:
            drive = dict(z)
        motion = mapping(drive["blend"], drive["pose"])
        exp = drive["expression_code"]
        base = dict(expression=exp[:, :100], jaw_pose=exp[:, 100:103], eye_pose=exp[:, 103:109])
        for cam, c in meta["cameras"].items():
            out = bench / "renders" / cam
            have = (out / "refresh_sparse.avi").is_file()
            if abs(c["yaw"]) < args.min_yaw or (have and (out / "refresh_lm.npy").is_file()):
                continue
            with zipfile.ZipFile(dec / f"image/cam{cam}.zip") as z:
                ref = np.array(Image.open(io.BytesIO(z.read(f"cam{cam}/{meta['ref_frame']}.avif"))).convert("RGB"))
            try:
                tracked, _, _ = r.track(ref)
                avatar = r.build_from_tracked(tracked)
            except Exception as e:        # the tracker may fail on a profile
                print(f"{bench.name} {cam} yaw {c['yaw']:+.0f}: tracking failed ({type(e).__name__}: {e})", flush=True)
                log.append({"bench": bench.name, "cam": cam, "yaw": c["yaw"], "ok": False})
                continue
            sparse, _ = mv.sparse_avatar(avatar, 50000)
            gp = mv.view_poses(motion["global_pose"], c["yaw"], c["pitch"], -1.0, 1.0)
            params = dict(base, global_pose=gp)
            # landmarks under the refresh avatar's own camera (as render.py does for the main one)
            n, dev = len(exp), r.device
            rot = r._emoca_to_p3d(torch.from_numpy(gp).to(dev))[:, :3, :3].float()
            e, j, y = [torch.from_numpy(exp[:, sl]).to(dev) for sl in (slice(100), slice(100, 103), slice(103, 109))]
            with torch.no_grad():
                verts = r.flame(shape_params=avatar.state["shape"].expand(n, -1),
                                pose_params=torch.cat((torch.zeros_like(j), j), 1),
                                expression_params=e, eye_pose_params=y).float()
                tr = avatar.state["base_transform"][:, :3, 3].float().expand(n, -1)
                lm = mv.facial_landmarks(r.flame, verts, rot, tr, mv.FOCAL)
            np.save(out / "refresh_lm.npy", lm.cpu().numpy())
            if have:
                print(f"{bench.name} {cam}: landmarks added", flush=True)
                continue
            for name, av, st in (("refresh_gaga", avatar, None), ("refresh_sparse", sparse, student)):
                r.student = st
                frames = [r.render_flame_tensor(av, {k: v[i] for k, v in params.items()})
                          .permute(1, 2, 0).mul(255).round().byte().cpu().numpy() for i in range(len(exp))]
                write(out / f"{name}.avi", frames)
            r.student = None
            log.append({"bench": bench.name, "cam": cam, "yaw": c["yaw"], "ok": True})
            print(f"{bench.name} {cam} yaw {c['yaw']:+.0f}: done", flush=True)
            del avatar, sparse
            torch.cuda.empty_cache()
    (ROOT / "files/multiview-bench/refresh_oracle_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
