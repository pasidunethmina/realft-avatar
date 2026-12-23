"""View refresh by FUSION: one avatar from the frontal photo plus k refresh photos, no switching.

GAGAvatar's Gaussians come in two kinds: 5,023 anchored to FLAME vertices (moved every frame)
and static "plane" Gaussians, which sit in the same canonical head frame for every photo of a
person (checked 17 Dec: a side photo's static Gaussians render in place inside the frontal
avatar, no double image). So a refreshed avatar is built by fusion, per viewing angle:

    weights   w_s = softmax(-a_s / tau) over sources s (frontal + refreshes), a_s = angle between
              the view and the photo's camera; the frontal photo's angle is reduced by
              --front-bias (refreshes only help beyond ~40 degrees: RESULTS.md, "how fast the
              gain fades"); sources under 2% weight are dropped
    anchored  per-vertex weighted mean of the sources' anchored Gaussians (colour features,
              opacity, scale; rotation re-normalised)
    static    the union of the sources' static Gaussians, opacity x w_s, then the top
              (budget - 5,023) by weighted opacity: the same 50k budget, so the same speed
              as the light receiver without refresh

Shape, camera and FLAME come from the frontal avatar, so the framing never jumps and the
benchmark's own alignment (fitted on GAGAvatar from the frontal photo) applies: score.py
scores renders/<cam>/fused_sparse.avi like any other arm.

Refresh photos: the neutral frame of the camera nearest each --angles target (within 15 deg),
as refresh_oracle.py uses for its oracle. The light receiver's refiner (--refiner) decodes.

    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/fused_render.py ~/ava256/bench/*/
"""
import argparse
import importlib.util
import io
import json
import zipfile
from copy import copy
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("mvrender", ROOT / "files/multiview-bench/render.py")
mv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mv)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.fast_refiner import load_student  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

AVA = Path.home() / "ava256"
N = 5023


def vdir(y, p):
    y, p = np.radians(y), np.radians(p)
    return np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(vdir(*a) @ vdir(*b), -1, 1))))


def capture_dir(name):
    for d in (AVA / "data" / name, AVA / "data_test" / name):
        if d.is_dir():
            return d / "decoder"
    raise FileNotFoundError(name)


def source_weights(view, dirs, tau, front_bias):
    a = np.array([ang(view, d) for d in dirs])
    a[0] -= front_bias
    w = np.exp(-(a - a.min()) / tau)
    w /= w.sum()
    w[w < 0.02] = 0
    return w / w.sum()


def fuse(avatars, w, budget):
    """avatars[0] is the frontal one (its shape and camera are kept)."""
    keep = [i for i in range(len(avatars)) if w[i] > 0]
    gss = [avatars[i].state["gs"] for i in keep]
    ww = torch.tensor([w[i] for i in keep], device=gss[0]["xyz"].device, dtype=torch.float32)
    g = {}
    for k in gss[0]:
        anch = sum(wi * gs[k][:, :N].float() for wi, gs in zip(ww, gss)).to(gss[0][k].dtype)
        g[k] = (anch, [gs[k][:, N:] for gs in gss])
    g["rotations"] = (F.normalize(g["rotations"][0].float(), dim=-1).to(g["rotations"][0].dtype), g["rotations"][1])
    g["xyz"] = (gss[0]["xyz"][:, :N], g["xyz"][1])
    op = torch.cat([o * wi for o, wi in zip(g["opacities"][1], ww)], 1)
    idx = torch.topk(op[0, :, 0], min(budget - N, op.shape[1])).indices.sort().values
    out = {}
    for k, (anch, stat) in g.items():
        s = torch.cat(stat, 1)
        if k == "opacities":
            s = op.to(s.dtype)
        out[k] = torch.cat([anch, s.index_select(1, idx)], 1).contiguous()
    fused = copy(avatars[0])
    fused.state = {k: v for k, v in avatars[0].state.items() if k not in ("xyz_buf", "_last_gs", "_last_cam")}
    fused.state.update(gs=out, upper=None, last=None)
    return fused


@torch.no_grad()        # not inference_mode: the tracker must be able to re-enable grad
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", type=Path, nargs="+")
    ap.add_argument("--angles", default="-55,55", help="refresh target yaws")
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--front-bias", type=float, default=15.0)
    ap.add_argument("--budget", type=int, default=50000)
    ap.add_argument("--refiner", type=Path, default=mv.REFINER)
    ap.add_argument("--name", default="fused_sparse")
    args = ap.parse_args()
    r = GAGAvatarRenderer(device="cuda:0", fp16=True,
                          track_cache=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    r.load()
    # "--refiner gagavatar" keeps GAGAvatar's own StyleUNet: the same-photos baseline (use a huge --budget for its full splat)
    r.student = None if str(args.refiner) == "gagavatar" else load_student(args.refiner, "cuda:0", half=True)
    mapping = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    log = {"args": {k: str(v) for k, v in vars(args).items()}, "people": {}}
    for bench in args.benches:
        meta = json.loads((bench / "meta.json").read_text())
        cams = meta["cameras"]
        dec = capture_dir(meta["capture"])
        ref = cv2.cvtColor(cv2.imread(str(bench / "ref.png")), cv2.COLOR_BGR2RGB)
        with torch.enable_grad():
            tracked, _, _ = r.track(ref)
        avatars, dirs, used = [r.build_from_tracked(tracked)], [(0.0, 0.0)], []
        for t in (float(x) for x in args.angles.split(",")):
            for c in sorted(cams, key=lambda c: abs(cams[c]["yaw"] - t)):
                if abs(cams[c]["yaw"] - t) >= 15:
                    break
                with zipfile.ZipFile(dec / f"image/cam{c}.zip") as z:
                    img = np.array(Image.open(io.BytesIO(z.read(f"cam{c}/{meta['ref_frame']}.avif"))).convert("RGB"))
                try:
                    with torch.enable_grad():      # main() runs under no_grad; the tracker optimises (uncached photos)
                        tr, _, _ = r.track(img)    # (cached photos skip this, which hid the bug on the test set)
                except ValueError:                 # GAGAvatar_track found no face: try the next-nearest camera.
                    continue                       # Anything else (e.g. out of GPU memory) must stop the run:
                                                   # a bare `except Exception` here silently dropped every
                                                   # refresh in the 18 Dec tuning run.
                avatars.append(r.build_from_tracked(tr))
                dirs.append((cams[c]["yaw"], cams[c]["pitch"]))
                used.append({"cam": c, "yaw": cams[c]["yaw"]})
                break
        o = avatars[0].state["gs"]["opacities"]
        assert float(o.min()) >= 0 and float(o.max()) <= 1, "opacities are not activated values"
        with np.load(bench / "drive.npz") as z:
            drive = dict(z)
        motion = mapping(drive["blend"], drive["pose"])
        exp = drive["expression_code"]
        base = dict(expression=exp[:, :100], jaw_pose=exp[:, 100:103], eye_pose=exp[:, 103:109])
        log["people"][bench.name] = {"refreshes": used, "views": {}}
        if len(used) < len(args.angles.split(",")):
            print(f"WARNING {bench.name}: only {len(used)} refresh photos used", flush=True)
        for cam, c in cams.items():
            out = bench / "renders" / cam
            if not (out / "gagavatar.avi").is_file():
                continue
            w = source_weights((c["yaw"], c["pitch"]), dirs, args.tau, args.front_bias)
            fused = fuse(avatars, w, args.budget)
            gp = mv.view_poses(motion["global_pose"], c["yaw"], c["pitch"], -1.0, 1.0)
            params = dict(base, global_pose=gp)
            frames = [r.render_flame_tensor(fused, {k: v[i] for k, v in params.items()})
                      .permute(1, 2, 0).mul(255).round().byte().cpu().numpy() for i in range(len(exp))]
            wr = cv2.VideoWriter(str(out / f"{args.name}.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (512, 512))
            for f in frames:
                wr.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            wr.release()
            log["people"][bench.name]["views"][cam] = {"yaw": c["yaw"], "w": [round(float(x), 3) for x in w]}
            print(f"{bench.name} {cam} yaw {c['yaw']:+.0f}: weights {np.round(w, 2).tolist()}", flush=True)
            del fused
        del avatars
        torch.cuda.empty_cache()
    (ROOT / f"files/multiview-bench/{args.name}_log.json").write_text(json.dumps(log, indent=1))
    print("FUSED DONE", flush=True)


if __name__ == "__main__":
    main()
