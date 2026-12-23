"""How fast does a view refresh's gain fade as the viewing angle moves away from it?

refresh_oracle.py rebuilt the avatar from a real photo taken by the SAME camera that is
scored. Here the avatar built from camera R's neutral frame is rendered at OTHER cameras C
(5-50 degrees away, |yaw_C| >= 10) and scored against C's real frames, with the same
own-silhouette alignment score.py gives refresh renders. Nothing is written to disk but
scores (disk is full): one JSON line per (R, C) pair, resumable.

    files/multiview-bench/refresh_fade.jsonl   rows: bench, R, C, yaws, angle, frame, scores
    then: refresh_fade_report.py               joins with scores_refresh.json (GAGAvatar from
                                               the frontal photo, same frames) and bootstraps

    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I files/multiview-bench/refresh_fade.py ~/ava256/bench/*/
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
HERE = ROOT / "files/multiview-bench"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


mv = _load("mvrender", "render.py")
sc = _load("mvscore", "score.py")      # chin_line, fit; also puts ROOT on sys.path

import torch  # noqa: E402
import lpips  # noqa: E402
from PIL import Image  # noqa: E402
from lite.third_party.dists import DISTS  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.fast_refiner import load_student  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

AVA = Path.home() / "ava256"
OUT = HERE / "refresh_fade.jsonl"


def view_dir(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    return np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(view_dir(a["yaw"], a["pitch"]) @ view_dir(b["yaw"], b["pitch"]), -1, 1))))


def capture_dir(name):
    for d in (AVA / "data" / name, AVA / "data_test" / name):
        if d.is_dir():
            return d / "decoder"
    raise FileNotFoundError(name)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", type=Path, nargs="+")
    ap.add_argument("--min-ref-yaw", type=float, default=25.0)
    ap.add_argument("--min-yaw", type=float, default=10.0)
    ap.add_argument("--max-angle", type=float, default=50.0)
    ap.add_argument("--stride", type=int, default=2, help="score every n-th of the 40 frames")
    ap.add_argument("--min-iou", type=float, default=0.6)
    args = ap.parse_args()
    done = set()
    if OUT.is_file():
        for line in OUT.read_text().splitlines():
            r = json.loads(line); done.add((r["bench"], r["ref_cam"], r["cam"]))
    dev = torch.device("cuda:0")
    r = GAGAvatarRenderer(device="cuda:0", fp16=True,
                          track_cache=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    r.load()
    student = load_student(mv.REFINER, "cuda:0", half=True)
    mapping = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    dists, lp = DISTS().to(dev).eval(), lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255)[None].to(dev)
    for bench in args.benches:
        meta = json.loads((bench / "meta.json").read_text())
        cams = meta["cameras"]
        dec = capture_dir(meta["capture"])
        with np.load(bench / "drive.npz") as z:
            drive = dict(z)
        motion = mapping(drive["blend"], drive["pose"])
        exp = drive["expression_code"]
        idx = list(range(0, len(exp), args.stride))
        base = dict(expression=exp[idx, :100], jaw_pose=exp[idx, 100:103], eye_pose=exp[idx, 103:109])
        e, j, y = [torch.from_numpy(exp[idx][:, sl]).to(dev) for sl in (slice(100), slice(100, 103), slice(103, 109))]
        for rc, rcam in cams.items():
            if abs(rcam["yaw"]) < args.min_ref_yaw:
                continue
            targets = [(c, cc) for c, cc in cams.items() if c != rc and abs(cc["yaw"]) >= args.min_yaw
                       and angle(rcam, cc) <= args.max_angle and (bench.name, rc, c) not in done
                       and (bench / "renders" / c / "gagavatar.avi").is_file()]
            if not targets:
                continue
            with zipfile.ZipFile(dec / f"image/cam{rc}.zip") as z:
                ref = np.array(Image.open(io.BytesIO(z.read(f"cam{rc}/{meta['ref_frame']}.avif"))).convert("RGB"))
            try:
                tracked, _, _ = r.track(ref)
                avatar = r.build_from_tracked(tracked)
            except Exception as ex:
                print(f"{bench.name} ref {rc}: tracking failed ({type(ex).__name__})", flush=True)
                continue
            sparse, _ = mv.sparse_avatar(avatar, 50000)
            for c, cc in targets:
                gp = mv.view_poses(motion["global_pose"][idx], cc["yaw"], cc["pitch"], -1.0, 1.0)
                params = dict(base, global_pose=gp)
                rot = r._emoca_to_p3d(torch.from_numpy(gp).to(dev))[:, :3, :3].float()
                verts = r.flame(shape_params=avatar.state["shape"].expand(len(idx), -1),
                                pose_params=torch.cat((torch.zeros_like(j), j), 1),
                                expression_params=e, eye_pose_params=y).float()
                tr = avatar.state["base_transform"][:, :3, 3].float().expand(len(idx), -1)
                lms = mv.facial_landmarks(r.flame, verts, rot, tr, mv.FOCAL).cpu().numpy()
                rend = {}
                for name, av, st in (("gaga", avatar, None), ("sparse", sparse, student)):
                    r.student = st
                    rend[name] = [r.render_flame_tensor(av, {k: v[k2] for k, v in params.items()})
                                  .permute(1, 2, 0).mul(255).round().byte().cpu().numpy() for k2 in range(len(idx))]
                r.student = None
                rows = []
                for k2, i in enumerate(idx):
                    real = cv2.cvtColor(cv2.imread(str(bench / f"targets/{c}/{i:04d}.png")), cv2.COLOR_BGR2RGB)
                    mask = cv2.imread(str(bench / f"targets/{c}/{i:04d}_mask.png"), cv2.IMREAD_GRAYSCALE)
                    cut = sc.chin_line(lms[k2])
                    got = sc.fit((rend["gaga"][k2].max(axis=2) > 12).astype(np.uint8), (mask > 127).astype(np.uint8), cut)
                    row = {"bench": bench.name, "capture": meta["capture"], "ref_cam": rc, "cam": c,
                           "ref_yaw": rcam["yaw"], "yaw": cc["yaw"], "angle": angle(rcam, cc), "frame": i,
                           "iou": None if got is None else float(got[0])}
                    if got is not None and got[0] >= args.min_iou:
                        A = got[1]
                        tgt = cv2.warpAffine(real, A, (512, 512), flags=cv2.INTER_AREA)
                        m = cv2.warpAffine(mask, A, (512, 512), flags=cv2.INTER_LINEAR) > 127
                        m[int(cut):] = False
                        ys, xs = np.nonzero(m)
                        b = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                        crop = lambda a: cv2.resize(np.where(m[..., None], a, 0)[b[0]:b[1], b[2]:b[3]], (256, 256),
                                                    interpolation=cv2.INTER_AREA)
                        t = to_t(crop(tgt))
                        for name, seq in rend.items():
                            p = to_t(crop(seq[k2]))
                            row[f"fade_{name}"] = {"dists": float(dists(p, t)), "lpips": float(lp(p * 2 - 1, t * 2 - 1))}
                    rows.append(row)
                with OUT.open("a") as f:
                    f.write("".join(json.dumps(x) + "\n" for x in rows))
                ok = sum("fade_gaga" in x for x in rows)
                print(f"{bench.name} ref {rc} ({rcam['yaw']:+.0f}) -> {c} ({cc['yaw']:+.0f}), "
                      f"{angle(rcam, cc):.0f} deg: {ok}/{len(rows)} frames scored", flush=True)
            del avatar, sparse
            torch.cuda.empty_cache()
    print("FADE DONE", flush=True)


if __name__ == "__main__":
    main()
