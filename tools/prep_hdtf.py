# coding: utf-8
"""Real-frame training pairs from HDTF (TRAIN and VAL speakers of files/hdtf-bench/split.json only), in
tools/prep_realft.py's layout, so tools/train_realft.py reads them unchanged:

    <out>/<speaker>/ref.png, drive.npz, calib.npy, samples.json, t/<key>{.jpg,_m.png,_g.jpg}

One camera. The reference is the most frontal frame in the clip's first 10 s; --frames frames spread over the
rest of the clip are tracked (tools/video_to_kp.py --track-ref ref.png, as the studio prep), rendered by
GAGAvatar at the tracked pose (photo calibration), and the real frame is aligned to that render exactly as in
prep_realft.py (silhouette fit above the chin line, then photometric ECC). The head mask comes from MediaPipe's
multiclass selfie segmenter (hair + skin), since HDTF has no segmentation.

Extra "teacher-only" samples: GAGAvatar's render of the same frame turned by --side-yaws degrees; no real frame
exists there, so train_realft.py uses only the GAGAvatar term for them (keeps turned heads anchored).

    CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python tools/prep_hdtf.py ~/hdtf_realft --lane 0/3
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HB = ROOT / "files/hdtf-bench"
sys.path.insert(0, str(HB))
spec = importlib.util.spec_from_file_location("prep_realft", ROOT / "tools/prep_realft.py")
pr = importlib.util.module_from_spec(spec); spec.loader.exec_module(pr)
mv, sc = pr.mv, pr.sc
from hdtf_common import choose_ref, square_crop  # noqa: E402

import torch  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

SEG_MODEL = Path.home() / ".cache/lightweight-model/selfie_multiclass_256x256.tflite"


def head_mask(seg, rgb):
    small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    m = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))).confidence_masks
    m = [x.numpy_view().reshape(512, 512) for x in m]
    head = ((m[1] + m[2] + m[3]) > 0.5).astype(np.uint8)          # hair, body skin, face skin
    return cv2.resize(head, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)


@torch.inference_mode()
def build(sp, src, d, args, r, mapping, seg):
    (d / "t").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(src); n_all, fps = int(cap.get(7)), cap.get(5) or 25.0; cap.release()
    # HDTF clips run for minutes: reference from the first 10 s, targets after it. VFHQ clips last 5-15 s (--ref-frac):
    # reference from the clip's first part, targets over the whole clip except next to the reference
    ref_s = args.ref_frac * n_all / fps if args.ref_frac else 10.0
    got_ref = choose_ref(src, seconds=ref_s)
    if got_ref is None:
        print(f"{sp}: no face in the first 10 s, skipped", flush=True); return
    ri, ref_full, cx, cy, fh = got_ref
    cap = cv2.VideoCapture(src); n_all, fps = int(cap.get(7)), cap.get(5)
    x0, y0, side = square_crop(*ref_full.shape[:2], cx, cy, fh)
    crop = lambda a: a[y0:y0 + side, x0:x0 + side]
    ref = crop(ref_full)
    first = 0 if args.ref_frac else int(10 * fps)
    pick = np.linspace(first, n_all - 2, args.frames).round().astype(int).tolist()
    if args.ref_frac:
        pick = [i for i in pick if abs(i - ri) > 3]
    frames = []
    for i in pick:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        frames.append(crop(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) if ok else None)
    cap.release()
    keep = [k for k, f in enumerate(frames) if f is not None]
    pick, frames = [pick[k] for k in keep], [frames[k] for k in keep]
    cv2.imwrite(str(d / "ref.png"), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
    tmp = d / "frames.avi"
    w = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (side, side))
    for f in frames:
        w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    w.release()
    res = subprocess.run([pr.SF, str(ROOT / "tools/video_to_kp.py"), "--video", str(tmp), "--track-ref", str(d / "ref.png"),
                          "--out", str(d / "drive.npz"), "--no-smooth",
                          # this lane's own cache (27 Dec): the shared default is 2.3 GB, loaded and saved whole under
                          # one lock, which ran 5 lanes one at a time (6 min per clip); it also gives the track() below
                          # a cache hit on the same reference image
                          "--track-cache", str(args.out / f".track_{args.lane.split('/')[0]}.pt")],
                         cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True)
    if res.returncode:                                     # say why (27 Dec: 156 clips failed silently on CUDA OOM)
        tail = [x for x in res.stderr.strip().splitlines() if x.strip()][-1:] or ["no stderr"]
        raise RuntimeError(f"video_to_kp exit {res.returncode}: {tail[0][:300]}")
    tmp.unlink()
    with np.load(d / "drive.npz") as z:
        drive = dict(z)
    with torch.inference_mode(False), torch.enable_grad():     # tracking needs gradients when not cached
        tracked, _, _ = r.track(ref)
    avatar = r.build_from_tracked(tracked)
    motion = mapping(drive["blend"], drive["pose"])
    C = mv.calibration(ref, tracked)
    np.save(d / "calib.npy", C)
    motion = dict(motion, global_pose=mv.apply_calibration(motion["global_pose"], C))
    exp = drive["expression_code"]
    n, dev = len(exp), r.device
    e, j, y = [torch.from_numpy(exp[:, sl]).to(dev) for sl in (slice(100), slice(100, 103), slice(103, 109))]
    verts = r.flame(shape_params=avatar.state["shape"].expand(n, -1),
                    pose_params=torch.cat((torch.zeros_like(j), j), 1), expression_params=e, eye_pose_params=y).float()
    tr = avatar.state["base_transform"][:, :3, 3].float().expand(n, -1)
    gp = mv.view_poses(motion["global_pose"], 0.0, 0.0, -1.0, 1.0)
    rot = r._emoca_to_p3d(torch.from_numpy(gp).to(dev))[:, :3, :3].float()
    lms = mv.facial_landmarks(r.flame, verts, rot, tr, mv.FOCAL).cpu().numpy()
    samples, real_ok = [], 0
    params = lambda i, g: dict(expression=exp[i, :100], jaw_pose=exp[i, 100:103], eye_pose=exp[i, 103:109], global_pose=g[i])
    side_gp = {yw: mv.view_poses(motion["global_pose"], yw, 0.0, -1.0, 1.0) for yw in args.side_yaws}
    jpg = lambda p, a: cv2.imwrite(str(p), cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    for i in range(n):
        g = r.render_flame_tensor(avatar, params(i, gp)).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        real = frames[i]
        mask = head_mask(seg, real)
        cut = sc.chin_line(lms[i])
        fit = sc.fit((g.max(axis=2) > 12).astype(np.uint8), mask, cut)
        if fit is not None and fit[0] >= args.min_iou:
            A, ecc = pr.refine_ecc(real, g, fit[1], cut)
            tgt = cv2.warpAffine(real, A, (512, 512), flags=cv2.INTER_AREA)
            m = cv2.warpAffine(mask * 255, A, (512, 512), flags=cv2.INTER_LINEAR) > 127
            m[int(cut):] = False
            ys, xs = np.nonzero(m)
            if len(ys) >= 500:
                b0, b1, a0, a1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                cr = lambda a: cv2.resize(a[b0:b1, a0:a1], (256, 256), interpolation=cv2.INTER_AREA)
                key = f"{i:03d}_v"
                jpg(d / "t" / f"{key}.jpg", cr(np.where(m[..., None], tgt, 0)))
                cv2.imwrite(str(d / "t" / f"{key}_m.png"), cr(m.astype(np.uint8) * 255))
                jpg(d / "t" / f"{key}_g.jpg", g)
                samples.append({"key": key, "frame": i, "cam": "v", "yaw": 0.0, "pitch": 0.0, "head_pose": np.asarray(drive["pose"][i][:3], float).round(4).tolist(),
                                "box": [b0, b1, a0, a1], "iou": float(fit[0]), "ecc": ecc, "A": np.asarray(A).round(4).tolist()})
                real_ok += 1
        for yw, sg in side_gp.items():
            gs = r.render_flame_tensor(avatar, params(i, sg)).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            key = f"{i:03d}_y{yw:+.0f}"
            jpg(d / "t" / f"{key}_g.jpg", gs)
            samples.append({"key": key, "frame": i, "cam": f"y{yw:+.0f}", "yaw": float(yw), "pitch": 0.0,
                            "teacher_only": True, "box": [0, 512, 0, 512], "ecc": None})
    (d / "samples.json").write_text(json.dumps({"capture": sp, "source": src, "ref_frame": ri, "crop": [x0, y0, side],
                                                "frames": pick, "samples": samples}, indent=1))
    print(f"== {sp}: {real_ok}/{n} real targets (ECC accepted {sum(s.get('ecc') is not None for s in samples)}), "
          f"{len(samples) - real_ok} teacher-only", flush=True)
    del avatar
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--side-yaws", default="-60,-30,30,60")
    ap.add_argument("--min-iou", type=float, default=0.6)
    ap.add_argument("--lane", default="0/1", help="k/n: this process takes every n-th speaker from k")
    ap.add_argument("--only", default="")
    ap.add_argument("--clips", type=Path, default=None,
                    help="JSON {name: video} to prepare instead of split.json's HDTF train/val speakers (VFHQ subset)")
    ap.add_argument("--ref-frac", type=float, default=0.0,
                    help="short clips: pick the reference in this first fraction of the clip, targets anywhere else")
    args = ap.parse_args()
    args.side_yaws = [float(x) for x in args.side_yaws.split(",") if x]
    split = json.loads((HB / "split.json").read_text())
    todo = sorted(json.loads(args.clips.read_text()).items()) if args.clips else sorted({**split["train"], **split["val"]}.items())
    assert not set(split["test"]) & {s for s, _ in todo}
    k, nl = map(int, args.lane.split("/"))
    todo = todo[k::nl]
    r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=args.out / f".track_{k}.pt")
    r.load()
    mapping = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    opts = mp.tasks.vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(SEG_MODEL)),
                                                 output_confidence_masks=True)
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg:
        for sp, src in todo:
            if args.only and sp not in args.only.split(","):
                continue
            d = args.out / sp
            if (d / "samples.json").is_file():
                continue
            try:
                build(sp, src, d, args, r, mapping, seg)
            except Exception as ex:                        # one bad clip must not stop the lane
                print(f"{sp}: FAILED {type(ex).__name__}: {ex}", flush=True)
    print("PREP DONE", flush=True)


if __name__ == "__main__":
    main()
