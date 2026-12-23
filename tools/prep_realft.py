# coding: utf-8
"""Build real-frame training pairs for the light receiver's refiner (Ava-256 TRAINING people only).

For one capture: the frontal camera's neutral frame is the reference photo, N speech frames are
tracked from the frontal camera (tools/video_to_kp.py, as the benchmark does), and every camera's
real frame at those instants is a target at a known viewing angle. Each target is aligned to the
render frame exactly as files/multiview-bench/score.py aligns benchmark targets (silhouette fit on
GAGAvatar's own render, above the chin line), then cropped to the head region at 256 px.

    <out>/<sid>/ref.png, frontal.avi, drive.npz      reference and driving signal
    <out>/<sid>/samples.json                         per (frame, camera): yaw, pitch, box, iou
    <out>/<sid>/t/<f>_<cam>.jpg                       real target, head crop 256 (black outside)
    <out>/<sid>/t/<f>_<cam>_m.png                     head mask, same crop
    <out>/<sid>/t/<f>_<cam>_g.jpg                     GAGAvatar's full 512 render (distillation)

Refuses any capture listed in ~/ava256/test_ids.txt.

    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/prep_realft.py ~/ava256/realft
"""
import argparse
import csv
import importlib.util
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MV = ROOT / "files/multiview-bench"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, MV / file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


mv = _load("mvrender", "render.py")
sc = _load("mvscore", "score.py")

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

AVA = Path.home() / "ava256"
HEAD_CLASSES = (1, 2, 6, 7, 8, 9, 10)          # as prepare.py
SF = "/mnt/pasindu_drive/semface/.venv-train/bin/python"


def frontal_and_frames(dec, n):
    yaw = json.loads((dec / "camera_yaw.json").read_text())
    cams = sorted((c for c in yaw if (dec / f"image/cam{c}.zip").is_file()
                   and (dec / f"segmentation_parts/cam{c}.zip").is_file()), key=lambda c: yaw[c]["yaw"])
    front = min(cams, key=lambda c: abs(yaw[c]["yaw"]) + 0.5 * abs(yaw[c]["pitch"]))
    images = {c: zipfile.ZipFile(dec / f"image/cam{c}.zip") for c in cams}
    masks = {c: zipfile.ZipFile(dec / f"segmentation_parts/cam{c}.zip") for c in cams}
    have = set.intersection(*[{x.split("/")[-1][:6] for x in z.namelist()} for z in
                              list(images.values()) + list(masks.values())])
    seg = {f"{int(r['frame_id']):06d}": r["seg_id"] for r in csv.DictReader(open(dec / "frame_list.csv"))}
    speech = sorted(f for f in have if seg.get(f, "").startswith("SEN_"))
    neutral = sorted(f for f in have if seg.get(f) == "EXP_neutral_peak") or \
              sorted(f for f in have if seg.get(f) == "EXP_eye_neutral")
    pick = [speech[i] for i in np.linspace(0, len(speech) - 1, n).round().astype(int)]
    rel = {c: {"yaw": yaw[c]["yaw"] - yaw[front]["yaw"], "pitch": yaw[c]["pitch"] - yaw[front]["pitch"]} for c in cams}
    return front, neutral[len(neutral) // 2], pick, rel, images, masks


def refine_ecc(real, g, A, cut, max_scale=0.25, max_shift=50.0):
    """Refine the silhouette fit A (real -> render) photometrically: affine ECC between the real
    frame (warped by A) and GAGAvatar's render of the same person, inside the render's head above
    the chin line. ECC is brightness/contrast invariant. Returns (A, ecc_cc or None if rejected)."""
    gray = lambda a: cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (0, 0), 2)
    tmpl = gray(g)
    w = gray(cv2.warpAffine(real, A, (512, 512), flags=cv2.INTER_AREA))
    m = (g.max(axis=2) > 12).astype(np.uint8)
    m[int(cut):] = 0
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(tmpl, w, W, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), m, 5)
    except cv2.error:
        return A, None
    L = W[:, :2]
    sv = np.linalg.svd(L, compute_uv=False)
    if abs(sv[0] - 1) > max_scale or abs(sv[1] - 1) > max_scale or sv[0] / sv[1] > 1.15 \
            or np.abs(W[:, 2]).max() > max_shift:
        return A, None
    # aligned(x) = w(W x) = real(A^-1 W x)  =>  real -> render is W^-1 A
    H = lambda M: np.vstack([M, [0, 0, 1]])
    return (np.linalg.inv(H(W.astype(np.float64))) @ H(A.astype(np.float64)))[:2].astype(np.float32), float(cc)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--max-yaw", type=float, default=95.0)
    ap.add_argument("--min-iou", type=float, default=0.6)
    ap.add_argument("--no-ecc", dest="ecc", action="store_false",
                    help="keep the benchmark's silhouette fit only (default: refine it photometrically)")
    ap.add_argument("--calib", choices=("none", "photo"), default="none",
                    help="photo: correct the tracked head pose per person from ref.png (render.py calibration); saved as calib.npy")
    ap.add_argument("--src", type=Path, default=None,
                    help="reuse ref.png and drive.npz from this earlier prep folder instead of tracking again")
    ap.add_argument("--only", default="", help="comma list of person ids (debug)")
    ap.add_argument("--track-cache", type=Path, default=Path.home() / ".cache/lightweight-model/gagavatar_track.pt",
                    help="one file per parallel process: two writers of one file emptied it (21 Dec 2026)")
    args = ap.parse_args()
    test = {l.strip() for l in (AVA / "test_ids.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
    caps = list(dict.fromkeys(l.strip() for l in (AVA / "train_ids.txt").read_text().splitlines()
                              if l.strip() and not l.startswith("#")))
    r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=args.track_cache)
    r.load()
    mapping = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    for cap in caps:
        if cap in test or cap.split("--")[-1] in {t.split("--")[-1] for t in test}:
            raise SystemExit(f"{cap} is a TEST person; refusing")
        sid = cap.split("--")[-1]
        if args.only and sid not in args.only.split(","):
            continue
        d = args.out / sid
        if (d / "samples.json").is_file():
            continue
        (d / "t").mkdir(parents=True, exist_ok=True)
        dec = AVA / "data" / cap / "decoder"
        n_frames = len(json.loads((args.src / sid / "samples.json").read_text())["frames"]) if args.src else args.frames
        front, ref_id, pick, cams, images, masks = frontal_and_frames(dec, n_frames)
        if args.src:
            for f in ("ref.png", "drive.npz"):
                shutil.copyfile(args.src / sid / f, d / f)
            old = json.loads((args.src / sid / "samples.json").read_text())
            assert (old["front"], old["ref_frame"], old["frames"]) == (front, ref_id, pick), f"{sid}: frames differ from --src"
        rgb = lambda c, f: np.array(Image.open(io.BytesIO(images[c].read(f"cam{c}/{f}.avif"))).convert("RGB"))
        if not (d / "drive.npz").is_file():
            Image.fromarray(rgb(front, ref_id)).save(d / "ref.png")
            first = rgb(front, pick[0])
            w = cv2.VideoWriter(str(d / "frontal.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 25.0,
                                (first.shape[1], first.shape[0]))
            for f in pick:
                w.write(cv2.cvtColor(rgb(front, f), cv2.COLOR_RGB2BGR))
            w.release()
            subprocess.run([SF, str(ROOT / "tools/video_to_kp.py"), "--video", str(d / "frontal.avi"),
                            "--track-ref", str(d / "ref.png"), "--out", str(d / "drive.npz"), "--no-smooth"],
                           check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            (d / "frontal.avi").unlink()                    # disk is full; drive.npz is what is needed
        with np.load(d / "drive.npz") as z:
            drive = dict(z)
        ref = cv2.cvtColor(cv2.imread(str(d / "ref.png")), cv2.COLOR_BGR2RGB)
        with torch.inference_mode(False), torch.enable_grad():     # tracking needs gradients when not cached (22 Dec)
            tracked, _, _ = r.track(ref)
        avatar = r.build_from_tracked(tracked)
        motion = mapping(drive["blend"], drive["pose"])
        if args.calib == "photo":
            C = mv.calibration(ref, tracked)
            np.save(d / "calib.npy", C)
            motion = dict(motion, global_pose=mv.apply_calibration(motion["global_pose"], C))
            print(f"{sid} photo calibration, degrees: {np.rad2deg(cv2.Rodrigues(C)[0].ravel()).round(1)}", flush=True)
        exp = drive["expression_code"]
        n, dev = len(exp), r.device
        e, j, y = [torch.from_numpy(exp[:, sl]).to(dev) for sl in (slice(100), slice(100, 103), slice(103, 109))]
        verts = r.flame(shape_params=avatar.state["shape"].expand(n, -1),
                        pose_params=torch.cat((torch.zeros_like(j), j), 1),
                        expression_params=e, eye_pose_params=y).float()
        tr = avatar.state["base_transform"][:, :3, 3].float().expand(n, -1)
        samples = []
        for c, cc in cams.items():
            if abs(cc["yaw"]) > args.max_yaw:
                continue
            gp = mv.view_poses(motion["global_pose"], cc["yaw"], cc["pitch"], -1.0, 1.0)
            rot = r._emoca_to_p3d(torch.from_numpy(gp).to(dev))[:, :3, :3].float()
            lms = mv.facial_landmarks(r.flame, verts, rot, tr, mv.FOCAL).cpu().numpy()
            for i, f in enumerate(pick):
                params = dict(expression=exp[i, :100], jaw_pose=exp[i, 100:103], eye_pose=exp[i, 103:109],
                              global_pose=gp[i])
                g = r.render_flame_tensor(avatar, params).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                mask = np.isin(np.array(Image.open(io.BytesIO(masks[c].read(f"cam{c}/{f}.png")))),
                               HEAD_CLASSES).astype(np.uint8)
                cut = sc.chin_line(lms[i])
                got = sc.fit((g.max(axis=2) > 12).astype(np.uint8), mask, cut)
                if got is None or got[0] < args.min_iou:
                    continue
                real = rgb(c, f)
                A, ecc = refine_ecc(real, g, got[1], cut) if args.ecc else (got[1], None)
                tgt = cv2.warpAffine(real, A, (512, 512), flags=cv2.INTER_AREA)
                m = cv2.warpAffine(mask * 255, A, (512, 512), flags=cv2.INTER_LINEAR) > 127
                m[int(cut):] = False
                ys, xs = np.nonzero(m)
                if len(ys) < 500:
                    continue
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                crop = lambda a: cv2.resize(a[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA)
                mc = crop(m.astype(np.uint8) * 255)
                key = f"{i:03d}_{c}"
                cv2.imwrite(str(d / "t" / f"{key}.jpg"), cv2.cvtColor(crop(np.where(m[..., None], tgt, 0)),
                                                                      cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(d / "t" / f"{key}_m.png"), mc)
                cv2.imwrite(str(d / "t" / f"{key}_g.jpg"), cv2.cvtColor(g, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                samples.append({"key": key, "frame": i, "cam": c, "yaw": cc["yaw"], "pitch": cc["pitch"],
                                "box": [y0, y1, x0, x1], "iou": float(got[0]),
                                "ecc": ecc, "A": np.asarray(A).round(4).tolist()})
            print(f"{sid} cam {c} yaw {cc['yaw']:+.0f}: {sum(s['cam'] == c for s in samples)}/{n}", flush=True)
        (d / "samples.json").write_text(json.dumps({"capture": cap, "front": front, "ref_frame": ref_id,
                                                    "frames": pick, "samples": samples}, indent=1))
        print(f"== {sid}: {len(samples)} samples", flush=True)
        del avatar
        torch.cuda.empty_cache()
    print("PREP DONE", flush=True)


if __name__ == "__main__":
    main()
