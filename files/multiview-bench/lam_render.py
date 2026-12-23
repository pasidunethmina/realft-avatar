"""LAM (SIGGRAPH 2025, aigc3d/LAM, code Apache-2.0, weights CC BY-NC 4.0) on the multi-view benchmark.

LAM is driven the way LAM is meant to be used: its OWN single-image FLAME tracker (VHAP, FLAME 2023)
on the reference photo (identity) and on every frontal evaluation frame (expression, jaw, eyes, neck,
head rotation). Our sender's FLAME 2020 codes are NOT used: a least-squares map 2020 -> 2023 loses
34-45% of the expression offset on real codes (checked 18 Dec), which would handicap LAM.

Side views: the head (global FLAME rotation) is turned by the camera's yaw/pitch, as render.py turns
GAGAvatar's global_pose; LAM's camera stays where its tracker put it. Background black (as GAGAvatar).

Registration (19 Dec; the 18 Dec silhouette fit and iris-less tracks are invalid, RESULTS.md): LAM's own
FLAME eye and mouth corners are placed on GAGAvatar's, the six points realign.py uses for the real frames:
a translation per frame and ONE scale per person times the known perspective ratio. It is applied inside
LAM's renderer (focal length and principal point), so LAM's pixels are never resampled. No pixels of any
arm are used. LAM's tracker runs with its iris detector on, as in LAM's own inference script.

    cd ~/lam_eval/LAM && PATH=~/lam_eval/venv/bin:$PATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \\
      CUDA_VISIBLE_DEVICES=1 ~/lam_eval/venv/bin/python -I \\
      "/home/pasindu/Lightweight model/files/multiview-bench/lam_render.py" ~/ava256/bench/AAN112
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

LAM = Path.home() / "lam_eval/LAM"
os.chdir(LAM)
sys.path.insert(0, str(LAM))
MV = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("mvscore", MV / "score.py")
sc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sc)

from omegaconf import OmegaConf  # noqa: E402
from lam.runners.infer.head_utils import preprocess_image, _load_pose, scale_intrs  # noqa: E402

WORK = Path.home() / "lam_eval/work_iris"         # lam_eval/work: 18 Dec tracks without iris, do not use
FL = [0, 2, 4, 6, 8, 12]                          # eye corners, inner mouth corners (realign.py)
LMK68 = [36, 39, 42, 45, 60, 64]                  # the same six in FLAME's 68-point layout
MODEL = LAM / "model_zoo/lam_models/releases/lam/lam-20k/step_045500"
CFG = LAM / "configs/inference/lam-20k-8gpu.yaml"


def rodrigues(v):
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def axis_angle(R):
    v, _ = cv2.Rodrigues(R.astype(np.float64))
    return v.ravel()


def view_rotation(yaw, pitch, ys, ps):
    y, p = np.radians(ys * yaw), np.radians(ps * pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Rx @ Ry


def frames(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def tracked(tracker, img_path):
    """Run LAM's tracker once per image (cached on disk); returns the export dir."""
    out = Path(tracker.output_export) / img_path.stem
    if (out / "transforms.json").is_file():
        return out
    assert tracker.preprocess(str(img_path)) == 0, f"preprocess {img_path}"
    assert tracker.optimize() == 0, f"optimize {img_path}"
    rc, d = tracker.export()
    assert rc == 0, f"export {img_path}"
    return Path(d)


def load_track(d):
    t = json.loads((d / "transforms.json").read_text())["frames"][0]
    p = dict(np.load(d / t["flame_param_path"]))
    c2w, intr = _load_pose(t)
    return p, c2w, scale_intrs(intr, 0.5, 0.5)


def offset_camera():
    """LAM's Camera assumes a centred principal point; read an offset (pixels) from intrinsic[0:2, 3]."""
    from lam.models.rendering import gs_renderer as G
    plain = G.Camera.from_c2w

    def from_c2w(c2w, intrinsic, height, width):
        cam = plain(c2w, intrinsic, height, width)
        P = cam.projection_matrix.clone()                 # row-vector convention: ndc_x += P[2, 0]
        P[2, 0] += 2 * intrinsic[0, 3] / width
        P[2, 1] += 2 * intrinsic[1, 3] / height
        cam.projection_matrix = P
        cam.full_proj_transform = cam.world_view_transform @ P
        return cam
    G.Camera.from_c2w = staticmethod(from_c2w)


def corners(fm, betas, fp, c2ws, intrs):
    """LAM's six FLAME corners in its own image (pixels) and their mean depth, per frame."""
    n = len(c2ws)
    b = betas[None].expand(n, -1)
    cano = fm.get_cano_verts(shape_params=betas[None]).expand(n, -1, -1)
    X = fm.animation_forward(v_cano=cano, shape=b, expr=fp["expr"], rotation=fp["rotation"], neck=fp["neck_pose"],
                             jaw=fp["jaw_pose"], eyes=fp["eyes_pose"], translation=fp["translation"],
                             return_landmarks=True)["landmarks"][:, LMK68]
    w2c = torch.inverse(c2ws)
    v = X @ w2c[:, :3, :3].transpose(1, 2) + w2c[:, None, :3, 3]
    uv = torch.stack([intrs[:, None, 0, 0] * v[..., 0] / v[..., 2] + intrs[:, None, 0, 2],
                      intrs[:, None, 1, 1] * v[..., 1] / v[..., 2] + intrs[:, None, 1, 2]], -1)
    return uv.cpu().numpy(), v[..., 2].mean(1).cpu().numpy(), X


def rigid(X, Y):
    """Per frame 4x4 rigid M with Y = M X (Kabsch; exact here, Y is X turned about the root joint)."""
    X, Y = X.double(), Y.double()
    mx, my = X.mean(1, keepdim=True), Y.mean(1, keepdim=True)
    U, _, Vt = torch.linalg.svd((X - mx).transpose(1, 2) @ (Y - my))
    D = torch.eye(3, device=X.device, dtype=X.dtype).repeat(len(X), 1, 1)
    D[:, 2, 2] = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    M = torch.eye(4, device=X.device, dtype=X.dtype).repeat(len(X), 1, 1)
    M[:, :3, :3], M[:, :3, 3] = R, (my.transpose(1, 2) - R @ mx.transpose(1, 2))[..., 0]
    assert ((X @ R.transpose(1, 2) + M[:, None, :3, 3] - Y).norm(dim=-1).max() < 1e-4), "not rigid"
    return M.float()


def build_model():
    from lam.models import ModelLAM
    from safetensors.torch import load_file
    cfg = OmegaConf.load(CFG)
    model = ModelLAM(**cfg.model)
    sd, ck = model.state_dict(), load_file(str(MODEL / "model.safetensors"), device="cpu")
    for k, v in ck.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k].copy_(v)
    return model.cuda().eval(), cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", type=Path, nargs="+")
    ap.add_argument("--cams", default="", help="comma list (debug); default all")
    ap.add_argument("--yaw-sign", type=float, default=-1.0)
    ap.add_argument("--pitch-sign", type=float, default=1.0)
    ap.add_argument("--name", default="lam")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--track-only", action="store_true")
    ap.add_argument("--turn", choices=("camera", "head"), default="camera",
                    help="camera: orbit the camera (same geometry); head: turn FLAME's global pose, which leaves LAM's splats unturned")
    ap.add_argument("--sign-check", action="store_true", help="print the corner error for all yaw/pitch signs, no render")
    args = ap.parse_args()
    from tools.flame_tracking_single_image import FlameTrackingSingleImage
    argv = sys.argv
    # phase 1: LAM's tracker on every reference and frontal frame (cached); the tracker and the
    # LAM model are not loaded together (they do not fit on a shared card at the same time)
    t_track, tracks = {}, {}
    sys.argv = sys.argv[:1]                             # the tracker parses sys.argv itself
    tracker = FlameTrackingSingleImage(output_dir=str(WORK / "track"), detect_iris_landmarks=True)
    np.savez = np.savez_compressed                      # the tracker stores a 49 MB texture per image
    sys.argv = argv
    for bench in args.benches:
        sid = json.loads((bench / "meta.json").read_text())["capture"].split("--")[-1]
        img = WORK / sid / "img"; img.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ref_png = img / f"{sid}_ref.png"
        if not ref_png.is_file():
            cv2.imwrite(str(ref_png), cv2.imread(str(bench / "ref.png")))
        ref_dir = tracked(tracker, ref_png)
        drv = []
        for i, f in enumerate(frames(bench / "frontal.avi")):
            p = img / f"{sid}_f{i:03d}.png"
            if not p.is_file():
                cv2.imwrite(str(p), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            drv.append(load_track(tracked(tracker, p)))
        tracks[sid], t_track[sid] = (ref_dir, drv), time.time() - t0
        print(f"tracked {sid}: {len(drv)} frames, {t_track[sid]:.0f}s", flush=True)
    del tracker
    torch.cuda.empty_cache()
    if args.track_only:
        return
    torch.set_grad_enabled(False)                      # phase 2 only: the tracker optimises
    offset_camera()
    model, cfg = build_model()
    fm = model.renderer.flame_model
    log = {}
    for bench in args.benches:
        meta = json.loads((bench / "meta.json").read_text())
        sid = meta["capture"].split("--")[-1]
        ref_dir, drv = tracks[sid]
        image, _, _, shape = preprocess_image(str(ref_dir / "images/00000_00.png"),
                                              mask_path=str(ref_dir / "fg_masks/00000_00.png"), intr=None,
                                              pad_ratio=0, bg_color=1.0, max_tgt_size=None, aspect_standard=1.0,
                                              enlarge_ratio=[1.0, 1.0], render_tgt_size=cfg.dataset.source_image_res,
                                              multiply=14, need_mask=True, get_shape_param=True)
        image = image.unsqueeze(0).cuda()
        n = len(drv)
        betas = shape.cuda().float()
        cams = args.cams.split(",") if args.cams else list(meta["cameras"])

        def pose(cam, ys, ps):
            c = meta["cameras"][cam]
            Rv = view_rotation(c["yaw"], c["pitch"], ys, ps)
            fp = {k: [] for k in ("expr", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "translation")}
            for p, _, _ in drv:
                for k in fp:
                    v = axis_angle(Rv @ rodrigues(p[k][0])) if k == "rotation" else p[k][0]
                    fp[k].append(torch.as_tensor(np.asarray(v, np.float32)))
            return {k: torch.stack(v).cuda() for k, v in fp.items()}
        c2ws = torch.stack([d[1] for d in drv]).cuda()
        intrs = torch.stack([d[2] for d in drv]).cuda()
        assert (intrs[:, :2, 2] == 256).all(), intrs[0]

        def register(ys, ps):
            """k (one scale per person, views within 50 degrees) and per view the corners in both images."""
            rec, ks = {}, []
            for cam in meta["cameras"]:
                z = np.load(bench / "renders" / cam / "drive.npz")
                q = (z["face_landmarks"][:, FL] + 1) * 256
                p, depth, X = corners(fm, betas, pose(cam, ys, ps), c2ws, intrs)
                ratio = (1 / np.abs(z["keypoints"][..., 2]).mean(1)) / (intrs[:, 0, 0].cpu().numpy() / depth)
                pc, qc = p - p.mean(1, keepdims=True), q - q.mean(1, keepdims=True)
                if abs(meta["cameras"][cam]["yaw"]) <= 50:
                    ks += list((pc * qc).sum((1, 2)) / (pc ** 2).sum((1, 2)) / ratio)
                rec[cam] = (p, q, ratio, pc, qc, X)
            k = float(np.median(ks))
            err = {cam: float(np.linalg.norm(k * r[2][:, None, None] * r[3] - r[4], axis=-1).mean()) for cam, r in rec.items()}
            return k, float(np.subtract(*np.percentile(ks, [75, 25])) / k), rec, err
        if args.sign_check:
            for ys in (-1, 1):
                for ps in (-1, 1):
                    k, spread, _, err = register(ys, ps)
                    print(f"{sid} yaw-sign {ys:+d} pitch-sign {ps:+d}: corner error {np.mean(list(err.values())):.2f} px, spread {spread:.3f}")
            continue
        k, spread, rec, err = register(args.yaw_sign, args.pitch_sign)
        print(f"{sid}: scale spread {spread:.3f}, corner error {np.mean(list(err.values())):.2f} px", flush=True)
        stats = {}
        for cam in cams:
            c = meta["cameras"][cam]
            fp = pose(cam, args.yaw_sign, args.pitch_sign)
            p, q, ratio = rec[cam][:3]
            s = k * ratio                                                       # render px = s * (LAM px - 256) + 256 + off
            off = q.mean(1) - (s[:, None] * (p.mean(1) - 256) + 256)
            K = intrs.clone()
            K[:, 0, 0] *= torch.as_tensor(s, device=K.device).float(); K[:, 1, 1] *= torch.as_tensor(s, device=K.device).float()
            K[:, :2, 3] = torch.as_tensor(off, device=K.device).float()
            view = c2ws
            if args.turn == "camera":                  # w2c' = w2c M, M = the head turn; the head stays as tracked
                fp = pose(cam, 0, 0)
                X0 = corners(fm, betas, fp, c2ws, intrs)[2]
                view = torch.inverse(torch.inverse(c2ws) @ rigid(X0, rec[cam][5]))
            rgb = []
            for lo in range(0, n, args.chunk):
                sl = slice(lo, min(n, lo + args.chunk))
                flame = {kk: v[sl][None] for kk, v in fp.items()}
                flame["betas"] = betas[None]
                res = model.infer_single_view(image, None, None, render_c2ws=view[sl][None], render_intrs=K[sl][None],
                                              render_bg_colors=torch.zeros(1, len(c2ws[sl]), 3).cuda(), flame_params=flame)
                rgb += list((res["comp_rgb"].clamp(0, 1) * 255).round().byte().cpu().numpy())
            assert rgb[0].shape == (512, 512, 3), rgb[0].shape
            w = cv2.VideoWriter(str(bench / "renders" / cam / f"{args.name}.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (512, 512))
            for f in rgb:
                w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            w.release()
            stats[cam] = {"yaw": c["yaw"], "corner_err_px": err[cam]}
            print(f"{sid} cam {cam} yaw {c['yaw']:+6.1f}: corner error {err[cam]:.2f} px", flush=True)
        log[sid] = {"track_s": t_track[sid], "scale_spread": spread, "cams": stats}
        print(f"== {sid} done", flush=True)
        (MV / f"{args.name}_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
