# coding: utf-8
"""
Teacher pass: run LivePortrait once, offline, and write to disk everything the student
needs to be trained (README section 3, plan step 4).

For every clip this produces
    frames/%06d.jpg                 real 512 px crops (downscaled to 256 at train time)
    pairs/srcNNNN/source.jpg        the chosen reference portrait
    pairs/srcNNNN/motion.npz        x_s, R_s, scale_s and per-frame x_d, R_d, scale_d
    pairs/srcNNNN/teacher/%06d.jpg  LivePortrait's own render of that pair

so the teacher never has to sit in GPU memory while the student trains.

The keypoint composition replicates `webrtc_conference/motion_codec.py:AvatarRenderer.render`
exactly, with the reference packet taken to be the SOURCE frame's own motion state (that
is what a receiver has after calibrating on the source). With ref == source the receiver
equations reduce to applying the driving pose, expression, scale and translation to the
SOURCE's canonical keypoints:

    R_new     = R_d                     since (R_d @ R_s^T) @ R_s = R_d
    delta_new = exp_d                   since exp_s + (exp_d - exp_s) = exp_d
    scale_new = scale_d
    t_new     = t_d  (z zeroed)
    x_d       = scale_new * (x_c_s @ R_new + delta_new) + t_new   -> stitching -> lip

Dry run (no weights, no data -- checks the whole pipeline and output layout):

    ./lite-venv/bin/python "Lightweight model/tools/teacher_pass.py" --dry-run \
        --out /tmp/teacher_dry

Real run, once weights are in LivePortrait-encodec/pretrained_weights/:

    ./lite-venv/bin/python "Lightweight model/tools/teacher_pass.py" \
        --videos /mnt/pasindu_drive/hdtf_raw --out /mnt/pasindu_drive/lite_data \
        --fps 10 --sources-per-clip 2
"""

import argparse
import os
import signal
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
LP_ROOT = "/home/pasindu/LivePortrait-encodec"
sys.path.insert(0, PROJ)
sys.path.insert(0, LP_ROOT)

import cv2  # noqa: E402
import yaml  # noqa: E402

from src.modules.appearance_feature_extractor import AppearanceFeatureExtractor  # noqa: E402
from src.modules.motion_extractor import MotionExtractor  # noqa: E402
from src.modules.spade_generator import SPADEDecoder  # noqa: E402
from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork  # noqa: E402
from src.modules.warping_network import WarpingNetwork  # noqa: E402
from src.utils.camera import get_rotation_matrix, headpose_pred_to_degree  # noqa: E402

WEIGHTS = os.path.join(LP_ROOT, "pretrained_weights/liveportrait")
CROP_SIZE = 512
STALE_CLAIM_SEC = 4 * 3600      # a claim held this long by a dead process is up for grabs

# Set by SIGTERM so a worker finishes the clip it is on and then stops cleanly, instead
# of leaving a half-written clip behind. `tools/run_teacher.py` uses this to hand a GPU
# back when somebody else needs it.
_STOP = False


def _on_term(signum, frame):
    global _STOP
    _STOP = True
    print("\n  (stop requested -- finishing the current clip, then exiting)", flush=True)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def claim(out, name):
    """Take exclusive ownership of one clip, so several workers can share a list.

    An atomic O_EXCL create is the lock. A claim whose owning process has died, or which
    is older than STALE_CLAIM_SEC, is taken over -- otherwise one killed worker would
    strand its clip forever.
    """
    d = os.path.join(out, ".claims")
    os.makedirs(d, exist_ok=True)
    lock = os.path.join(d, name + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        pass
    try:
        with open(lock) as f:
            pid_s, t_s = f.read().split()[:2]
        pid, t = int(pid_s), float(t_s)
    except (OSError, ValueError):
        return False
    if _alive(pid) and time.time() - t < STALE_CLAIM_SEC:
        return False
    try:                                   # steal it
        with open(lock, "w") as f:
            f.write(f"{os.getpid()} {time.time()}\n")
        return True
    except OSError:
        return False


def release(out, name):
    """Give a clip back after a failure, so another worker can try it."""
    try:
        os.remove(os.path.join(out, ".claims", name + ".lock"))
    except OSError:
        pass


class Teacher:
    """LivePortrait F, M, W, G (+ stitching), used only to produce training targets."""

    def __init__(self, device, half=True, untrained=False, stitching=True):
        self.device = device
        self.half = half and device.type == "cuda"
        with open(os.path.join(LP_ROOT, "src/config/models.yaml")) as f:
            cfg = yaml.safe_load(f)["model_params"]

        self.F = AppearanceFeatureExtractor(**cfg["appearance_feature_extractor_params"])
        self.M = MotionExtractor(**cfg["motion_extractor_params"])
        self.W = WarpingNetwork(**cfg["warping_module_params"])
        self.G = SPADEDecoder(**cfg["spade_generator_params"])
        self.stitcher = None

        if not untrained:
            base = os.path.join(WEIGHTS, "base_models")
            for net, name in ((self.F, "appearance_feature_extractor"),
                              (self.M, "motion_extractor"),
                              (self.W, "warping_module"),
                              (self.G, "spade_generator")):
                path = os.path.join(base, f"{name}.pth")
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"missing {path}.\nDownload LivePortrait's weights into "
                        f"{WEIGHTS} (about 500 MB), or pass --dry-run to check the "
                        f"pipeline without them.")
                net.load_state_dict(torch.load(path, map_location="cpu"))
            if stitching:
                sp = os.path.join(WEIGHTS, "retargeting_models",
                                  "stitching_retargeting_module.pth")
                if os.path.isfile(sp):
                    ck = torch.load(sp, map_location="cpu")
                    scfg = cfg["stitching_retargeting_module_params"]["stitching"]
                    self.stitcher = StitchingRetargetingNetwork(**scfg)
                    self.stitcher.load_state_dict(
                        {k.replace("module.", ""): v for k, v in ck["retarget_shoulder"].items()})
                    self.stitcher.to(device).eval()
                else:
                    print(f"  note: no stitching checkpoint at {sp}; continuing without "
                          f"stitching (the student will learn whatever the teacher shows)")

        for net in (self.F, self.M, self.W, self.G):
            net.to(device).eval()
            for p in net.parameters():
                p.requires_grad_(False)

    # ---- the bits of LivePortraitWrapper we need, kept identical -------------
    def prepare(self, rgb_uint8):
        """RGB HxWx3 uint8 -> (1,3,256,256) float in [0,1], as prepare_source does."""
        img = cv2.resize(rgb_uint8, (256, 256), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return x.to(self.device)

    @torch.no_grad()
    def kp_info(self, x):
        out = self.M(x)
        bs = out["kp"].shape[0]
        info = {
            "pitch": headpose_pred_to_degree(out["pitch"])[:, None],
            "yaw": headpose_pred_to_degree(out["yaw"])[:, None],
            "roll": headpose_pred_to_degree(out["roll"])[:, None],
            "t": out["t"],
            "exp": out["exp"].reshape(bs, -1, 3),
            "scale": out["scale"],
            "kp": out["kp"].reshape(bs, -1, 3),
        }
        return info

    @staticmethod
    def transform_keypoint(info):
        """Eqn 2: s * (x_c @ R + exp) + t, with only tx, ty applied."""
        R = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
        kp = info["kp"] @ R + info["exp"]
        kp = kp * info["scale"][..., None]
        kp = torch.cat([kp[:, :, 0:2] + info["t"][:, None, 0:2], kp[:, :, 2:3]], dim=2)
        return kp

    @torch.no_grad()
    def compose(self, src_info, drv_info, x_s):
        """Driving keypoints as the receiver computes them, with ref == source."""
        R_d = get_rotation_matrix(drv_info["pitch"], drv_info["yaw"], drv_info["roll"])
        scale_new = drv_info["scale"]
        t_new = drv_info["t"].clone()
        t_new[..., 2] = 0.0
        x_d = scale_new[..., None] * (src_info["kp"] @ R_d + drv_info["exp"]) + \
            torch.cat([t_new[:, None, 0:2],
                       torch.zeros_like(t_new[:, None, 2:3])], dim=2)
        if self.stitcher is not None:
            x_d = self._stitch(x_s, x_d)
        return x_d, R_d, scale_new

    def _stitch(self, x_s, x_d):
        bs, k = x_d.shape[0], x_d.shape[1]
        feat = torch.cat([x_s.reshape(bs, -1), x_d.reshape(bs, -1)], dim=1)
        delta = self.stitcher(feat)
        out = x_d + delta[..., :3 * k].reshape(bs, k, 3)
        out[..., :2] += delta[..., 3 * k:3 * k + 2].reshape(bs, 1, 2)
        return out

    @torch.no_grad()
    def render(self, f_s, x_s, x_d):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            out = self.W(feature_3d=f_s, kp_driving=x_d, kp_source=x_s)
            img = self.G(feature=out["out"])
        img = img.float().clamp(0, 1)
        arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return arr  # RGB


# ---------------------------------------------------------------------------
def read_frames(path, fps=10, max_frames=None, size=CROP_SIZE, cropper=None,
                crop_cfg=None, start=0.0):
    """Decode a video at a target fps, returning RGB uint8 frames at `size`.

    If a cropper is given each frame is face-aligned exactly as the live pipeline does;
    otherwise the frame is centre-cropped and resized, which assumes it is already a
    face crop.

    `start` is a seek, in seconds. Without it a 10-second demo can only ever show the
    first 10 seconds of a 4-minute clip, which is rarely the part with the blinks.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * src_fps)))
    step = max(1, int(round(src_fps / fps)))
    frames, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if cropper is not None:
                info = cropper.crop_source_image(rgb, crop_cfg)
                if info is None:
                    i += 1
                    continue
                rgb = cv2.resize(info["img_crop_256x256"], (size, size),
                                 interpolation=cv2.INTER_CUBIC)
            else:
                h, w = rgb.shape[:2]
                s = min(h, w)
                rgb = rgb[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
                rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
            if max_frames and len(frames) >= max_frames:
                break
        i += 1
    cap.release()
    return frames


def read_frames_tracked(path, fps=25, max_frames=None, size=CROP_SIZE, cropper=None,
                        crop_cfg=None, start=0.0, smooth=0):
    """Decode a video with a TRACKED face crop instead of a fresh detection per frame.

    `read_frames` calls `crop_source_image` on every frame, which runs the full
    insightface detector each time and independently re-chooses a face. On a clip with
    more than one detectable face it will swap, and the crop box jumps. Measured on
    BrendaLawrence_0: the ground-truth crop moved 14.8x its own median frame-to-frame
    step at 8 frames near the end, and every metric scored the renderer against a
    target that had shifted under it.

    This follows LivePortrait's own video path: detect once, then refine from the
    previous frame's landmarks. `smooth` additionally averages the landmarks used to
    place the box over a centred window -- the box steadies while the pixels inside it
    still come from the real frame, so expression is untouched.

    `smooth` needs smooth//2 frames of lookahead, which a live call cannot pay. Tracking
    alone costs no latency, so try smooth=0 first.
    """
    from src.utils.crop import crop_image

    if cropper is None:
        return read_frames(path, fps=fps, max_frames=max_frames, size=size,
                           cropper=None, crop_cfg=crop_cfg, start=start)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * src_fps)))
    step = max(1, int(round(src_fps / fps)))

    def crop_with(frame_rgb, lmk):
        d = crop_image(frame_rgb, lmk, dsize=crop_cfg.dsize, scale=crop_cfg.scale,
                       vx_ratio=crop_cfg.vx_ratio, vy_ratio=crop_cfg.vy_ratio,
                       flag_do_rot=crop_cfg.flag_do_rot)
        return cv2.resize(d["img_crop"], (size, size), interpolation=cv2.INTER_CUBIC)

    w = max(0, int(smooth))
    if w and w % 2 == 0:
        w += 1                                  # centred window must be odd
    half = w // 2
    buf, frames, prev_lmk, i = [], [], None, 0

    def flush(upto):
        """Emit buffered frames, smoothing the BOX over whatever neighbours exist."""
        while len(buf) > upto:
            if w:
                lmk = np.mean(np.stack([b[1] for b in buf[:w]]), axis=0)
            else:
                lmk = buf[0][1]
            frames.append(crop_with(buf[0][0], lmk))
            buf.pop(0)
            if max_frames and len(frames) >= max_frames:
                return True
        return False

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if prev_lmk is None:
                # the only detection in the whole clip
                faces = cropper.face_analysis_wrapper.get(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    flag_do_landmark_2d_106=True, direction=crop_cfg.direction,
                    max_face_num=crop_cfg.max_face_num)
                if not faces:
                    i += 1
                    continue
                lmk = cropper.human_landmark_runner.run(rgb,
                                                        faces[0].landmark_2d_106)
            else:
                # tracked: refine from where the face was last frame, no detector
                lmk = cropper.human_landmark_runner.run(rgb, prev_lmk)
            prev_lmk = lmk
            buf.append((rgb, lmk))
            if len(buf) >= (w if w else 1):
                if flush(half if w else 0):
                    break
        i += 1
    cap.release()
    if not (max_frames and len(frames) >= max_frames):
        flush(0)
    return frames[:max_frames] if max_frames else frames


def write_jpg(path, rgb, quality=95):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def process_clip(teacher, name, frames, out_root, sources_per_clip=1,
                 render_teacher=True, quality=95):
    clip_dir = os.path.join(out_root, "clips", name)
    frames_dir = os.path.join(clip_dir, "frames")
    n = len(frames)
    if n < 2:
        print(f"  {name}: too few frames ({n}), skipped")
        return 0

    for i, f in enumerate(frames):
        write_jpg(os.path.join(frames_dir, f"{i:06d}.jpg"), f, quality)

    # motion state for every frame, once
    infos = [teacher.kp_info(teacher.prepare(f)) for f in frames]

    # evenly spaced source frames: one reference is the common case, more adds variety
    src_indices = [int(round(k * (n - 1) / max(1, sources_per_clip)))
                   for k in range(sources_per_clip)]
    written = 0
    for s_i, src_idx in enumerate(src_indices):
        src_dir = os.path.join(clip_dir, "pairs", f"src{s_i:04d}")
        os.makedirs(src_dir, exist_ok=True)
        write_jpg(os.path.join(src_dir, "source.jpg"), frames[src_idx], quality)

        src_info = infos[src_idx]
        x_s = teacher.transform_keypoint(src_info)
        R_s = get_rotation_matrix(src_info["pitch"], src_info["yaw"], src_info["roll"])
        f_s = teacher.F(teacher.prepare(frames[src_idx]))

        xd_all, Rd_all, sd_all, idx_all = [], [], [], []
        for d_i in range(n):
            x_d, R_d, scale_d = teacher.compose(src_info, infos[d_i], x_s)
            xd_all.append(x_d[0].cpu().numpy())
            Rd_all.append(R_d[0].cpu().numpy())
            sd_all.append(float(scale_d.reshape(-1)[0]))
            idx_all.append(d_i)
            if render_teacher:
                img = teacher.render(f_s, x_s, x_d)
                write_jpg(os.path.join(src_dir, "teacher", f"{d_i:06d}.jpg"), img, quality)
            written += 1

        np.savez_compressed(
            os.path.join(src_dir, "motion.npz"),
            x_s=x_s[0].cpu().numpy().astype(np.float32),
            R_s=R_s[0].cpu().numpy().astype(np.float32),
            scale_s=np.float32(src_info["scale"].reshape(-1)[0].item()),
            x_d=np.stack(xd_all).astype(np.float32),
            R_d=np.stack(Rd_all).astype(np.float32),
            scale_d=np.array(sd_all, dtype=np.float32),
            driving_idx=np.array(idx_all, dtype=np.int32),
            source_idx=np.int32(src_idx),
        )
    print(f"  {name}: {n} frames, {len(src_indices)} source(s), {written} pairs")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=None, help="a video file or a directory of them")
    ap.add_argument("--out", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=None, help="per clip")
    ap.add_argument("--sources-per-clip", type=int, default=1)
    ap.add_argument("--crop", action="store_true",
                    help="face-align with LivePortrait's cropper (needs insightface)")
    ap.add_argument("--no-teacher-render", action="store_true",
                    help="store motion only; halves the disk and skips W+G")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="untrained nets on synthetic frames: checks the pipeline only")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    print(f"device {device} | out {args.out}")
    if args.dry_run:
        print("DRY RUN: networks are untrained and frames are synthetic. The output is "
              "structurally valid but visually meaningless.")

    teacher = Teacher(device, half=not args.fp32, untrained=args.dry_run)

    cropper = crop_cfg = None
    if args.crop:
        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        crop_cfg = CropConfig()
        cropper = Cropper(crop_cfg=crop_cfg)

    os.makedirs(args.out, exist_ok=True)
    total = 0

    if args.dry_run:
        rng = np.random.default_rng(0)
        for c in range(2):
            frames = []
            base = rng.integers(0, 255, size=(8, 8, 3), dtype=np.uint8)
            for t in range(6):
                f = cv2.resize(base, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
                f = np.roll(f, t * 3, axis=0)
                frames.append(f)
            total += process_clip(teacher, f"dry{c:03d}", frames, args.out,
                                  sources_per_clip=args.sources_per_clip,
                                  render_teacher=not args.no_teacher_render,
                                  quality=args.quality)
    else:
        if args.videos is None:
            ap.error("--videos is required unless --dry-run")
        if os.path.isdir(args.videos):
            vids = [os.path.join(args.videos, f) for f in sorted(os.listdir(args.videos))
                    if f.lower().endswith((".mp4", ".mov", ".avi", ".webm", ".mkv"))]
        else:
            vids = [args.videos]
        if not vids:
            ap.error(f"no videos found in {args.videos}")
        print(f"{len(vids)} video(s)")
        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGINT, _on_term)
        done = skipped = 0
        for v in vids:
            if _STOP:
                print(f"  stopping early: {done} clip(s) done this session")
                break
            name = os.path.splitext(os.path.basename(v))[0]
            if os.path.isfile(os.path.join(args.out, "clips", name, "pairs",
                                           "src0000", "motion.npz")):
                skipped += 1
                continue
            if not claim(args.out, name):
                skipped += 1          # another worker has it
                continue
            try:
                cap = cv2.VideoCapture(v)
                nfr = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                cap.release()
                keep = int(nfr / max(1.0, src_fps / args.fps))
                est = keep * (0.019 + args.sources_per_clip * 0.077) / 60
                print(f"  {name}: {nfr/max(src_fps,1)/60:.1f} min of video, "
                      f"~{keep} frames to do, roughly {est:.1f} min", flush=True)
            except Exception:
                pass
            try:
                frames = read_frames(v, fps=args.fps, max_frames=args.max_frames,
                                     cropper=cropper, crop_cfg=crop_cfg)
            except Exception as exc:
                print(f"  {name}: FAILED to read ({type(exc).__name__}: {exc})")
                release(args.out, name)
                continue
            try:
                total += process_clip(teacher, name, frames, args.out,
                                      sources_per_clip=args.sources_per_clip,
                                      render_teacher=not args.no_teacher_render,
                                      quality=args.quality)
                done += 1
            except Exception as exc:
                print(f"  {name}: FAILED to render ({type(exc).__name__}: {exc})")
                release(args.out, name)
        if skipped:
            print(f"  ({skipped} already done or taken by another worker)")

    print(f"done: {total} pairs written under {args.out}")


if __name__ == "__main__":
    main()
