# coding: utf-8
"""Drive a reference face with a video, using the trained LiteRenderer.

This is the first tool that shows the model doing its actual job: a still grid cannot
reveal **temporal** behaviour, and flicker between frames is the classic failure of this
model family. Every number in TRAINING.md is a per-frame average and is blind to it.

    cd /home/pasindu
    ./lite-venv/bin/python -I "Lightweight model/tools/render_video.py" \\
        --source  face.jpg \\
        --driving clip.mp4 \\
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2/last.pt \\
        --out /mnt/pasindu_drive/demo.mp4 --compare

`--compare` writes **driving | LivePortrait | ours** side by side, which is both the
honest quality check and the figure an FYP report wants. Without it you get only our
render, which is what you would actually transmit.

What runs where
---------------
This is the **receiver**. The sender's job -- extracting motion from the driving video --
is still LivePortrait's motion extractor (28 M params), exactly as v1 intends: the
project replaced the *renderer* (W + G, 100.9 M -> 3.46 M), not the motion encoder.
Replacing that is the v2 work.

So per frame:

    driving frame ─► crop ─► LivePortrait M ─► 21 keypoints + pose + scale
    reference     ─► crop ─► SourceEncoder (ONCE)  ────────────┐
                                                               ▼
                                                     LiteRenderer ─► 256 px frame

The reference is encoded once for the whole video, through `prepare_call`, because that
is what a real call does -- the face does not change. Timing reported at the end is the
per-frame cost only, so it is comparable with `tools/bench.py`.

Honest about the numbers: the fps printed here includes the motion extractor and the
cropper, so it is the **whole receiver pipeline**, not the renderer alone. Both are
reported separately.
"""

import argparse
import os
import subprocess
import shutil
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

from lite.model import LiteRenderer  # noqa: E402
from src.utils.camera import get_rotation_matrix  # noqa: E402

sys.path.insert(0, HERE)
from teacher_pass import Teacher, read_frames, read_frames_tracked  # noqa: E402


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class Mp4Writer:
    """H.264 through ffmpeg, so the file plays anywhere -- browser, slides, phone.

    cv2.VideoWriter's mp4v is easier but produces a file many players and PowerPoint
    refuse, which is exactly where a demo video needs to work.
    """

    def __init__(self, path, size, fps):
        self.ff = ffmpeg_exe()
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        if self.ff is None:
            print("  no ffmpeg found -- falling back to cv2 mp4v (less portable)")
            self.proc = None
            self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            return
        self.vw = None
        cmd = [self.ff, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE)

    def write(self, bgr):
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.vw.write(bgr)

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode("utf-8", "replace")
            rc = self.proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed ({rc}):\n{err[-800:]}")
        else:
            self.vw.release()


def load_student(path, device):
    ck = torch.load(path, map_location="cpu")
    cfg = ck.get("config", {})
    model = LiteRenderer(
        width=cfg.get("width", 32),
        upscale=cfg.get("upscale", 1),
        motion_block_expansion=cfg.get("motion_block_expansion", 32),
        motion_num_blocks=cfg.get("motion_num_blocks", 4),
    ).to(device)
    own = model.state_dict()
    sd = {k: v for k, v in ck["model"].items()
          if k in own and own[k].shape == v.shape}
    missing = sorted(set(own) - set(sd))
    if missing:
        print(f"  warning: {len(missing)} tensors not in the checkpoint: {missing[:4]}")
    model.load_state_dict(sd, strict=False)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"  student: {n/1e6:.2f} M params, width {cfg.get('width', 32)}, "
          f"stage {cfg.get('stage', '?')}, step {ck.get('step', '?')}")
    return model, cfg


def first_frame(path, cropper, crop_cfg, size, frame_index=None):
    """The reference face, from an image or one frame of a video.

    Frame 0 is whatever the encoder put first -- often a blink or a blurred turn. The
    reference is encoded once and reused for every output frame, so a bad one looks
    exactly like a bad renderer. `frame_index` picks a measured frame instead; see
    tools/pick_demo.py.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        bgr = cv2.imread(path)
        if bgr is None:
            raise RuntimeError(f"cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if cropper is not None:
            info = cropper.crop_source_image(rgb, crop_cfg)
            if info is None:
                raise RuntimeError(f"no face found in {path}")
            return cv2.resize(info["img_crop_256x256"], (size, size),
                              interpolation=cv2.INTER_CUBIC)
        h, w = rgb.shape[:2]
        s = min(h, w)
        rgb = rgb[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s]
        return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    start = 0.0
    if frame_index is not None:
        cap = cv2.VideoCapture(path)
        src_fps = (cap.get(cv2.CAP_PROP_FPS) or 25.0) if cap.isOpened() else 25.0
        cap.release()
        start = frame_index / src_fps
    frames = read_frames(path, fps=1, max_frames=1, size=size,
                         cropper=cropper, crop_cfg=crop_cfg, start=start)
    if not frames:
        raise RuntimeError(f"no usable frame in {path}")
    return frames[0]


def to_tensor(rgb_uint8, size, device):
    img = cv2.resize(rgb_uint8, (size, size), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return t.to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="reference face: image or video")
    ap.add_argument("--driving", required=True, help="video that supplies the motion")
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2/last.pt")
    ap.add_argument("--out", default="/mnt/pasindu_drive/demo.mp4")
    ap.add_argument("--compare", action="store_true",
                    help="side by side: driving | LivePortrait | ours")
    ap.add_argument("--fps", type=float, default=25.0, help="output frame rate")
    ap.add_argument("--read-fps", type=float, default=None,
                    help="sample the driving video at this rate (default: --fps)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--driving-start", type=float, default=0.0,
                    help="seek this many seconds into the driving video first")
    ap.add_argument("--detect-every-frame", action="store_true",
                    help="re-run the face detector on every driving frame (the old "
                         "behaviour). It re-picks a face independently each time and "
                         "the crop box can jump; tracking is the default now.")
    ap.add_argument("--crop-smooth", type=int, default=0,
                    help="average the crop box over this many frames (odd). Needs "
                         "N//2 frames of lookahead, so a live call cannot use it.")
    ap.add_argument("--source-frame", type=int, default=None,
                    help="when --source is a video, use this frame instead of frame 0")
    ap.add_argument("--no-crop", action="store_true",
                    help="inputs are already aligned face crops")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    # Check the inputs before loading ~700 MB of weights and warming up the face
    # detector: a typo should cost a second, not half a minute.
    missing = [p for p in (args.source, args.driving, args.checkpoint)
               if not os.path.isfile(p)]
    if missing:
        print("These files do not exist:")
        for m in missing:
            print(f"  {m}")
        print("\nGive real paths. For example:")
        print("  --source   /mnt/pasindu_drive/lite_data/clips/BrendaLawrence_0/"
              "pairs/src0000/source.jpg")
        print("  --driving  /mnt/pasindu_drive/hdtf_raw/ChrisCoons_0.mp4")
        print("  --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2/last.pt")
        return 2

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    read_fps = args.read_fps or args.fps
    print("=" * 74)
    print("RENDER VIDEO -- LivePortrait motion + LiteRenderer")
    print("=" * 74)

    model, cfg = load_student(args.checkpoint, device)
    out_size = 256 * cfg.get("upscale", 1)

    # The teacher is always needed for its motion extractor; W and G only for --compare.
    teacher = Teacher(device, half=not args.fp32)

    cropper = crop_cfg = None
    if not args.no_crop:
        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        crop_cfg = CropConfig()
        cropper = Cropper(crop_cfg=crop_cfg)

    print(f"  reading {args.driving} at {read_fps} fps…", flush=True)
    t0 = time.perf_counter()
    src_rgb = first_frame(args.source, cropper, crop_cfg, 512,
                          frame_index=args.source_frame)
    reader = read_frames if args.detect_every_frame else read_frames_tracked
    kw = {} if args.detect_every_frame else {"smooth": args.crop_smooth}
    frames = reader(args.driving, fps=read_fps, max_frames=args.max_frames,
                    size=512, cropper=cropper, crop_cfg=crop_cfg,
                    start=args.driving_start, **kw)
    read_sec = time.perf_counter() - t0
    if not frames:
        print("  no frames with a detectable face; nothing to do")
        return 1
    print(f"  {len(frames)} driving frames, read+cropped in {read_sec:.1f}s "
          f"({len(frames)/max(read_sec,1e-6):.1f} fps)")

    # ---- per-call constants: the reference face, encoded once ----
    with torch.no_grad():
        src_info = teacher.kp_info(teacher.prepare(src_rgb))
        x_s = teacher.transform_keypoint(src_info)
        R_s = get_rotation_matrix(src_info["pitch"], src_info["yaw"], src_info["roll"])
        scale_s = src_info["scale"].reshape(1, 1)
        src_t = to_tensor(src_rgb, 256, device)

        t0 = time.perf_counter()
        call = model.prepare_call(src_t, x_s)
        if device.type == "cuda":
            torch.cuda.synchronize()
        prep_ms = (time.perf_counter() - t0) * 1000
        f_s = teacher.F(teacher.prepare(src_rgb)) if args.compare else None
    print(f"  reference encoded once in {prep_ms:.1f} ms")

    panels = 3 if args.compare else 1
    writer = Mp4Writer(args.out, (out_size * panels, out_size), args.fps)
    src_bgr = cv2.cvtColor(cv2.resize(src_rgb, (out_size, out_size)), cv2.COLOR_RGB2BGR)

    motion_ms = render_ms = teacher_ms = 0.0
    with torch.no_grad():
        for i, fr in enumerate(frames):
            t0 = time.perf_counter()
            drv_info = teacher.kp_info(teacher.prepare(fr))
            x_d, R_d, scale_d = teacher.compose(src_info, drv_info, x_s)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            pred = model(call["pyramid"], x_s, x_d, R_s, R_d,
                         scale_s, scale_d.reshape(1, 1), ref=call)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            motion_ms += (t1 - t0) * 1000
            render_ms += (t2 - t1) * 1000

            img = (pred[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
            ours = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
            if ours.shape[0] != out_size:
                ours = cv2.resize(ours, (out_size, out_size))

            if args.compare:
                t3 = time.perf_counter()
                tea = teacher.render(f_s, x_s, x_d)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                teacher_ms += (time.perf_counter() - t3) * 1000
                tea = cv2.cvtColor(cv2.resize(tea, (out_size, out_size)),
                                   cv2.COLOR_RGB2BGR)
                drv = cv2.cvtColor(cv2.resize(fr, (out_size, out_size)),
                                   cv2.COLOR_RGB2BGR)
                panel = np.concatenate([drv, tea, ours], axis=1)
            else:
                panel = ours
            writer.write(panel)

            if (i + 1) % 50 == 0 or i + 1 == len(frames):
                print(f"    {i+1}/{len(frames)} frames", flush=True)
    writer.close()

    n = len(frames)
    print()
    print("=" * 74)
    print(f"wrote {args.out}  ({n} frames, {n/args.fps:.1f}s at {args.fps:g} fps)")
    if args.compare:
        print("  panels: driving | LivePortrait (teacher) | ours")
    print()
    print("  per frame, on this machine (shared -- treat as an upper bound on cost):")
    print(f"    motion extractor (LivePortrait M)   {motion_ms/n:7.2f} ms")
    print(f"    LiteRenderer                        {render_ms/n:7.2f} ms")
    if args.compare:
        print(f"    LivePortrait W+G (for comparison)   {teacher_ms/n:7.2f} ms")
        if render_ms > 0:
            print(f"    -> renderer speedup                 {teacher_ms/render_ms:7.1f}x")
    tot = (motion_ms + render_ms) / n
    print(f"    receiver total                      {tot:7.2f} ms  "
          f"({1000/max(tot,1e-6):.1f} fps)")
    print("=" * 74)
    print("Watch for FLICKER between frames -- it is the failure no still frame shows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
