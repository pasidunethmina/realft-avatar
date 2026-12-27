# coding: utf-8
"""Stage 1 of driving the v2 student from a real video: video -> keypoints.

The v2 student (`lite/model3d.py`) is driven by posed FLAME vertices, not by
LivePortrait's keypoints, so v1's `tools/render_video.py` cannot feed it.  This
uses the teammate's MediaPipe sender for per-frame motion:

    frame -> MediaPipe Face Landmarker -> 52 ARKit blendshapes + 6-dof pose
          -> ArkitToFlame (fitted map) -> FLAME expression / jaw / eye / global
          -> FLAME(shape) -> 5023 vertices -> the 21 keypoint indices
          -> rotate into camera space, exactly as tools/gaga_keypoints.py does

The reference can be either:
  --avatar <id>        one of the 275 pre-tracked identities used in training,
                        which is also how a live call works: the avatar is
                        built once in the lobby and then driven by whoever
                        speaks.
  --track-ref <image | 'video'>
                        the actual person: run GAGAvatar_track live on a
                        supplied photo, or on the driving video's selected
                        reference frame. Correction of an earlier claim in this file --
                        GAGAvatar_track IS present on this machine
                        (third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track,
                        assets included) and was simply never exercised. One
                        call costs ~60s; GAGAvatarRenderer caches the result
                        by image hash, so repeats are free.

Runs in SemFace's python 3.11 venv, which has mediapipe, pytorch3d and the
FLAME model:

    CUDA_VISIBLE_DEVICES=0 /mnt/pasindu_drive/semface/.venv-train/bin/python \
        tools/video_to_kp.py --video matric_comparison.mp4 \
        --avatar 2bfa5a843fcc16e83a85ed7b7d1b83dc20a2a842 --out drive.npz

    # or, to render as the actual person in the video:
    CUDA_VISIBLE_DEVICES=0 /mnt/pasindu_drive/semface/.venv-train/bin/python \
        tools/video_to_kp.py --video my_video.mp4 \
        --track-ref video --out drive_self.npz

Writes: keypoints (n,21,3), rotation (n,3,3), kp_source (1,21,3),
rot_source (1,3,3), ref_rgb (512,512,3 uint8), plus the tracker's own
blend/pose and a face mask, so stage 2 needs none of this machinery.
"""
import argparse
import fcntl
import json
import os
import sys
import time
from itertools import count, islice
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lite.expression import expression_code, facial_landmarks

SEMFACE = "/mnt/pasindu_drive/semface"
RAST = os.path.join(SEMFACE, "third_party", "diff-gaussian-rasterization-32d",
                    "build", "lib.linux-x86_64-cpython-311")
for p in (SEMFACE, os.path.join(SEMFACE, "third_party", "GAGAvatar"), RAST):
    if p not in sys.path:
        sys.path.insert(0, p)

TRACKED = "/mnt/pasindu_drive/semface_data/refiner_tracked"
KP_INDICES = "/mnt/pasindu_drive/gaga_data/kp_indices.json"
# The newest fitted ARKit->FLAME map. The hand-made default moves only the jaw
# and eyes, so without this the face would hold one expression throughout.
MAP = os.path.join(SEMFACE, "weights", "arkit_to_flame", "gagavatar_synth_v3d.npz")


def find_avatar(name):
    """Accept a bare id, a split/id, or a path to the .pt."""
    if os.path.isfile(name):
        return name
    for split in ("holdout", "ffhq_val", "ffhq_train"):
        p = os.path.join(TRACKED, split, name + ".pt")
        if os.path.isfile(p):
            return p
    raise SystemExit(f"no tracked avatar {name!r} under {TRACKED}")


def track_reference(renderer, rgb):
    """Run GAGAvatar_track on a real RGB image and return a tracked dict in
    the same shape find_avatar's .pt files are: shapecode, transform_matrix,
    image. Correcting an earlier claim in this file: GAGAvatar_track is
    present on this machine (third_party/GAGAvatar/gagavatar/libs/
    GAGAvatar_track, with its assets), it was just never exercised. One call
    costs ~60s uncached; GAGAvatarRenderer caches by image hash afterwards."""
    cache = Path(renderer.cfg.track_cache or CACHE / "gagavatar_track.pt")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a") as lock:        # one lock per cache file
        fcntl.flock(lock, fcntl.LOCK_EX)
        tracked, dt, cached = renderer.track(rgb)
    print(f"  tracked the reference image in {dt:.1f}s"
          f"{' (from cache)' if cached else ''}")
    return tracked


CACHE = Path.home() / ".cache" / "lightweight-model"
MATTE_MODEL = CACHE / "selfie_multiclass_256x256.tflite"


def reference_features(rgb, result, blink_indices, jaw_index):
    """Score sharpness on a fixed-scale face crop and prefer a neutral pose."""
    import cv2

    h, w = rgb.shape[:2]
    landmarks = result.landmarks[:, :2] * (w, h)
    lo = np.maximum(np.floor(landmarks.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.ceil(landmarks.max(axis=0)).astype(int), (w, h))
    x0, y0 = lo
    x1, y1 = hi
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    crop = cv2.resize(rgb[y0:y1, x0:x1], (128, 128), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    sharp = np.log1p(cv2.Laplacian(grey, cv2.CV_64F).var())
    yaw, pitch, roll = np.abs(result.raw_pose[:3])
    blink = result.raw_blend[blink_indices].max()
    jaw = result.raw_blend[jaw_index]
    return sharp - yaw / 13 - pitch / 22 - roll / 30 - 2 * blink - jaw


def matte_reference(rgb, model_path):
    """Suppress confident background on the tracked crop, with a soft boundary."""
    import mediapipe as mp

    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        output_confidence_masks=True,
    )
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as segmenter:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        masks = segmenter.segment(image).confidence_masks
        if len(masks) != 6:
            raise ValueError("expected the six-class MediaPipe selfie segmentation model")
        background = masks[0].numpy_view().reshape(rgb.shape[:2]).copy()

    alpha = np.clip((0.90 - background) / 0.48, 0, 1)
    foreground = np.any(rgb > 8, axis=2)
    if (not np.isfinite(alpha).all() or not foreground.any()
            or alpha[foreground].mean() < 0.70):
        print("reference matte rejected: too much of the tracked portrait would be removed")
        return rgb
    return np.rint(rgb * alpha[..., None]).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--avatar",
                    help="tracked identity id, or a path to its .pt")
    ap.add_argument("--track-ref",
                    help="an image path, or 'video' to use the driving "
                         "video's automatically selected reference: run GAGAvatar_track "
                         "live instead of loading a pre-tracked avatar, so "
                         "the render uses the actual person in the frame. "
                         "Exactly one of --avatar / --track-ref is required.")
    ap.add_argument("--ref-frame", type=int, help="force a zero-based frame with --track-ref video")
    ap.add_argument("--ref-matte-model", type=Path, default=MATTE_MODEL,
                    help="local MediaPipe selfie_multiclass_256x256 model")
    ap.add_argument("--no-ref-matte", action="store_true",
                    help="keep the original GAGAvatar reference cutout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-placement", action="store_true",
                    help="save six normalized camera points per frame for receiver compositing")
    ap.add_argument("--save-real-lips", action="store_true",
                    help="save source inner-lip landmarks in pixel coordinates for real-video training")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--track-cache", type=Path, default=CACHE / "gagavatar_track.pt",
                    help="GAGAvatar_track cache file (default: the shared one, now ~2 GB and loaded/saved whole on "
                         "every call; give a per-video file to skip that)")
    ap.add_argument("--map", default=MAP)
    ap.add_argument("--ablation-blur", type=float, default=0.,
                    help="Gaussian sigma in source pixels for an ablation tracking stress test")
    ap.add_argument("--semface-ablation", type=Path,
                    help="also write matched v3c_raw, v3c_cal and v3c_lips drives here")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-smooth", action="store_true",
                    help="skip the tracker's One-Euro filters (raw blendshapes)")
    ap.add_argument("--tracking-v22", action="store_true", help="calibrate expressions from face geometry per shot")
    ap.add_argument("--enhance-tracking", action="store_true", help="adaptive preprocessing of the tracking copy only")
    args = ap.parse_args()
    if bool(args.avatar) == bool(args.track_ref):
        raise SystemExit("pass exactly one of --avatar or --track-ref")

    if args.max_frames < 0:
        ap.error("--max-frames must be nonnegative")
    if args.ref_frame is not None and (args.track_ref != "video" or args.ref_frame < 0):
        ap.error("--ref-frame requires --track-ref video and a nonnegative frame index")
    if not np.isfinite(args.ablation_blur) or args.ablation_blur < 0:
        ap.error("--ablation-blur must be finite and nonnegative")
    if args.ablation_blur and not args.semface_ablation:
        ap.error("--ablation-blur requires --semface-ablation")
    if args.semface_ablation and (args.tracking_v22 or args.enhance_tracking):
        ap.error("--semface-ablation requires the standard tracking path")
    apply_matte = bool(args.track_ref) and not args.no_ref_matte
    if apply_matte and not args.ref_matte_model.is_file():
        ap.error(f"reference matte model missing: {args.ref_matte_model}. "
                 "See TRAINING.md, specify --ref-matte-model, or use --no-ref-matte.")

    import cv2
    import torch
    from semface.code.channels import ARKIT_52
    from semface.render.gagavatar import FOCAL, GAGAvatarRenderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from semface.code.arkit_to_flame import ArkitToFlame

    # ---- the driving signal -------------------------------------------------
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    print(f"{args.video}: {fps:.2f} fps; frame limit {args.max_frames or 'none'}")

    # VIDEO mode, not live_stream: a file has no real-time deadline, and
    # live_stream drops frames to keep up, which would silently shorten the clip.
    tracker = MediaPipeTracker(mode="video", smoothing=not args.no_smooth)

    blink_indices = [ARKIT_52.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    jaw_index = ARKIT_52.index("jawOpen")
    candidates = []
    sample_step = max(1, round(fps / 8))
    blends, poses, face = [], [], []
    from lite.face_tracking import FaceInput, refine
    adaptive = args.tracking_v22 or args.enhance_tracking
    processor = FaceInput() if adaptive else None
    measurements, cuts, quality, flags, overhead = [], [], [], [], []
    source_lips = []
    if args.semface_ablation:
        from tools.semface_ablation import sender_variants, source_aperture
        lip_tracks, aperture = [], []
    placement = []
    if args.save_placement:
        from lite.scene3d import camera_placement
    inner_lips = [78, 82, 13, 312, 308, 317, 14, 87]
    t_track = []
    indices = islice(count(), args.max_frames) if args.max_frames else count()
    for i in indices:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        source = rgb
        if args.ablation_blur:
            source = cv2.GaussianBlur(rgb, (0, 0), args.ablation_blur)
        if adaptive:
            source, cut, q, flag = processor.prepare(rgb, args.enhance_tracking)
            if cut:
                tracker.reset()
            cuts.append(cut)
            quality.append(q)
            flags.append(flag)
        start = time.perf_counter()
        result = tracker.process(source, int(round(1000.0 * i / fps)))
        stop = time.perf_counter()
        if adaptive:
            measurements.append(processor.measure(result, tracker.last_lips, rgb.shape))
            overhead.append(1000*(start-t0+time.perf_counter()-stop))
        if args.save_placement:
            placement.append(camera_placement(result))
        if args.save_real_lips:
            coordinates = np.full((len(inner_lips), 2), np.nan, dtype=np.float32)
            if result.landmarks is not None and not result.code.no_face:
                height, width = rgb.shape[:2]
                coordinates[:] = result.landmarks[inner_lips, :2] * (width, height)
            source_lips.append(coordinates)
        if args.semface_ablation:
            lips = tracker.last_lips
            lip_tracks.append(lips.copy() if lips is not None else np.full((21, 2), np.nan))
            aperture.append(source_aperture(result.landmarks, rgb.shape[1], rgb.shape[0]))
        code = result.code
        t_track.append((time.perf_counter() - t0) * 1e3)
        blends.append(code.blend)
        poses.append(code.pose)
        face.append(not code.no_face)
        if args.track_ref == "video":
            if i == args.ref_frame:
                candidates.append((0.0, i, rgb))
            elif args.ref_frame is None and result.landmarks is not None and not code.no_face and (
                not candidates or (i < 2 * fps and i % sample_step == 0)
            ):
                score = reference_features(rgb, result, blink_indices, jaw_index)
                if score is not None:
                    candidates.append((score, i, rgb))
    cap.release()
    tracker.close()

    if not any(face):
        raise SystemExit("no face detected in the decoded driving frames")
    if args.track_ref == "video" and not candidates:
        raise SystemExit("no usable reference frame found within the decoded frames")

    blend = np.stack(blends).astype(np.float32)
    pose = np.stack(poses).astype(np.float32)
    face = np.asarray(face, bool)
    n = len(blend)
    t_track = np.asarray(t_track)
    print(f"tracked {n} frames; {100*face.mean():.1f}% with a face; "
          f"{np.median(t_track):.1f} ms/frame median, {np.percentile(t_track,95):.1f} p95")
    print(f"  yaw {pose[face,0].min():+.1f} to {pose[face,0].max():+.1f} deg, "
          f"pitch {pose[face,1].min():+.1f} to {pose[face,1].max():+.1f}")

    # ---- ARKit -> FLAME -----------------------------------------------------
    if os.path.isfile(args.map):
        a2f = ArkitToFlame.load(args.map)
        print(f"map: {os.path.basename(args.map)}")
    else:
        a2f = ArkitToFlame.default()
        print("map: hand-made default (jaw and eyes only -- expressions will be flat)")
    extra = {}
    if adaptive:
        extra = dict(geometry=np.asarray(measurements), quality=np.asarray(quality),
                     scene_cut=np.asarray(cuts), preprocess=np.asarray(flags),
                     original_blend=blend, original_pose=pose, tracking_ms=np.asarray(t_track))
        start = time.perf_counter()
        if args.tracking_v22:
            blend, pose, delta = refine(blend, pose, face, extra["geometry"], extra["quality"],
                                        extra["scene_cut"], ARKIT_52, fps, not args.no_smooth)
        post = 1000*(time.perf_counter()-start)/n
        extra["extra_ms"] = np.asarray(overhead)+post
        print(f"enhanced {np.count_nonzero(flags)}/{n}, cuts {sum(cuts)}, "
              f"extra ms median/p95 {np.percentile(extra['extra_ms'], [50,95])}")
    fl = a2f(blend, pose)
    if args.tracking_v22:
        extra["original_jaw"] = a2f(extra["original_blend"], extra["original_pose"])["jaw_pose"]
        fl["jaw_pose"][:,0] += np.minimum(delta, np.maximum(0, .38-fl["jaw_pose"][:,0]))

    drives = [(Path(args.out), blend, fl)]
    if args.semface_ablation:
        weights = Path(SEMFACE) / "weights"
        v3c = ArkitToFlame.load(weights / "arkit_to_flame/gagavatar_synth_v3c.npz")
        calibrated, corrected, neutral, correction_ms = sender_variants(
            blend, pose, face, np.stack(lip_tracks), fps, weights / "lip_refine.npz")
        extra.update(source_aperture=np.stack(aperture), neutral_frames=neutral,
                     lip_correction_ms=correction_ms, ablation_blur=args.ablation_blur)
        for label, motion in (("v3c_raw", blend), ("v3c_cal", calibrated), ("v3c_lips", corrected)):
            output = args.semface_ablation / (Path(args.out).stem + "-" + label + ".npz")
            drives.append((output, motion, v3c(motion, pose)))
        print("lip correction only, median/p95 ms",
              np.percentile(correction_ms, (50, 95)).round(3))

    # ---- FLAME -> keypoints, the same path tools/gaga_keypoints.py takes ----
    r = GAGAvatarRenderer(device=args.device, fp16=True, track_cache=args.track_cache)
    r.load()
    dev = r.device
    if args.track_ref:
        if args.track_ref == "video":
            for _, frame_index, rgb in sorted(candidates, key=lambda item: -item[0])[:3]:
                try:
                    tracked = track_reference(r, rgb)
                except ValueError as exc:
                    if "found no face" not in str(exc):
                        raise
                    print(f"reference frame {frame_index} rejected: {exc}")
                    continue
                break
            else:
                raise SystemExit("GAGAvatar_track rejected the reference candidates")
            avatar_label = f"tracked:{os.path.basename(args.video)}#{frame_index}"
            print(f"selected reference frame {frame_index} ({frame_index / fps:.2f} s)")
        else:
            bgr0 = cv2.imread(args.track_ref)
            if bgr0 is None:
                raise SystemExit(f"could not read image {args.track_ref}")
            ref_src_rgb = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
            avatar_label = f"tracked:{os.path.basename(args.track_ref)}"
            tracked = track_reference(r, ref_src_rgb)
    else:
        tracked = torch.load(find_avatar(args.avatar), map_location="cpu",
                             weights_only=False)
        avatar_label = os.path.basename(find_avatar(args.avatar))
    av = r.build_from_tracked(tracked)
    st = av.state
    shape = st["shape"].to(dev)
    base = st["base_transform"].to(dev).float()
    kp_idx = torch.as_tensor(json.load(open(KP_INDICES))["indices"],
                             dtype=torch.long, device=dev)

    def posed(sh, exp, jaw, eye, glob, cam):
        with torch.no_grad():
            p = torch.cat([torch.zeros_like(jaw), jaw], dim=-1)
            pts = r.flame(shape_params=sh, pose_params=p,
                          expression_params=exp, eye_pose_params=eye).float()
            k = pts[:, kp_idx]
            rot = r._emoca_to_p3d(glob)[:, :3, :3].float()
            t = cam[:, :3, 3] if cam.shape[-1] == 4 else torch.zeros(1, 3, device=dev)
            landmarks = facial_landmarks(r.flame, pts, rot, t, FOCAL)
            return torch.einsum("bij,bkj->bki", rot, k) + t[:, None, :], rot, landmarks

    def T(a, sl):
        return torch.from_numpy(np.asarray(a[sl], np.float32)).to(dev)

    n_exp = fl["expression"].shape[1]
    zero_e = torch.zeros(1, n_exp, device=dev)
    zero_3 = torch.zeros(1, 3, device=dev)
    zero_6 = torch.zeros(1, 6, device=dev)
    ks, rs, _ = posed(shape, zero_e, zero_3, zero_6, zero_3, base)

    ref = np.asarray(tracked["image"])
    if ref.shape[0] == 3:
        ref = ref.transpose(1, 2, 0)
    if ref.max() <= 1.5:
        ref = ref * 255.0
    ref = np.clip(ref, 0, 255).astype(np.uint8)
    if apply_matte:
        ref = matte_reference(ref, args.ref_matte_model)

    if args.save_real_lips:
        extra["source_lips_px"] = np.stack(source_lips)
    if args.save_placement:
        extra["placement"] = np.stack(placement)
    for output, motion, params in drives:
        output.parent.mkdir(parents=True, exist_ok=True)
        kps, rots, face_points = [], [], []
        B = 32
        for lo in range(0, n, B):
            sl = slice(lo, min(lo + B, n))
            m = sl.stop - sl.start
            k, rot, landmarks = posed(shape.expand(m, *shape.shape[1:]),
                           T(params["expression"], sl), T(params["jaw_pose"], sl),
                           T(params["eye_pose"], sl), T(params["global_pose"], sl),
                           base.expand(m, *base.shape[1:]))
            kps.append(k.cpu().numpy())
            rots.append(rot.cpu().numpy())
            face_points.append(landmarks.cpu().numpy())

        np.savez_compressed(
            output,
            **extra,
            keypoints=np.concatenate(kps).astype(np.float32),
            face_landmarks=np.concatenate(face_points).astype(np.float32),
            expression_code=expression_code(params),
            rotation=np.concatenate(rots).astype(np.float32),
            kp_source=ks.cpu().numpy().astype(np.float32),
            rot_source=rs.cpu().numpy().astype(np.float32),
            ref_rgb=ref, blend=motion, pose=pose, face=face,
            fps=np.float32(fps),
            avatar=np.array(avatar_label),
            video=np.array(os.path.basename(args.video)),
            track_ms_median=np.float32(np.median(t_track)),
        )
        print(f"wrote {output}: {n} frames, keypoints {(n, len(kp_idx), 3)}, ref {ref.shape}")


if __name__ == "__main__":
    main()
