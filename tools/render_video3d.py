# coding: utf-8
"""Stage 2: drive the v2 student from a video's keypoints and write an MP4.

Takes what `tools/video_to_kp.py` wrote -- per-frame posed FLAME keypoints, the
reference avatar's own keypoints, and the reference image -- and runs
`LiteRenderer3D` over it.  v1's `tools/render_video.py` cannot do this: it
drives LivePortrait keypoints through a different model.

    /home/pasindu/lite-venv/bin/python -I tools/render_video3d.py \
        --kp drive.npz --checkpoint .../best.pt --out out.mp4 [--side-by-side]

The reference is encoded once and the per-frame cost is the student alone, so
the frame rate printed here is the receiver's, not an endpoint's.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from lite.expression import architecture_options, EXPRESSION_SIZE, FACE_LANDMARKS
from lite.model3d import LiteRenderer3D  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", required=True, help="npz from tools/video_to_kp.py")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--size", type=int, default=0,
                    help="square export size per panel; 0 = checkpoint size")
    canvas = ap.add_mutually_exclusive_group()
    canvas.add_argument("--output-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="export canvas per panel, preserving portrait aspect ratio")
    canvas.add_argument("--match-source", metavar="VIDEO",
                        help="export a canvas matching this video's dimensions")
    ap.add_argument("--ref-size", type=int, help="override the checkpoint reference size")
    ap.add_argument("--fps", type=float, default=0.0, help="0 = the clip's own")
    ap.add_argument("--side-by-side", action="store_true",
                    help="reference on the left, render on the right")
    ap.add_argument("--cuda-graph", action="store_true", help="replay the per-frame renderer as a CUDA Graph")
    ap.add_argument("--codec", choices=("mp4v", "FFV1"), default="mp4v")
    ap.add_argument("--fast-context", action="store_true", help="fuse and preconvert FP16 context convolutions")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--background", help="cached room image for receiver compositing")
    ap.add_argument("--placement", help="legacy drive placement array from prepare_scene3d.py")
    ap.add_argument("--body-plate", action="store_true",
                    help="--background keeps the caller's torso (prepare_scene3d.py --keep-body): "
                         "fade the render out below the chin instead of extending it")
    ap.add_argument("--cuda-composite", action="store_true",
                    help="composite a cached body plate on CUDA")
    ap.add_argument("--torso-layer", help="premultiplied RGBA torso from prepare_torso3d.py")
    ap.add_argument("--shoulders", help="normalized shoulder offsets from prepare_torso3d.py")
    ap.add_argument("--reference-mode", choices=("neural", "detail", "warp", "static"),
                    default="neural", help="low-yaw detail transfer or reference baseline")
    ap.add_argument("--face-branches", choices=("all", "off", "mouth", "eyes"), default="all",
                    help="ablate learned residuals on a three-branch checkpoint")
    args = ap.parse_args()
    if args.cuda_composite and (not args.background or not args.body_plate):
        ap.error("--cuda-composite requires --background and --body-plate")
    if bool(args.torso_layer) != bool(args.shoulders) or (args.shoulders and not args.cuda_composite):
        ap.error("--torso-layer and --shoulders must be used together with --cuda-composite")

    import cv2

    z = np.load(args.kp, allow_pickle=True)
    kp = z["keypoints"]
    rot = z["rotation"]
    kp_s = z["kp_source"]
    rot_s = z["rot_source"]
    ref_rgb = z["ref_rgb"]
    face = z["face"] if "face" in z else np.ones(len(kp), bool)
    fps = float(args.fps or z["fps"])
    n = len(kp)
    print(f"{n} frames from {str(z['video'])}, avatar {str(z['avatar'])}, "
          f"{100*face.mean():.0f}% with a face")

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    preset = ck["preset"]
    targs = ck.get("args") or {}
    trained = int(targs.get("size", 256))
    ref_size = int(targs.get("ref_size", 256))
    if args.ref_size is not None and args.ref_size != ref_size:
        ap.error(f"this checkpoint expects a {ref_size}px reference")
    width, height = args.output_size or (args.size or trained,) * 2
    if args.size and (args.output_size or args.match_source):
        ap.error("--size cannot be combined with --output-size or --match-source")
    if args.match_source:
        source = cv2.VideoCapture(args.match_source)
        width = int(source.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source.release()
    background = None
    if args.background:
        from lite.scene3d import PLACEMENT_SHAPE, compose_scene


        if args.match_source or args.size or args.output_size or args.side_by_side:
            ap.error("--background determines canvas size and writes a single panel")
        background = cv2.imread(args.background)
        if background is None:
            ap.error("cannot decode background image")
        height, width = background.shape[:2]
        placement = np.load(args.placement) if args.placement else z.get("placement")
        if placement is None or placement.shape != (n, *PLACEMENT_SHAPE):
            ap.error("missing or mismatched placement. Use --save-placement or --placement.")
        flame_points = z["face_landmarks"]
    elif args.placement or args.body_plate:
        ap.error("--placement and --body-plate require --background")
    if min(width, height) < 2 or width % 2 or height % 2:
        ap.error("export canvas dimensions must be positive even integers")
    upscale = trained // ref_size
    dev = args.device
    gpu_scene = None
    if args.cuda_composite:
        from lite.scene3d_cuda import CudaBodyPlate

        torso = None
        if args.torso_layer:
            torso = cv2.imread(args.torso_layer, cv2.IMREAD_UNCHANGED)
            if torso is None or torso.shape != (height, width, 4):
                ap.error("torso layer must be BGRA and match the room image")
            torso = cv2.cvtColor(torso, cv2.COLOR_BGRA2RGBA)
        shoulders = np.load(args.shoulders) if args.shoulders else None
        if shoulders is not None and (shoulders.shape != (n, 2, 2) or not np.isfinite(shoulders).all()):
            ap.error("shoulder offsets must be finite with shape (frames, 2, 2)")
        gpu_scene = CudaBodyPlate(background, dev, trained, torso)
    arch = architecture_options(targs)
    num_kp = targs.get("num_kp", 21)
    if targs.get("eyelid_kp") and kp.shape[1] == 37:
        from lite.eyelids import extend_sample
        meta = dict(kp_source=kp_s, keypoints=kp, rotation=rot,
                    rot_source=rot_s, expression=z["expression_code"])
        extend_sample(meta)
        kp_s, kp = meta["kp_source"], meta["keypoints"]
    if kp.shape[1] != num_kp:
        ap.error(f"--kp has {kp.shape[1]}-dim keypoints but this checkpoint was "
                 f"trained with num_kp={num_kp}; regenerate with tools/video_to_kp.py "
                 f"against the matching kp_indices.json")
    model = LiteRenderer3D(preset=preset, num_kp=num_kp, upscale=upscale,
                           flow_refine=targs.get("flow_refine", "none"),
                           max_shift_px=targs.get("max_shift_px", 2.0), **arch).to(dev).eval()
    model.load_state_dict(ck["model"])
    if args.fast_context:
        if not args.fp16:
            ap.error("--fast-context requires FP16")
        model.optimize_context()
    if args.face_branches != "all":
        if not arch["separate_face_features"]:
            ap.error("branch ablation requires a three-branch checkpoint")
        active = {"off": (), "mouth": (2,), "eyes": (0, 1)}[args.face_branches]
        model.generator.active_face_branches = tuple(i if i in active else None for i in range(3))
    # The architecture is read from the checkpoint rather than defaulted, so a
    # model trained with a flow head cannot be silently scored without one.
    print(f"preset {preset}, num_kp {num_kp}, native {trained}×{trained}, "
          f"export {width}×{height} per panel, step {ck.get('step', '?')}")

    mu = torch.as_tensor(np.asarray(ck["kp_mean"])).float().to(dev)
    sd = torch.as_tensor(np.asarray(ck["kp_std"])).float().to(dev)
    conditions = {}
    for enabled, field, name, shape in (
        ((arch["direct_expression"] or arch["personal_basis"]), "blend", "blend", (n, 52)),
        (arch["expression_film"], "expression_code", "expression", (n, EXPRESSION_SIZE)),
        (arch["anatomical_heatmaps"], "face_landmarks", "landmarks", (n, len(FACE_LANDMARKS), 2)),
    ):
        if enabled:
            if field not in z or z[field].shape != shape or not np.isfinite(z[field]).all():
                ap.error(f"checkpoint requires {field} with shape {shape}. Regenerate the driving NPZ.")
            conditions[name] = torch.as_tensor(z[field], device=dev).float()

    image_ref_size = 512 if arch["native_reference_detail"] else ref_size
    ref = cv2.resize(ref_rgb, (image_ref_size, image_ref_size),
                     interpolation=cv2.INTER_AREA)
    # [0, 1], matching train3d.GagaSet, which divides by 255. Getting this
    # wrong does not error -- it just renders a washed-out blob.
    ref_t = torch.from_numpy(ref).permute(2, 0, 1).float().div_(255.0)[None].to(dev)

    x_s = ((torch.from_numpy(kp_s[0]).float().to(dev) - mu) / sd)[None]
    R_s = torch.from_numpy(rot_s[0]).float().to(dev)[None]
    one = torch.ones(1, device=dev)

    reference_mode = args.reference_mode
    if reference_mode != "neural":
        from lite.reference_detail import transfer_detail, warped_reference

        native = cv2.resize(ref_rgb, (trained, trained), interpolation=cv2.INTER_AREA)
        native_ref = torch.as_tensor(native, device=dev).permute(2, 0, 1)[None].float() / 255
        if reference_mode == "detail":
            if "landmarks" not in conditions or "pose" not in z:
                ap.error("detail transfer requires face landmarks and yaw")
            import re

            match = re.search(r"#(\d+)$", str(z["avatar"]))
            anchor = int(match.group(1)) if match else None
            yaw = np.asarray(z["pose"][:, 0])
            if not np.isfinite(yaw).all():
                ap.error("detail transfer requires finite yaw")
            reference_yaw = yaw[anchor] if anchor is not None and anchor < len(yaw) else 0.0
            gate = np.clip((17 - np.abs(yaw-reference_yaw)) / 12, 0, 1)
            gate = gate * gate * (3 - 2 * gate)
            conditions["yaw_weight"] = torch.as_tensor(gate[:, None], device=dev).float()

    def render(x_d, R_d, current):
        if reference_mode == "static":
            return native_ref
        inputs = {key: value for key, value in current.items() if key != "yaw_weight"}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.fp16,
                                cache_enabled=False):
            output = model(call["pyramid"], x_s, x_d, R_s, R_d, one, one,
                           ref=call, return_aux=reference_mode != "neural", **inputs)
        if reference_mode == "neural":
            return output
        frame, motion = output
        warped = warped_reference(native_ref, motion)
        if reference_mode == "warp":
            return warped
        return transfer_detail(frame.float(), warped, motion["occlusion"][0],
                               current["landmarks"], current["yaw_weight"])

    with torch.cuda.device(dev):
        call = model.prepare_call(ref_t, x_s)
        graph = None
        if args.cuda_graph and face.any() and reference_mode != "static":
            static_kp, static_rot = x_s.clone(), R_s.clone()
            static_conditions = {key: value[:1].clone() for key, value in conditions.items()}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    render(static_kp, static_rot, static_conditions)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_out = render(static_kp, static_rot, static_conditions)

    output_width = width * 2 if args.side_by_side else width
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*args.codec), fps,
                         (output_width, height))
    if not vw.isOpened():
        raise SystemExit(f"cannot open {args.out} for writing")

    def fit_panel(rgb):
        side = min(width, height)
        if rgb.shape[:2] != (side, side):
            rgb = cv2.resize(rgb, (side, side), interpolation=(
                cv2.INTER_AREA if side < rgb.shape[0] else cv2.INTER_CUBIC))
        if width == height:
            return rgb
        x, y = (width - side) // 2, (height - side) // 2
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[y:y+side, x:x+side] = rgb
        return canvas

    left = cv2.resize(ref_rgb, (trained, trained), interpolation=cv2.INTER_AREA)
    reference_panel = fit_panel(ref_rgb) if args.side_by_side else None
    times = []
    last = None
    cuts = z["scene_cut"] if "scene_cut" in z else None
    missing = 0
    scene_times = []
    fallback = 0
    consecutive_fallback = 0
    last_scene = background
    quality = z.get("quality") if background is not None else None
    export_started = time.perf_counter()
    for i in range(n):
        if cuts is not None and cuts[i]:
            last = None
            last_scene = background
            consecutive_fallback = 0
        missing = 0 if face[i] else missing+1
        if not face[i]:
            # No face this frame: hold the previous render rather than drive the
            # model with a stale or zeroed code, which would snap the head.
            frame = last if last is not None else left
            if cuts is not None and missing > .25*fps:
                mix = min(1., (missing/fps-.25)/.25)
                frame = cv2.addWeighted(frame, 1-mix, left, mix, 0)
        else:
            x_d = ((torch.from_numpy(kp[i]).float().to(dev) - mu) / sd)[None]
            R_d = torch.from_numpy(rot[i]).float().to(dev)[None]
            current = {key: value[i:i+1] for key, value in conditions.items()}
            if graph is not None:
                static_kp.copy_(x_d)
                static_rot.copy_(R_d)
                for key, value in current.items():
                    static_conditions[key].copy_(value)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            if graph is None:
                out = render(x_d, R_d, current)
            else:
                graph.replay()
                out = static_out
            torch.cuda.synchronize(dev)
            times.append((time.perf_counter() - t0) * 1e3)
            img = out[0] if isinstance(out, (tuple, list)) else out
            if gpu_scene is None:
                img = img.float().clamp(0, 1).mul(255.0)
                frame = img[0].permute(1, 2, 0).round().byte().cpu().numpy()
                last = frame
        if background is not None:
            start = time.perf_counter()
            result = None
            if face[i] and (quality is None or quality[i] >= .3):
                if gpu_scene is None:
                    result = compose_scene(background, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                           placement[i], flame_points[i], body=args.body_plate)
                else:
                    rgb = gpu_scene(img, placement[i], flame_points[i],
                                    None if shoulders is None else shoulders[i])
                    if rgb is not None:
                        result = rgb[0, [2, 1, 0]].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            if result is not None:
                last_scene = result
                consecutive_fallback = 0
                scene_times.append((time.perf_counter() - start) * 1000)
            else:
                fallback += 1
                consecutive_fallback += 1
                if consecutive_fallback > .25 * fps:
                    last_scene = background
            vw.write(last_scene)
            continue
        panel = fit_panel(frame)
        vw.write(cv2.cvtColor(
            np.hstack([reference_panel, panel]) if args.side_by_side else panel,
            cv2.COLOR_RGB2BGR))
    vw.release()
    export_elapsed = time.perf_counter() - export_started

    if background is not None:
        print(f"receiver composite: {len(scene_times)} blended, {fallback} fallback")
        if scene_times:
            print("composite median/p95 ms:", np.percentile(scene_times, [50, 95]))
    t = np.asarray(times)
    print(f"wrote {args.out}: {n} frames at {fps:.2f} playback fps "
          f"({n / export_elapsed:.1f} frames/s including frame preparation and encoding)")
    if t.size:
        print(f"student only: {np.median(t):.2f} ms median, {np.percentile(t,95):.2f} p95"
              f"  ({1000/np.median(t):.0f} fps median)")


if __name__ == "__main__":
    main()
