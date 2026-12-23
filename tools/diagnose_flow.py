# coding: utf-8
"""Find out WHY the eyes and mouth are soft: the warp, or the generator?

The generator warps all three pyramid levels with the SAME flow (lite/generator.py,
`forward`), and that flow is 64 x 64. `warp_with` bilinearly upsamples it to 128 and
256 on the fly. So the skip connections that carry the fine detail -- the whole reason
this architecture is 52x cheaper than regenerating it -- are resampled through a motion
field with no structure finer than 4 pixels at 256 px. An eyelid moving 2 px at 256 is
half a grid cell at 64.

That is a hypothesis, not a finding, and it is cheap to test. Four tests, in order of
how much they tell you per minute spent:

A. IDENTITY CONTROL. Drive the source with its own keypoints, so the flow is (almost)
   the identity. Bilinear upsampling of an identity flow is EXACT -- interpolating a
   linear ramp is exact, which tools/check_geometry.py verifies -- so the warp cannot
   blur anything here. Whatever softness remains is the generator and the occlusion
   masks, not the flow. This is the control that splits the hypothesis in two.

B. PURE IMAGE WARP. Warp the source *image* with the upsampled flow, no network at all.
   Shows what the warp alone costs in eye and lip detail. The companion test smooths the
   flow with a 3x3 blur first: if the result is unchanged, the flow carries no usable
   high-frequency content and a finer grid would buy nothing.

C. UPSAMPLING ERROR, IN PIXELS. The error of bilinear upsampling scales with the second
   derivative of what is being upsampled, so it concentrates wherever the flow bends --
   which is exactly the eyelids and the lips. Measured by halving and restoring one
   octave (64 -> 32 -> 64) and reporting the residual as a displacement in pixels at
   256 px. Because the error goes as h^2, the same figure at 64 -> 128 is about a
   quarter of it: that difference is what a 128 px flow would buy back.

D. UPSAMPLE-MODE SWEEP. Render the same checkpoint with the flow upsampled nearest,
   bilinear and bicubic. If the eye numbers move at all, flow resolution is a live
   constraint rather than a theoretical one.

    cd /home/pasindu
    ./lite-venv/bin/python -I "Lightweight model/tools/diagnose_flow.py" \\
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2/last.pt \\
        --dump-crops /mnt/pasindu_drive/diag

A warning about the numbers, learned the hard way: Laplacian variance over a box the
size of the eye box is dominated by skin, lashes and hair, and it read 93% of real
sharpness while the eyes were visibly soft. Every region figure here is also reported on
a TIGHT crop, and --dump-crops writes those crops magnified 6x so they can be looked at
rather than trusted. Look at them.
"""

import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

import cv2  # noqa: E402

from lite import generator as gen_mod  # noqa: E402
from lite.generator import warp_with  # noqa: E402
from lite.losses import RegionLoss  # noqa: E402
from lite.model import LiteRenderer  # noqa: E402


# ---------------------------------------------------------------- region boxes

def tight_boxes(boxes):
    """Shrink the measured boxes onto the features themselves, and split the eyes.

    lite/losses.py's boxes are the 5th-95th percentile of the landmarks plus 0.03 of
    padding, which is right for a loss -- it must not clip the feature on any frame --
    but far too generous for a sharpness reading. These keep the middle of each box and
    separate the two eyes, so a soft eye cannot hide behind the bridge of the nose.
    """
    out = {}
    if "eyes" in boxes:
        y0, y1, x0, x1 = boxes["eyes"]
        cy, hy = (y0 + y1) / 2, (y1 - y0) / 2
        ty0, ty1 = cy - 0.55 * hy, cy + 0.55 * hy
        xm = (x0 + x1) / 2
        out["eyeL"] = (ty0, ty1, x0 + 0.04, xm - 0.02)
        out["eyeR"] = (ty0, ty1, xm + 0.02, x1 - 0.04)
    if "mouth" in boxes:
        y0, y1, x0, x1 = boxes["mouth"]
        cy, hy = (y0 + y1) / 2, (y1 - y0) / 2
        cx, hx = (x0 + x1) / 2, (x1 - x0) / 2
        out["lips"] = (cy - 0.62 * hy, cy + 0.62 * hy, cx - 0.78 * hx, cx + 0.78 * hx)
    return out


def crop_box(img, box):
    y0, y1, x0, x1 = box
    h, w = img.shape[:2]
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def sharpness(x_uint8):
    g = cv2.cvtColor(x_uint8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def psnr(a_u8, b_u8):
    a = a_u8.astype(np.float32) / 255.
    b = b_u8.astype(np.float32) / 255.
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * float(np.log10(1.0 / mse))


def to_u8(t):
    x = t[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    return x.astype(np.uint8)


# ------------------------------------------------------- upsample-mode patching

@contextlib.contextmanager
def flow_upsample_mode(mode="bilinear", smooth=0, sample_mode="bilinear",
                       supersample=1):
    """Swap how `warp_with` resamples the flow and the features, for this block.

    GeneratorLite calls the module-level `warp_with`, so replacing that name on the
    module reaches every one of the three warps without touching the model.

    `sample_mode` is grid_sample's own interpolation -- the one that resamples the
    FEATURES, which test B shows is where the detail actually goes. `supersample`
    warps at that multiple of the feature resolution and area-downsamples back,
    which is the cheap stand-in for rendering at a higher resolution.
    """
    original = gen_mod.warp_with

    def patched(feature, deformation):
        _, h_f, w_f, _ = deformation.shape
        _, _, h, w = feature.shape
        d = deformation
        if smooth:
            d = d.permute(0, 3, 1, 2)
            k = smooth | 1                      # odd kernel
            pad = k // 2
            d = F.avg_pool2d(F.pad(d, (pad,) * 4, mode="replicate"), k, stride=1)
            d = d.permute(0, 2, 3, 1)
        th, tw = h * supersample, w * supersample
        if (h_f, w_f) != (th, tw):
            d = d.permute(0, 3, 1, 2)
            if mode == "nearest":
                d = F.interpolate(d, size=(th, tw), mode="nearest")
            else:
                d = F.interpolate(d, size=(th, tw), mode=mode, align_corners=True)
            d = d.permute(0, 2, 3, 1)
        feat = feature
        if supersample > 1:
            feat = F.interpolate(feature, size=(th, tw), mode="bilinear",
                                 align_corners=True)
        out = F.grid_sample(feat, d, mode=sample_mode,
                            align_corners=gen_mod.ALIGN_CORNERS,
                            padding_mode="border")
        if supersample > 1:
            out = F.adaptive_avg_pool2d(out, (h, w))
        return out

    gen_mod.warp_with = patched
    try:
        yield
    finally:
        gen_mod.warp_with = original


# --------------------------------------------------------------- test C: error

def upsample_error_px(deformation, boxes, size=256):
    """Bilinear-upsampling error of the flow, as a displacement in pixels at `size`.

    Measured by removing one octave and restoring it: 64 -> 32 -> 64. The residual is
    what bilinear interpolation could not reconstruct at that scale. Bilinear error
    scales as h^2, so the 64 -> 128 figure the generator actually pays is about a
    quarter of this; both are reported.

    The flow is in normalised coordinates where the full width spans 2.0, so a
    normalised error e is e * size / 2 pixels.
    """
    d = deformation.permute(0, 3, 1, 2)                       # (B,2,64,64)
    g = d.shape[-1]
    down = F.interpolate(d, size=(g // 2, g // 2), mode="bilinear", align_corners=True)
    back = F.interpolate(down, size=(g, g), mode="bilinear", align_corners=True)
    err = (back - d).abs().sum(dim=1, keepdim=True)           # (B,1,64,64) normalised
    err_px = err * size / 2.0
    big = F.interpolate(err_px, size=(size, size), mode="bilinear", align_corners=True)
    m = big[0, 0].cpu().numpy()

    out = {"whole": float(m.mean())}
    for nm, box in boxes.items():
        out[nm] = float(crop_box(m[..., None], box).mean())
    return out


def resample_ladder(src_t, defo, boxes, src_u8, size):
    """How much eye/lip detail each resampling choice keeps, with no network at all.

    Test B shows the warp itself costs 30-45% of the detail in those regions, and test
    C shows the flow's resolution is not why. The remaining suspect is grid_sample's
    own interpolation: a warp lands on fractional coordinates, and bilinear resampling
    of a fractional shift is a low-pass filter. That is not fixed by a finer flow; it
    is fixed by better taps (bicubic) or, in principle, by resampling above the
    output rate and averaging down.

    A caveat on the 2x and 4x rows, which measurement showed and guessing would not
    have: they come out WORSE than 1x, and that is not a result about supersampling.
    The feature here is already at 256 px, so upsampling it bilinearly before the warp
    low-passes it first and the average-down cannot put back what is gone. These rows
    are an upper bound on what supersampling costs, not an estimate of what it buys.
    Testing that properly needs a source that is natively 512 px -- which is what
    stage 3 would supply, and is the reason this script cannot settle stage 3.

    Returns {label: {region: sharp% of source}}.
    """
    out = {}
    for label, sm, ss in (("bilinear  1x", "bilinear", 1),
                          ("bicubic   1x", "bicubic", 1),
                          ("bilinear  2x", "bilinear", 2),
                          ("bicubic   2x", "bicubic", 2),
                          ("bilinear  4x", "bilinear", 4)):
        with torch.no_grad(), flow_upsample_mode(sample_mode=sm, supersample=ss):
            w = gen_mod.warp_with(src_t, defo)
        wu = to_u8(w)
        out[label] = {nm: 100.0 * sharpness(crop_box(wu, box))
                      / max(sharpness(crop_box(src_u8, box)), 1e-6)
                      for nm, box in boxes.items()}
    return out


# ------------------------------------------------------------------ data access

def load_student(path, device):
    ck = torch.load(path, map_location="cpu")
    cfg = ck.get("config", {})
    m = LiteRenderer(width=cfg.get("width", 32), upscale=cfg.get("upscale", 1),
                     motion_block_expansion=cfg.get("motion_block_expansion", 32),
                     motion_num_blocks=cfg.get("motion_num_blocks", 4)).to(device).eval()
    own = m.state_dict()
    m.load_state_dict({k: v for k, v in ck["model"].items()
                       if k in own and own[k].shape == v.shape}, strict=False)
    return m, cfg, ck.get("step", "?")


def iter_pairs(data_root, size, device, max_videos, frames_per_video):
    """Yield (video, source tensor, source keypoints, per-frame driving list)."""
    split_path = os.path.join(data_root, "split.json")
    val = json.load(open(split_path))["val"]
    for vid in val[:max_videos]:
        cd = os.path.join(data_root, "clips", vid)
        src_dir = os.path.join(cd, "pairs", "src0000")
        npz = os.path.join(src_dir, "motion.npz")
        if not os.path.isfile(npz):
            continue
        d = np.load(npz)
        src = cv2.cvtColor(cv2.imread(os.path.join(src_dir, "source.jpg")),
                           cv2.COLOR_BGR2RGB)
        src = cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA)
        src_t = torch.from_numpy(src).permute(2, 0, 1)[None].float().to(device) / 255.
        x_s = torch.from_numpy(d["x_s"])[None].to(device)
        R_s = torch.from_numpy(d["R_s"])[None].to(device)
        sc_s = torch.tensor([[float(d["scale_s"])]], device=device)

        idx = d["driving_idx"]
        pick = np.linspace(0, len(idx) - 1,
                           min(frames_per_video, len(idx))).astype(int)
        frames = []
        for j in pick:
            fi = int(idx[j])
            real_p = os.path.join(cd, "frames", f"{fi:06d}.jpg")
            if not os.path.isfile(real_p):
                continue
            real = cv2.cvtColor(cv2.imread(real_p), cv2.COLOR_BGR2RGB)
            real = cv2.resize(real, (size, size), interpolation=cv2.INTER_AREA)
            frames.append({
                "real": real,
                "x_d": torch.from_numpy(d["x_d"][j])[None].to(device),
                "R_d": torch.from_numpy(d["R_d"][j])[None].to(device),
                "sc_d": torch.tensor([[float(d["scale_d"][j])]], device=device),
            })
        if frames:
            yield vid, src, src_t, x_s, R_s, sc_s, frames


# ------------------------------------------------------------------------ table

def mean_rows(acc):
    return {k: float(np.mean(v)) for k, v in acc.items()}


def add(acc, k, v):
    acc.setdefault(k, []).append(v)


def dump_crop(path, img_u8, box, scale=6):
    c = crop_box(img_u8, box)
    if c.size == 0:
        return
    c = cv2.resize(c, (c.shape[1] * scale, c.shape[0] * scale),
                   interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(path, cv2.cvtColor(c, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2/last.pt")
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-videos", type=int, default=8)
    ap.add_argument("--frames-per-video", type=int, default=8)
    ap.add_argument("--dump-crops", default=None,
                    help="directory for magnified eye/lip crops -- LOOK at these")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--skip-sweep", action="store_true",
                    help="skip test D (it renders the set three more times)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    loss_boxes = dict(RegionLoss.DEFAULT_BOXES)
    tb = tight_boxes(loss_boxes)
    all_boxes = dict(loss_boxes)
    all_boxes.update(tb)

    if not os.path.isfile(args.checkpoint):
        print(f"no checkpoint at {args.checkpoint}")
        return 2
    if not os.path.isfile(os.path.join(args.data_root, "split.json")):
        print(f"no split.json under {args.data_root}")
        return 2

    model, cfg, step = load_student(args.checkpoint, device)
    run = os.path.basename(os.path.dirname(args.checkpoint))

    print("=" * 78)
    print(f"FLOW DIAGNOSTICS  |  {run} step {step}  |  width {cfg.get('width')} "
          f"stage {cfg.get('stage')}")
    print(f"grid {model.dense_motion.grid_size} -> generator warps at 64/128/{args.size}")
    print("=" * 78, flush=True)

    if args.dump_crops:
        os.makedirs(args.dump_crops, exist_ok=True)

    A, B, Bs, C, E = {}, {}, {}, {}, {}
    norm = {}                      # test A: flow distance from identity
    n_frames = 0
    pairs = list(iter_pairs(args.data_root, args.size, device,
                            args.max_videos, args.frames_per_video))
    if not pairs:
        print("no usable val pairs found")
        return 2

    for vid, src_u8, src_t, x_s, R_s, sc_s, frames in pairs:
        # ---- Test A: identity control, once per video ------------------------
        with torch.no_grad():
            ident, mot_i = model.render(src_t, x_s, x_s, R_s, R_s, sc_s, sc_s,
                                        return_aux=True)
        ident_u8 = to_u8(ident)
        grid = model.dense_motion.coordinate_grid(
            mot_i["deformation"].dtype, mot_i["deformation"].device)[0, 0]
        off = (mot_i["deformation"][0] - grid).abs()
        add(norm, "identity_flow_px_mean", float(off.mean()) * args.size / 2)
        add(norm, "identity_flow_px_max", float(off.max()) * args.size / 2)
        add(A, "psnr_vs_source", psnr(ident_u8, src_u8))
        for nm, box in all_boxes.items():
            s_src = sharpness(crop_box(src_u8, box))
            add(A, f"{nm}:sharp%", 100.0 * sharpness(crop_box(ident_u8, box))
                / max(s_src, 1e-6))

        if args.dump_crops:
            for nm in tb:
                dump_crop(os.path.join(args.dump_crops, f"A_{vid}_{nm}_source.png"),
                          src_u8, tb[nm])
                dump_crop(os.path.join(args.dump_crops, f"A_{vid}_{nm}_identity.png"),
                          ident_u8, tb[nm])

        for fr in frames:
            n_frames += 1
            with torch.no_grad():
                pred, motion = model.render(src_t, x_s, fr["x_d"], R_s, fr["R_d"],
                                            sc_s, fr["sc_d"], return_aux=True)
            defo = motion["deformation"]

            # ---- Test B: warp the image itself, no network -------------------
            with torch.no_grad():
                warped = warp_with(src_t, defo)
                d_s = defo.permute(0, 3, 1, 2)
                d_s = F.avg_pool2d(F.pad(d_s, (1, 1, 1, 1), mode="replicate"),
                                   3, stride=1).permute(0, 2, 3, 1)
                warped_s = warp_with(src_t, d_s)
            w_u8, ws_u8 = to_u8(warped), to_u8(warped_s)
            for nm, box in all_boxes.items():
                s_src = max(sharpness(crop_box(src_u8, box)), 1e-6)
                add(B, f"{nm}:sharp%", 100.0 * sharpness(crop_box(w_u8, box)) / s_src)
                add(Bs, f"{nm}:sharp%", 100.0 * sharpness(crop_box(ws_u8, box)) / s_src)
            add(B, "psnr_vs_smoothed", psnr(w_u8, ws_u8))

            # ---- Test C: upsampling error in pixels --------------------------
            for k, v in upsample_error_px(defo, all_boxes, args.size).items():
                add(C, k, v)

            # ---- Test E: resampling ladder, pure image space -----------------
            for label, per_region in resample_ladder(src_t, defo, all_boxes,
                                                     src_u8, args.size).items():
                for nm, v in per_region.items():
                    add(E, f"{label}|{nm}", v)

            if args.dump_crops and n_frames <= len(pairs):
                pu8 = to_u8(pred)
                for nm in tb:
                    dump_crop(os.path.join(args.dump_crops,
                                           f"D_{vid}_{nm}_render.png"), pu8, tb[nm])
                    dump_crop(os.path.join(args.dump_crops,
                                           f"D_{vid}_{nm}_real.png"), fr["real"], tb[nm])

        print(f"  {vid}: {len(frames)} frames", flush=True)

    a, b, bs, c = mean_rows(A), mean_rows(B), mean_rows(Bs), mean_rows(C)
    nm_ = mean_rows(norm)
    order = ["eyes", "mouth", "eyeL", "eyeR", "lips"]
    order = [k for k in order if k in all_boxes]

    print()
    print("A. IDENTITY CONTROL -- source driven by its own keypoints")
    print("   the flow is the identity, whose upsampling is exact, so the warp")
    print("   cannot blur anything here. Sharpness is vs the SOURCE crop.")
    print(f"   flow offset from identity: mean {nm_['identity_flow_px_mean']:.3f} px, "
          f"max {nm_['identity_flow_px_max']:.2f} px (at {args.size} px)")
    print(f"   whole-frame PSNR vs source: {a['psnr_vs_source']:.2f} dB")
    print(f"   {'region':>8} {'sharp% of source':>18}")
    for k in order:
        print(f"   {k:>8} {a[f'{k}:sharp%']:18.1f}")

    print()
    print("B. PURE IMAGE WARP -- source image warped by the upsampled flow, no network")
    print(f"   {'region':>8} {'sharp% of src':>14} {'+3x3 smoothed flow':>20} "
          f"{'delta':>8}")
    for k in order:
        d = b[f"{k}:sharp%"] - bs[f"{k}:sharp%"]
        print(f"   {k:>8} {b[f'{k}:sharp%']:14.1f} {bs[f'{k}:sharp%']:20.1f} "
              f"{d:+8.1f}")
    print(f"   warped vs smoothed-warp PSNR: {b['psnr_vs_smoothed']:.2f} dB "
          f"(high = the flow has little fine structure to lose)")

    print()
    print("C. BILINEAR UPSAMPLING ERROR OF THE FLOW, in pixels at "
          f"{args.size} px")
    print("   measured over one octave (64->32->64); the 64->128 error the")
    print("   generator actually pays goes as h^2, so about a quarter of it")
    print(f"   {'region':>8} {'octave err px':>14} {'est. 64->128 px':>17}")
    for k in ["whole"] + order:
        if k in c:
            print(f"   {k:>8} {c[k]:14.3f} {c[k] / 4.0:17.3f}")

    e = mean_rows(E)
    print()
    print("E. RESAMPLING LADDER -- source image warped by the SAME flow, no network")
    print("   isolates grid_sample's own interpolation from the flow's resolution.")
    print("   the 2x/4x rows upsample an already-256px feature before warping, so")
    print("   they bound what supersampling COSTS, not what it would buy -- see the")
    print("   note in resample_ladder.")
    labels = ["bilinear  1x", "bicubic   1x", "bilinear  2x", "bicubic   2x",
              "bilinear  4x"]
    print(f"   {'resampling':>13}" + "".join(f" {k+' sh%':>12}" for k in order))
    for lab in labels:
        if f"{lab}|{order[0]}" not in e:
            continue
        print(f"   {lab:>13}"
              + "".join(f" {e[f'{lab}|{k}']:12.1f}" for k in order))
    print("   sharpness is % of the SOURCE crop: 100 would be a lossless warp")

    if not args.skip_sweep:
        print()
        print("D. FULL-RENDER SWEEP -- same weights, resampling changed underneath")
        sweep = {}
        combos = [("bilinear", "bilinear", 1), ("nearest", "bilinear", 1),
                  ("bicubic", "bilinear", 1), ("bilinear", "bicubic", 1),
                  ("bilinear", "bilinear", 2), ("bilinear", "bicubic", 2)]
        for flow_mode, sample_mode, ss in combos:
            mode = f"flow={flow_mode} feat={sample_mode} {ss}x"
            acc = {}
            with flow_upsample_mode(flow_mode, sample_mode=sample_mode,
                                    supersample=ss):
                for vid, src_u8, src_t, x_s, R_s, sc_s, frames in pairs:
                    for fr in frames:
                        with torch.no_grad():
                            pr = model.render(src_t, x_s, fr["x_d"], R_s, fr["R_d"],
                                              sc_s, fr["sc_d"])
                        p = to_u8(pr)
                        add(acc, "psnr", psnr(p, fr["real"]))
                        for nm, box in all_boxes.items():
                            s_real = max(sharpness(crop_box(fr["real"], box)), 1e-6)
                            add(acc, f"{nm}:sharp%",
                                100.0 * sharpness(crop_box(p, box)) / s_real)
            sweep[mode] = mean_rows(acc)
            print(f"   {mode} done", flush=True)
        print(f"   {'mode':>32} {'PSNR':>7}"
              + "".join(f" {k+' sh%':>12}" for k in order))
        for mode, v in sweep.items():
            print(f"   {mode:>32} {v['psnr']:7.2f}"
                  + "".join(f" {v[f'{k}:sharp%']:12.1f}" for k in order))
        print("   sharpness here is % of the REAL frame, so 100 is the target")
    else:
        sweep = {}

    print()
    print("=" * 78)
    print(f"{n_frames} frames over {len(pairs)} held-out videos")
    if args.dump_crops:
        print(f"magnified crops in {args.dump_crops} -- A_* is the identity control, "
              f"D_* is render vs real")
    print("=" * 78)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "step": str(step),
                       "frames": n_frames, "videos": len(pairs),
                       "identity": a, "identity_flow": nm_,
                       "warp": b, "warp_smoothed": bs, "ladder": e,
                       "upsample_error_px": c, "sweep": sweep,
                       "boxes": {k: list(v) for k, v in all_boxes.items()}},
                      f, indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
