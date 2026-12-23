# coding: utf-8
"""Train LiteRenderer3D on GAGAvatar's renders.

Target: 2x GAGAvatar's frame rate at robust quality. Speed is already solved --
every preset clears 2x with margin (lite/model3d.py) -- so this script exists to
spend the budget on quality, and the only interesting question is whether the
student holds up at the poses it was built for.

What makes this different from v1's training
--------------------------------------------
* **The target is the teacher's own output, not a real photograph.** There is no
  tracking or cropping between the FLAME code and the target pixels, so the
  supervision is exact. v1's data had crop jitter -- 8 jumps in one held-out clip,
  a plausible part of its soft-eye ceiling (TRAINING.md). That source of noise is
  gone here by construction.
* **No teacher-feature distillation term.** The teacher IS the pixels.
* **Validation is split by POSE as well as by identity.** A mean over uniformly
  sampled poses would be dominated by the easy frontal ones and would hide exactly
  the failure this project is trying to fix, so val reports per-yaw-band metrics.

Honest limit: the student inherits the teacher's ceiling -- black backgrounds, a
FLAME-limited mouth interior, smeared shoulders past 45 degrees. "Robust quality"
here means robust relative to GAGAvatar, not better than it.
"""
import argparse
import glob
import json
import os
import random
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from lite.losses import (LiteLoss, MultiScaleDiscriminator,  # noqa: E402
                         RegionDiscriminators, RegionLoss, hinge_d_loss)
from lite.blocks import kp2gaussian
from lite.expression import architecture_options, expression_code, FACE_LANDMARKS
from lite.model3d import LiteRenderer3D, PRESETS      # noqa: E402

YAW_BANDS = [(0, 17), (17, 30), (30, 90)]


class GagaSet(Dataset):
    """One sample: the identity's reference, one rendered target, and the
    keypoints that produced it."""

    def __init__(self, root, split, size=512, ref_size=256, limit_ids=0,
                 want_flow=False, expression_film=False, anatomical_heatmaps=False,
                 with_mask=False, real=False, flow_points=2048):
        """with_mask: every sample carries "loss_mask" (all ones unless the
        directory has NNNN_mask.png). real: tools/real_data.py output -- masks
        required, no flow ground truth, so flow entries are zeros with flow_ok 0."""
        self.dirs = sorted(d for d in glob.glob(os.path.join(root, split, "*"))
                           if os.path.isfile(os.path.join(d, "params.npz")))
        if limit_ids:
            self.dirs = self.dirs[:limit_ids]
        self.size, self.ref_size = size, ref_size
        self.with_mask, self.real, self.flow_points = with_mask or real, real, flow_points
        self.want_flow, self.n_flow = want_flow, 0
        self.index, self.meta = [], []
        for di, d in enumerate(self.dirs):
            z = np.load(os.path.join(d, "params.npz"))
            if "keypoints" not in z:
                raise SystemExit(
                    f"{d}: no keypoints. Run tools/gaga_keypoints.py first.")
            self.meta.append({k: z[k] for k in
                              ("keypoints", "rotation", "kp_source",
                               "rot_source", "yaw_deg")})
            if real and "source_frame" in z:
                self.meta[-1]["source_frame"] = z["source_frame"]
            if expression_film:
                self.meta[-1]["expression"] = expression_code(z)
            if anatomical_heatmaps:
                sidecar = os.path.join(d, "face_landmarks.npy")
                if not os.path.isfile(sidecar):
                    raise SystemExit(f"{d}: run gaga_keypoints.py --face-landmarks first")
                points = np.load(sidecar)
                if points.shape != (len(z["keypoints"]), len(FACE_LANDMARKS), 2):
                    raise ValueError(f"{sidecar}: landmarks do not match the training frames")
                self.meta[-1]["landmarks"] = points
            # True correspondence from the teacher's geometry, if pass 3 has
            # run (tools/gaga_flow.py). Optional: a run without it trains
            # exactly as before.
            fp = os.path.join(d, "flow_gt.npz")
            if self.want_flow and self.real:
                self.n_flow += 1
            elif self.want_flow and os.path.isfile(fp):
                g = np.load(fp)
                self.meta[-1]["tgt_xy"] = g["tgt_xy"]
                self.meta[-1]["src_xy"] = g["src_xy"]
                self.meta[-1]["n_valid"] = g["n_valid"]
                self.n_flow += 1
            self.index += [(di, i) for i in range(len(z["keypoints"]))]
        if not self.index:
            raise SystemExit(f"no samples under {root}/{split}")
        if self.want_flow and self.n_flow < len(self.dirs):
            raise SystemExit(
                f"{len(self.dirs) - self.n_flow} of {len(self.dirs)} identities "
                f"in {split} have no flow_gt.npz. Run tools/gaga_flow.py, or "
                f"drop --w-flow. Refusing to train on a partial signal.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        di, fi = self.index[i]
        d, m = self.dirs[di], self.meta[di]
        ref = cv2.cvtColor(cv2.imread(os.path.join(d, "ref.jpg")), cv2.COLOR_BGR2RGB)
        ref = cv2.resize(ref, (self.ref_size, self.ref_size),
                         interpolation=cv2.INTER_AREA)
        tgt = cv2.cvtColor(cv2.imread(os.path.join(d, f"{fi:04d}.jpg")),
                           cv2.COLOR_BGR2RGB)
        if tgt.shape[0] != self.size:
            tgt = cv2.resize(tgt, (self.size, self.size),
                             interpolation=cv2.INTER_AREA)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255.
        out = {
            "is_real": self.real, "ref": t(ref), "target": t(tgt),
            "x_s": torch.from_numpy(m["kp_source"][0]).float(),
            "x_d": torch.from_numpy(m["keypoints"][fi]).float(),
            "R_s": torch.from_numpy(m["rot_source"][0]).float(),
            "R_d": torch.from_numpy(m["rotation"][fi]).float(),
            "yaw": float(abs(m["yaw_deg"][fi])),
        }
        for key in ("expression", "landmarks", "blend"):
            if key in m:
                out[key] = torch.from_numpy(m[key][fi]).float()
        if getattr(self, "motion_supervision", False):
            if self.real:
                out["motion_points"] = torch.from_numpy(m["motion_points"][fi]).float()
                out["closed"] = torch.from_numpy(m["closed"][fi])
            else:
                out["motion_points"] = torch.zeros(16, 2)
                out["closed"] = torch.zeros(2, dtype=torch.bool)
        if self.with_mask:
            mask_path = os.path.join(d, f"{fi:04d}_mask.png")
            if os.path.isfile(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask.shape[0] != self.size:
                    mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_AREA)
                out["loss_mask"] = torch.from_numpy(mask).float()[None] / 255.
            elif self.real:
                raise FileNotFoundError(mask_path)
            else:
                out["loss_mask"] = torch.ones(1, self.size, self.size)
        if self.want_flow and self.real:
            out["tgt_xy"] = torch.zeros(self.flow_points, 2)
            out["src_xy"] = torch.zeros(self.flow_points, 2)
            out["flow_ok"] = torch.tensor(0.0)
        elif self.want_flow:
            out["tgt_xy"] = torch.from_numpy(m["tgt_xy"][fi].astype(np.float32))
            out["src_xy"] = torch.from_numpy(m["src_xy"][fi].astype(np.float32))
            out["flow_ok"] = torch.tensor(
                1.0 if m["n_valid"][fi] >= 1000 else 0.0)
        return out


def flow_weight(step, total, w0, w1, hold):
    """The flow weight at this step: w0 while the warp is still being learned,
    then a cosine fall to w1.

    Cosine rather than linear so the weight leaves w0 and arrives at w1 with
    zero slope.  A linear decay puts a kink in the objective at the moment the
    hold ends, and this project has twice mistaken an optimisation artefact for
    a result; a schedule with no discontinuity is one fewer thing to rule out.
    """
    if w1 is None or w1 == w0:
        return w0
    h = hold * total
    if step <= h:
        return w0
    import math
    t = min(1.0, (step - h) / max(total - h, 1.0))
    return w1 + 0.5 * (w0 - w1) * (1.0 + math.cos(math.pi * t))


def normalise(x_s, x_d, stats):
    """Centre and scale the keypoints. FLAME vertices are in metres-ish camera
    space; the warp expects something near [-1, 1]. The statistics come from the
    data once and are stored with the checkpoint so inference matches."""
    mu, sd = stats
    return (x_s - mu) / sd, (x_d - mu) / sd


def attach_blendshapes(data, directory):
    """Match raw ARKit coefficients to the aligned photographs by source frame."""
    for folder, meta in zip(data.dirs, data.meta):
        with np.load(Path(directory) / (Path(folder).name + ".npz")) as drive:
            frames = meta["source_frame"].astype(int)
            if not np.allclose(drive["keypoints"][frames], meta["keypoints"], atol=1e-5):
                raise ValueError(f"Drive alignment failed for {folder}")
            blend = drive["blend"][frames]
            if blend.shape != (len(frames), 52) or not np.isfinite(blend).all():
                raise ValueError(f"Invalid blendshapes for {folder}")
            meta["blend"] = blend


def conditioning(sample, device):
    inputs = {}
    if "blend" in sample:
        inputs["blend"] = sample["blend"].to(device)
    if "expression" in sample:
        inputs["expression"] = sample["expression"].to(device)
    if "landmarks" in sample:
        inputs["landmarks"] = sample["landmarks"].to(device)
    return inputs


def mouth_rgb_error(prediction, target, landmarks):
    """Per-frame RGB error concentrated around the projected inner lips."""
    points = landmarks[:, 8:16]
    heat = kp2gaussian(points, (64, 64), kp_variance=0.0016).amax(1, keepdim=True)
    mask = F.interpolate(heat, size=target.shape[-2:], mode="bilinear", align_corners=True)
    error = (prediction.float() - target).abs().mean(dim=1, keepdim=True)
    return (error * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp_min(1)


@torch.no_grad()
def validate(model, loader, device, stats, max_batches=40, measure_mouth=False):
    was_training = model.training
    model.eval()
    mouth_errors = []
    acc = {b: {"l1": [], "flow": [], "n": 0} for b in range(len(YAW_BANDS))}
    for bi, s in enumerate(loader):
        if bi >= max_batches:
            break
        ref = s["ref"].to(device, non_blocking=True)
        tgt = s["target"].to(device, non_blocking=True)
        x_s, x_d = normalise(s["x_s"].to(device), s["x_d"].to(device), stats)
        R_s, R_d = s["R_s"].to(device), s["R_d"].to(device)
        one = torch.ones(ref.shape[0], 1, device=device)
        call = model.prepare_call(ref, x_s)
        has_flow = "tgt_xy" in s
        out_ = model(call["pyramid"], x_s, x_d, R_s, R_d, one, one, ref=call,
                     return_aux=has_flow, **conditioning(s, device))
        pred, aux = out_ if has_flow else (out_, None)
        if "loss_mask" in s:
            m = s["loss_mask"].to(device)
            per = ((pred - tgt).abs().mean(dim=1, keepdim=True) * m).sum(dim=(1, 2, 3)) / \
                m.sum(dim=(1, 2, 3)).clamp_min(1)
        else:
            per = (pred - tgt).abs().mean(dim=(1, 2, 3))
        if measure_mouth:
            mouth_errors.extend(mouth_rgb_error(pred, tgt, s["landmarks"].to(device)).tolist())
        # How far the warp sits from the true correspondence, in pixels. This
        # is the quantity the flow supervision exists to move, and L1 cannot
        # see it (RESULTS.md 4g).
        fper = None
        if has_flow:
            fine = aux["deformation_fine"]
            if fine is None:
                fine = F.interpolate(
                    aux["deformation"].permute(0, 3, 1, 2), size=pred.shape[-2:],
                    mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            t = s["tgt_xy"].to(device)[:, :, None, :].float()
            g = s["src_xy"].to(device).float()
            got = F.grid_sample(fine.float().permute(0, 3, 1, 2), t,
                                mode="bilinear", padding_mode="border",
                                align_corners=True)[:, :, :, 0].permute(0, 2, 1)
            fper = (got - g).norm(dim=-1).median(dim=1).values * (255. / 2.)
            okf = s["flow_ok"].to(device) > 0.5
        for j, y in enumerate(s["yaw"].tolist()):
            for b, (lo, hi) in enumerate(YAW_BANDS):
                if lo <= y < hi:
                    acc[b]["l1"].append(float(per[j])); acc[b]["n"] += 1
                    if fper is not None and bool(okf[j]):
                        acc[b]["flow"].append(float(fper[j]))
    model.train(was_training)
    out = {}
    if mouth_errors:
        out["val_mouth_rgb"] = float(np.mean(mouth_errors))
    for b, (lo, hi) in enumerate(YAW_BANDS):
        v = acc[b]["l1"]
        out[f"val_l1_{lo}_{hi}"] = float(np.mean(v)) if v else float("nan")
        out[f"val_n_{lo}_{hi}"] = acc[b]["n"]
        if acc[b]["flow"]:
            out[f"val_flowpx_{lo}_{hi}"] = float(np.mean(acc[b]["flow"]))
    allv = [x for b in acc for x in acc[b]["l1"]]
    out["val_l1"] = float(np.mean(allv)) if allv else float("nan")
    allf = [x for b in acc for x in acc[b]["flow"]]
    if allf:
        out["val_flow_px"] = float(np.mean(allf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/pasindu_drive/gaga_data")
    ap.add_argument("--out", default="/mnt/pasindu_drive/lite_runs/gaga3d_m")
    ap.add_argument("--preset", default="m", choices=sorted(PRESETS))
    ap.add_argument("--flow-refine", default="none",
                    choices=("none", "edge", "residual", "both"),
                    help="how the 64 px flow reaches the 256 px warp; see "
                         "lite/flow_refine.py and RESULTS.md 4e")
    ap.add_argument("--max-shift-px", type=float, default=2.0,
                    help="bound on the residual flow head, in pixels")
    ap.add_argument("--grow-kp", action="store_true",
                    help="with --init-from and a larger --num-kp: the new keypoint set "
                         "extends the checkpoint's as a prefix, so copy the trained "
                         "channels into the grown tensors instead of reinitialising "
                         "them. Requires a kp_indices.json carrying its 'base' set.")
    ap.add_argument("--num-kp", type=int, default=21,
                    help="farthest-point keypoints driving the warp; must match "
                         "tools/gaga_keypoints.py --n-kp for the --data directory")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--ref-size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, help="seed for training and sampling comparisons")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--w-l1", type=float, default=10.0)
    ap.add_argument("--w-vgg", type=float, default=1.0)
    ap.add_argument("--w-region", type=float, default=1.0)
    ap.add_argument("--w-expression-region", type=float, default=0.0,
                    help="extra training-only RGB loss around driving eyes and lips")
    ap.add_argument("--balanced-expression", action="store_true",
                    help="sample small, medium and large lip openings within each yaw band")
    ap.add_argument("--open-mouth-bias", type=float, default=0.0,
                    help="extra sampling weight for the most open mouths")
    ap.add_argument("--mouth-only-tune", action="store_true",
                    help="freeze the baseline and optimize only the local mouth patch")
    ap.add_argument("--w-lip-gradient", type=float, default=0.0,
                    help="extra loss on spatial RGB gradients around the inner lips")
    ap.add_argument("--lip-loss-scale", type=float, default=1.0,
                    help="scale the lip component of the expression region loss")
    # Supervise the warp against the TRUE correspondence, which the teacher can
    # give us because it is a 3D model (tools/gaga_flow.py, RESULTS.md 4g).
    # Measured need: the learned warp sits 13.8 px from the truth and is WORSE
    # than not warping at all past 17 deg yaw, where a single global shift beats
    # it 11.0 px to 18.7. The warp was never trained on anything that could tell
    # it where the correspondence is; this is that signal.
    ap.add_argument("--w-flow", type=float, default=0.0)
    # RESULTS.md 4h: with w_flow held constant the geometry is essentially
    # learned by the halfway point -- flow error reaches 6.49 px at step 18,000
    # and only 6.17 px by 40,000 -- while every perceptual metric ends 2-8%
    # worse than the unsupervised baseline.  After that point the constraint is
    # close to pure cost.  These two let the weight fall once it has done its
    # work, so the generator can recover appearance with the warp already
    # correct.  Defaults reproduce the constant-weight run exactly.
    ap.add_argument("--w-flow-end", type=float, default=None,
                    help="final flow weight; None keeps --w-flow constant")
    ap.add_argument("--flow-hold", type=float, default=0.5,
                    help="fraction of training at the full weight before the "
                         "decay starts")
    # The first run used w_gan = 0 and produced a visibly SOFT copy of the teacher
    # (RESULTS.md 4d): glasses, hair and teeth lose definition while nothing is in
    # the wrong place. That is L1 + VGG regressing to the conditional mean, and an
    # adversarial term is the standard remedy -- v1's stage 2b used one for exactly
    # this reason.
    ap.add_argument("--w-gan", type=float, default=0.5)
    ap.add_argument("--w-gan-region", type=float, default=0.5)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-frames", type=int, default=0,
                    help="validate on this many holdout frames drawn once with seed 0 "
                         "across all identities. 0 (default) keeps the old behaviour: "
                         "the first 160 frames in order, i.e. one identity")
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--limit-ids", type=int, default=0)
    ap.add_argument("--real-data", help="tools/real_data.py output: real frames mixed into "
                    "training, loss only inside their masks, no flow term")
    ap.add_argument("--real-frac", type=float, default=0.0,
                    help="expected fraction of training samples drawn from --real-data")
    ap.add_argument("--teacher-yaw-weight", type=float, default=1.0,
                    help="multiply teacher sample weights at absolute yaw >= 17 degrees")
    ap.add_argument("--eyelid-kp", action="store_true")
    ap.add_argument("--motion-region", choices=("mouth", "eyes"))
    ap.add_argument("--motion-targets", help="tracked real-frame landmark directory")
    ap.add_argument("--w-lip-geometry", type=float, default=0.,
                    help="frozen 2D FAN lip landmark and aperture loss")
    ap.add_argument("--w-motion", type=float, default=2.)
    ap.add_argument("--w-temporal-face", type=float, default=0.)
    ap.add_argument("--blink-weight", type=float, default=1.,
                    help="relative weight for the lowest 15 percent of eye openings per clip")
    ap.add_argument("--charbonnier", action="store_true", help="use Charbonnier for the global RGB loss")
    ap.add_argument("--w-ms-ssim", type=float, default=0.0)
    ap.add_argument("--w-detail-rgb", type=float, default=0.0)
    ap.add_argument("--w-reference-consistency", type=float, default=0.0)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="holdout",
                    help="which split to validate on. 'train' is only for smoke "
                         "tests -- it shares identities with training and its "
                         "numbers mean nothing.")
    ap.add_argument("--smoke", action="store_true")
    warm_start = ap.add_mutually_exclusive_group()
    warm_start.add_argument("--resume")
    warm_start.add_argument("--init-from", help="load backbone weights with a fresh optimizer")
    for name in architecture_options({}):
        ap.add_argument("--" + name.replace("_", "-"), action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.val_every, args.save_every = 30, 20, 1000
        args.limit_ids, args.workers, args.log_every = 4, 2, 10

    if (args.ref_size != 256 or args.size not in (256, 512)) and any(
        architecture_options(vars(args)).values()
    ):
        ap.error("v2.1 expects 256px reference and 256px or 512px output")
    if args.local_refine and not args.anatomical_heatmaps:
        ap.error("--local-refine requires --anatomical-heatmaps")
    if args.w_expression_region < 0 or (args.w_expression_region and not args.anatomical_heatmaps):
        ap.error("--w-expression-region must be nonnegative and requires --anatomical-heatmaps")
    if not np.isfinite(args.open_mouth_bias) or args.open_mouth_bias < 0:
        ap.error("--open-mouth-bias must be finite and nonnegative")
    if args.open_mouth_bias and not args.anatomical_heatmaps:
        ap.error("--open-mouth-bias requires --anatomical-heatmaps")
    if not np.isfinite(args.w_lip_gradient) or args.w_lip_gradient < 0:
        ap.error("--w-lip-gradient must be finite and nonnegative")
    if args.w_lip_gradient and not args.w_expression_region:
        ap.error("--w-lip-gradient requires --w-expression-region")
    if not np.isfinite(args.lip_loss_scale) or args.lip_loss_scale <= 0:
        ap.error("--lip-loss-scale must be finite and positive")
    if args.lip_loss_scale != 1 and not args.w_expression_region:
        ap.error("--lip-loss-scale requires --w-expression-region")
    if (args.facial_patches or args.native_reference_detail or args.mouth_patch) and args.size != 512:
        ap.error("v2.3 refinement requires --size 512")
    if (args.balanced_expression or args.facial_patches or args.mouth_patch) and not args.anatomical_heatmaps:
        ap.error("balanced expression and facial patches require --anatomical-heatmaps")
    if args.mouth_patch and args.facial_patches:
        ap.error("choose either --mouth-patch or --facial-patches")
    if args.mouth_only_tune:
        if not args.mouth_patch or not (args.init_from or args.resume):
            ap.error("--mouth-only-tune requires --mouth-patch and a starting checkpoint")
        if any((args.w_gan, args.w_gan_region, args.w_flow, args.w_expression_region)):
            ap.error("--mouth-only-tune uses local RGB supervision; set GAN and flow weights to zero")
    if args.balanced_expression and args.open_mouth_bias:
        ap.error("choose one expression sampler")
    if bool(args.real_data) != (args.real_frac > 0) or not 0 <= args.real_frac < 1:
        ap.error("--real-data and --real-frac (0 < f < 1) go together")
    if not np.isfinite(args.teacher_yaw_weight) or args.teacher_yaw_weight <= 0:
        ap.error("--teacher-yaw-weight must be finite and positive")
    if args.eyelid_kp and not (args.num_kp == 53 and args.expression_film and args.anatomical_heatmaps):
        ap.error("--eyelid-kp requires --num-kp 53 --expression-film --anatomical-heatmaps")
    if not np.isfinite(args.w_lip_geometry) or args.w_lip_geometry < 0:
        ap.error("lip geometry weight must be finite and nonnegative")
    if args.motion_region:
        if not (args.real_data and args.motion_targets and args.anatomical_heatmaps):
            ap.error("motion training requires real data, motion targets and anatomical heatmaps")
        if args.w_temporal_face or args.batch % 2 or not np.isfinite(args.w_motion) or args.w_motion <= 0:
            ap.error("use an even batch, positive motion weight and no additional temporal loss")
    if not np.isfinite(args.w_temporal_face) or args.w_temporal_face < 0:
        ap.error("--w-temporal-face must be finite and nonnegative")
    if args.w_temporal_face and not (args.real_data and args.real_frac > 0 and args.anatomical_heatmaps and args.batch % 2 == 0):
        ap.error("temporal loss requires real frames, anatomical heatmaps and an even batch")
    if not np.isfinite(args.blink_weight) or args.blink_weight <= 0:
        ap.error("--blink-weight must be positive and finite")
    if args.blink_weight != 1 and not args.anatomical_heatmaps:
        ap.error("--blink-weight requires anatomical heatmaps")
    extra_losses = (args.w_ms_ssim, args.w_detail_rgb, args.w_reference_consistency)
    if any(not np.isfinite(weight) or weight < 0 for weight in extra_losses):
        ap.error("extra loss weights must be finite and nonnegative")
    if args.mouth_only_tune and (args.charbonnier or any(extra_losses)):
        ap.error("full-frame losses are incompatible with --mouth-only-tune")
    if args.w_ms_ssim and args.size < 176:
        ap.error("--w-ms-ssim needs at least 176 px")
    if args.w_reference_consistency and not args.anatomical_heatmaps:
        ap.error("--w-reference-consistency requires anatomical landmarks")
    from lite.losses import high_frequency_error, multiscale_ssim_loss
    from lite.reference_detail import stable_regions, warped_reference

    arch = architecture_options(vars(args))
    data_options = {key: arch[key] for key in ("expression_film", "anatomical_heatmaps")}
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    image_ref_size = 512 if args.native_reference_detail else args.ref_size
    tr = GagaSet(args.data, args.train_split, args.size, image_ref_size,
                 args.limit_ids,
                 want_flow=args.w_flow > 0, with_mask=bool(args.real_data), **data_options)
    va = GagaSet(args.data, args.val_split, args.size, image_ref_size,
                 max(2, args.limit_ids // 2) if args.limit_ids else 0,
                 want_flow=args.w_flow > 0, **data_options)
    print(f"train {len(tr)} samples over {len(tr.dirs)} identities | "
          f"val {len(va)} over {len(va.dirs)}")
    rtr = rva = None
    if args.real_data:
        rtr = GagaSet(args.real_data, "train", args.size, image_ref_size, args.limit_ids,
                      want_flow=args.w_flow > 0, real=True, **data_options)
        rva = GagaSet(args.real_data, "holdout", args.size, image_ref_size,
                      max(2, args.limit_ids // 2) if args.limit_ids else 0,
                      real=True, **data_options)
        print(f"real: train {len(rtr)} frames over {len(rtr.dirs)} speakers | "
              f"holdout {len(rva)} over {len(rva.dirs)} | fraction {args.real_frac}")

    if args.eyelid_kp:
        from lite.eyelids import extend_sample, BASE, eyelid_basis
        with open(os.path.join(args.data, "kp_indices.json")) as f:
            if json.load(f)["indices"] != BASE:
                ap.error("eyelid extension requires the original ordered 37 controls")
        for dataset in (tr, va, rtr, rva):
            if dataset is not None:
                for meta in dataset.meta:
                    extend_sample(meta)

    # Keypoint statistics from the training split, stored with the checkpoint so
    # inference normalises identically.
    allkp = np.concatenate([m["keypoints"].reshape(-1, 3) for m in tr.meta])
    mu = torch.tensor(allkp.mean(0), dtype=torch.float32, device=device)
    sd = torch.tensor(allkp.std(0).clip(1e-4), dtype=torch.float32, device=device)
    stats = (mu, sd)
    print(f"keypoint mean {mu.tolist()} std {sd.tolist()}")

    generator = None
    if args.seed is not None:
        torch.manual_seed(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if args.open_mouth_bias or args.balanced_expression:
        lips = np.concatenate([metadata["landmarks"][:, 8:16] for metadata in tr.meta])
        gap = np.linalg.norm(lips[:, 2] - lips[:, 6], axis=1)
        width = np.linalg.norm(lips[:, 0] - lips[:, 4], axis=1)
        aperture = gap / np.maximum(width, 1e-4)
        if args.balanced_expression:
            yaw = np.abs(np.concatenate([metadata["yaw_deg"] for metadata in tr.meta]))
            bins = np.digitize(aperture, (0.10, 0.30))
            target = np.array([0.80, 0.15, 0.05])
            weights = np.ones(len(aperture))
            for lower, upper in ((0, 17), (17, 30), (30, np.inf)):
                members = (yaw >= lower) & (yaw < upper)
                counts = np.bincount(bins[members], minlength=3)
                mass = target * (counts > 0)
                if not members.any():
                    continue
                mass /= mass.sum()
                weights[members] = (members.sum() * mass / counts.clip(1))[bins[members]]
            print("expected mouth aperture fractions",
                  (np.bincount(bins, weights=weights, minlength=3) / weights.sum()).round(3))
        else:
            lower, upper = np.percentile(aperture, (65, 95))
            weights = 1 + args.open_mouth_bias * np.clip(
                (aperture - lower) / max(upper - lower, 1e-4), 0, 1)
            print(f"mouth aperture p65/p95 {lower:.3f}/{upper:.3f}")
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, len(tr), replacement=True, generator=generator)

    def blink_weights(dataset):
        result = []
        for meta in dataset.meta:
            eyes = meta["landmarks"][:, :8].reshape(-1, 2, 4, 2)
            gap = np.linalg.norm(eyes[:, :, 1] - eyes[:, :, 3], axis=-1)
            width = np.linalg.norm(eyes[:, :, 0] - eyes[:, :, 2], axis=-1)
            opening = (gap / np.maximum(width, 1e-5)).mean(axis=1)
            closed = opening <= np.percentile(opening, 15)
            result.append(np.where(closed, args.blink_weight, 1.))
        return np.concatenate(result)

    train_set = tr
    base = sampler.weights.numpy().copy() if sampler is not None else np.ones(len(tr))
    if args.blink_weight != 1:
        base *= blink_weights(tr)
        sampler = torch.utils.data.WeightedRandomSampler(
            base, len(tr), replacement=True, generator=generator)
    if args.teacher_yaw_weight != 1:
        turned = np.abs(np.concatenate([metadata["yaw_deg"] for metadata in tr.meta])) >= 17
        base[turned] *= args.teacher_yaw_weight
        print(f"expected turned fraction within teacher samples: {base[turned].sum() / base.sum():.3f}")
        sampler = torch.utils.data.WeightedRandomSampler(
            base, len(tr), replacement=True, generator=generator)
    if rtr is not None:
        real_weights = blink_weights(rtr) if args.blink_weight != 1 else np.ones(len(rtr))
        if args.motion_region:
            from lite.motion_targets import motion_weights, local_motion_loss
            tr.motion_supervision = rtr.motion_supervision = True
            real_weights = motion_weights(rtr, args.motion_targets, args.motion_region)
        weights = np.concatenate([base / base.sum() * (1 - args.real_frac),
                                  real_weights / real_weights.sum() * args.real_frac])
        train_set = torch.utils.data.ConcatDataset([tr, rtr])
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, len(tr), replacement=True, generator=generator)
    if args.w_temporal_face or args.motion_region == "mouth":
        from lite.temporal_face import PairedRealSampler, temporal_loss
        sampler = PairedRealSampler(rtr, base, real_weights, args.real_frac, generator)
    dl = DataLoader(train_set, batch_size=args.batch, shuffle=sampler is None, sampler=sampler,
                    generator=generator,
                    num_workers=args.workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.workers > 0)
    val_batches = 40
    if args.val_frames:
        pick = np.sort(np.random.default_rng(0).choice(
            len(va), min(args.val_frames, len(va)), replace=False))
        va = torch.utils.data.Subset(va, pick.tolist())
        val_batches = -(-len(va) // args.batch)
        print(f"validation: {len(va)} fixed frames across all holdout identities")
    vl = DataLoader(va, batch_size=args.batch, shuffle=False,
                    num_workers=max(1, args.workers // 2), pin_memory=True)
    rvl = None if rva is None else DataLoader(
        rva, batch_size=args.batch, shuffle=True, generator=torch.Generator().manual_seed(0),
        num_workers=max(1, args.workers // 2), pin_memory=True)

    model = LiteRenderer3D(preset=args.preset, num_kp=args.num_kp,
                           upscale=args.size // args.ref_size,
                           flow_refine=args.flow_refine,
                           max_shift_px=args.max_shift_px, **arch).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        weights = dict(ck["model"])
        old = ck.get("args", {})
        if (ck["preset"] != args.preset or old.get("flow_refine", "none") != args.flow_refine
                or old.get("ref_size", 256) != args.ref_size):
            ap.error("--init-from requires a matching preset, flow architecture and reference size")
        if old.get("size", 256) == 256 and args.size == 512:
            for key in ("weight", "bias"):
                name = "generator.conv_img." + key
                weights["generator.conv_img.0." + key] = weights.pop(name).repeat_interleave(4, dim=0)
        added = ("film", "landmark_encoder", "face_refine", "detail_fusion", "detail_confidence",
                 "facial_patches", "native_detail", "mouth_patch", "highres_landmarks",
                 "expression_reference_gate", "separate_face_features")
        # A different --num-kp reshapes every layer that sees the keypoints directly
        # (DenseMotion25D's keypoint channels, the occlusion conv's input width).
        # strict=False only tolerates missing/unexpected keys, not a shape mismatch
        # on a key present in both -- so handle those by hand rather than crash or
        # silently keep the old num_kp.
        target_shapes = model.state_dict()
        reshaped = [k for k in weights if k in target_shapes
                   and weights[k].shape != target_shapes[k].shape]
        grown, dropped = [], []
        if args.grow_kp:
            # The new keypoint set EXTENDS the old one, so verify that structurally
            # before relying on it: a prefix copy into tensors whose channels belong
            # to different vertices would corrupt the warp silently (section 6 rule 7).
            meta = json.load(open(os.path.join(args.data, "kp_indices.json")))
            if args.eyelid_kp:
                meta = {"base": BASE, "indices": BASE + eyelid_basis()[-1]}
            base = meta.get("base")
            if base is None:
                ap.error("--grow-kp needs a kp_indices.json written with an explicit "
                         "'base' set (tools/lip_signal_audit.py --emit)")
            if len(base) != old.get("num_kp", 21):
                ap.error(f"--grow-kp: base set is {len(base)} keypoints but the "
                         f"checkpoint was trained with {old.get('num_kp', 21)}")
            if meta["indices"][:len(base)] != list(base):
                ap.error("--grow-kp: the new index set does not begin with the base "
                         "set, so the trained channels do not correspond")
            print(f"--grow-kp: verified {len(base)} base keypoints are a prefix of "
                  f"{len(meta['indices'])}; growing trained channels in place")
        for k in reshaped:
            o, t = weights[k], target_shapes[k]
            pure_growth = (o.dim() == t.dim()
                           and all(a <= b for a, b in zip(o.shape, t.shape)))
            if not (args.grow_kp and pure_growth):
                del weights[k]
                dropped.append(k)
                continue
            # Appending keypoints grows every keypoint-shaped axis at its END.
            # DenseMotion25D lays the hourglass input out group-major -- slot 0 is
            # the background, then one (compress+2)-channel group per keypoint -- its
            # mask output is [background, kp 1..K], and Hourglass.out_filters puts the
            # fixed block_expansion channels FIRST. So the trained tensor occupies a
            # prefix of the new one on every axis, and a prefix copy keeps exactly
            # what was learned instead of discarding it (which is what cost the
            # 42-keypoint probe, RESULTS.md 4t).
            if k.endswith("mask.bias"):
                # A new part must not claim softmax mass before it has learned
                # anything: zero weight plus a bias below every trained one leaves
                # its share near zero, so the model starts at the checkpoint's
                # behaviour and grows into the new keypoints.
                new = torch.full(t.shape, float(o.min()) - 3.0, dtype=o.dtype)
            else:
                # Zero is safe for the new INPUT channels: the gradient of a weight
                # is (input activation x upstream gradient), so zeroed input weights
                # still learn from step 1 through already-trained downstream paths.
                new = torch.zeros(t.shape, dtype=o.dtype)
            new[tuple(slice(0, s) for s in o.shape)] = o
            weights[k] = new
            grown.append(k)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        missing = [k for k in missing if k not in dropped]
        if unexpected or any(not key.startswith(tuple(f"generator.{n}." for n in added))
                             for key in missing):
            ap.error(f"incompatible warm start: missing {missing}, unexpected {unexpected}")
        if grown:
            print(f"--num-kp {args.num_kp}: grew {len(grown)} keypoint-shaped tensors, "
                  f"keeping the trained channels: {grown}")
        if dropped:
            print(f"--num-kp {args.num_kp} changed shapes in {len(dropped)} tensors "
                  f"(reinitialised, not warm-started): {dropped}")
        if args.num_kp == old.get("num_kp", 21) or args.eyelid_kp:
            mu = torch.as_tensor(ck["kp_mean"], device=device)
            sd = torch.as_tensor(ck["kp_std"], device=device)
            stats = (mu, sd)
        else:
            # Leave `stats` as the from-data values computed above (line ~374) --
            # they already match --data's current num_kp. The checkpoint's
            # kp_mean/kp_std do not, and must not be used here.
            print(f"--num-kp changed from {old.get('num_kp', 21)} to {args.num_kp}: "
                  "keeping kp_mean/kp_std computed from --data, not --init-from's")
    sp = model.param_split()
    print(f"preset {args.preset}: {sp['total']/1e6:.2f} M total, "
          f"{sp['per_frame']/1e6:.2f} M per frame")

    if args.mouth_only_tune:
        model.eval().requires_grad_(False)
        model.generator.mouth_patch.requires_grad_(True)
    crit = None if args.mouth_only_tune else LiteLoss(w_l1=args.w_l1, w_vgg=args.w_vgg, w_teacher=0.0,
                    w_region=args.w_region, w_gan=args.w_gan,
                    w_gan_region=args.w_gan_region, device=device, charbonnier=args.charbonnier).to(device)

    # Discriminators. One optimiser over both: they play the same adversarial role
    # and there is no reason to schedule them apart. The region boxes come from
    # RegionLoss, so the discriminators and the perceptual region term look at the
    # same pixels.
    disc = disc_r = opt_d = scaler_d = None
    if args.w_gan > 0 or args.w_gan_region > 0:
        dp = []
        if args.w_gan > 0:
            disc = MultiScaleDiscriminator().to(device); dp += list(disc.parameters())
        if args.w_gan_region > 0:
            disc_r = RegionDiscriminators().to(device); dp += list(disc_r.parameters())
            print(f"region discriminators on {disc_r.names}")
        opt_d = torch.optim.Adam(dp, lr=args.lr_d, betas=(0.5, 0.999))
        scaler_d = torch.amp.GradScaler("cuda")
        print(f"GAN on: w_gan {args.w_gan}, w_gan_region {args.w_gan_region}, "
              f"{sum(p.numel() for p in dp)/1e6:.2f} M discriminator (training only)")
    if args.w_lip_geometry:
        from lite.lip_geometry import LipGeometry
        with torch.random.fork_rng(devices=[]):
            lip_geometry = LipGeometry().to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    step0 = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        mu = torch.as_tensor(ck["kp_mean"], device=device)
        sd = torch.as_tensor(ck["kp_std"], device=device)
        stats = (mu, sd)
        step0 = ck.get("step", 0)
        print(f"resumed at {step0}")

    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    logf = open(os.path.join(args.out, "log.jsonl"), "a")

    best = {"val": float("inf"), "step": -1}

    def save(step, name):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "args": vars(args), "preset": args.preset,
                    "kp_mean": mu.cpu().numpy(), "kp_std": sd.cpu().numpy()},
                   os.path.join(args.out, name))

    it, step, t0 = iter(dl), step0, time.time()
    run = {}
    need_aux = args.w_flow > 0 or args.w_reference_consistency > 0
    while step < args.steps:
        try:
            s = next(it)
        except StopIteration:
            it = iter(dl); s = next(it)
        ref = s["ref"].to(device, non_blocking=True)
        tgt = s["target"].to(device, non_blocking=True)
        x_s, x_d = normalise(s["x_s"].to(device), s["x_d"].to(device), stats)
        R_s, R_d = s["R_s"].to(device), s["R_d"].to(device)
        one = torch.ones(ref.shape[0], 1, device=device)

        # ONE generator forward per step, used by both the discriminator (detached)
        # and the generator. v1's trainer ran the generator twice; with a 60 M model
        # that is the single most expensive thing in the loop, and it is avoidable:
        # the discriminator only ever sees a detached copy, so the generator's graph
        # survives its backward untouched. The discriminator is updated in between,
        # so the generator is scored by the fresher critic -- the standard
        # alternating scheme.
        with torch.amp.autocast("cuda", dtype=torch.float16):
            call = model.prepare_call(ref, x_s)
            out = model(call["pyramid"], x_s, x_d, R_s, R_d, one, one, ref=call,
                        return_aux=need_aux, **conditioning(s, device))
            pred, aux = out if need_aux else (out, None)

        # ---- discriminator ----
        if opt_d is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fake = pred.detach()
                loss_d = fake.new_zeros(())
                if disc is not None:
                    loss_d = loss_d + hinge_d_loss(disc(tgt), disc(fake))
                if disc_r is not None:
                    loss_d = loss_d + hinge_d_loss(disc_r(tgt), disc_r(fake))
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(loss_d).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(
                [q for g in (disc, disc_r) if g is not None for q in g.parameters()], 1.0)
            scaler_d.step(opt_d); scaler_d.update()
            run["d"] = run.get("d", 0.0) + float(loss_d.detach())

        # Real targets are trusted only inside their masks: outside, the loss
        # sees the target itself, so it contributes nothing there.
        pred_l = pred.float()
        if "loss_mask" in s:
            m = s["loss_mask"].to(device, non_blocking=True)
            pred_l = m * pred_l + (1 - m) * tgt

        # ---- generator ----
        if args.mouth_only_tune:
            loss = mouth_rgb_error(pred, tgt, s["landmarks"].to(device)).mean()
            parts = {"lip_rgb": float(loss.detach())}
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss, parts = crit(pred_l, tgt,
                                   fake_logits=disc(pred) if disc is not None else None,
                                   region_fake_logits=disc_r(pred) if disc_r is not None else None)

        if args.w_ms_ssim:
            structural = multiscale_ssim_loss(pred_l, tgt)
            loss = loss + args.w_ms_ssim * structural
            parts["ms_ssim_loss"] = float(structural.detach())
        if args.w_detail_rgb:
            detail = high_frequency_error(pred_l - tgt)
            loss = loss + args.w_detail_rgb * detail
            parts["detail_rgb"] = float(detail.detach())
        if args.w_reference_consistency:
            with torch.no_grad():
                reference = F.interpolate(ref, size=tgt.shape[-2:], mode="bilinear", align_corners=True)
                warped = warped_reference(reference, aux)
                visible = stable_regions(s["landmarks"].to(device)) * aux["occlusion"][0].float()
                visible = F.interpolate(visible, size=tgt.shape[-2:], mode="bilinear", align_corners=True)
                yaw_weight = ((17 - s["yaw"].float().to(device)) / 12).clamp(0, 1)
                visible = visible * yaw_weight[:, None, None, None]
                visible = visible * (1 - (warped - tgt).abs().mean(dim=1, keepdim=True) / .15).clamp(0, 1)
                if "loss_mask" in s:
                    visible = visible * m
            consistency = ((pred.float() - warped).abs().mean(dim=1, keepdim=True) * visible).sum()
            consistency = consistency / visible.sum().clamp_min(1)
            loss = loss + args.w_reference_consistency * consistency
            parts["reference_consistency"] = float(consistency.detach())

        if args.w_expression_region:
            points = s["landmarks"].to(device)[:, :16]
            heat = kp2gaussian(points, (64, 64), kp_variance=0.008)
            eyes, lips = heat[:, :8].amax(1), heat[:, 8:].amax(1)
            masks = F.interpolate(torch.stack((eyes, lips), dim=1), size=pred.shape[-2:],
                                  mode="bilinear", align_corners=True)
            rgb_error = (pred_l - tgt).abs().mean(dim=1, keepdim=True)
            region_error = (rgb_error * masks).sum(dim=(-2, -1)) / masks.sum(dim=(-2, -1)).clamp_min(1)
            eyes_error, lips_error = region_error.unbind(dim=1)
            l_expression = (eyes_error + args.lip_loss_scale * lips_error).mean() / 2
            parts["lip_rgb"] = float(lips_error.mean().detach())
            loss = loss + args.w_expression_region * l_expression
            parts["expression_region"] = float(l_expression.detach())
            if args.w_lip_gradient:
                # Compare first differences in native-resolution RGB near
                # the inner lip contour, where pixel L1 alone can smooth edges.
                lip_heat = kp2gaussian(points[:, 8:], (64, 64), kp_variance=0.0016)
                lip_mask = F.interpolate(lip_heat.amax(1, keepdim=True), size=tgt.shape[-2:],
                                         mode="bilinear", align_corners=True)
                residual = pred_l - tgt
                h_mask = (lip_mask[..., 1:] + lip_mask[..., :-1]) * .5
                v_mask = (lip_mask[..., 1:, :] + lip_mask[..., :-1, :]) * .5
                h_error = residual.diff(dim=-1).abs().mean(1, keepdim=True)
                v_error = residual.diff(dim=-2).abs().mean(1, keepdim=True)
                l_gradient = ((h_error * h_mask).sum() + (v_error * v_mask).sum()) / (
                    h_mask.sum() + v_mask.sum()).clamp_min(1)
                loss = loss + args.w_lip_gradient * l_gradient
                parts["lip_gradient"] = float(l_gradient.detach())


        if args.w_lip_geometry:
            geometry = lip_geometry(pred_l, tgt)
            loss = loss + args.w_lip_geometry * geometry
            parts["lip_geometry"] = float(geometry.detach())

        if args.motion_region:
            motion = local_motion_loss(pred, tgt, s["motion_points"].to(device),
                                       s["closed"].to(device), m, s["is_real"].to(device),
                                       args.motion_region)
            loss = loss + args.w_motion * motion
            parts["motion_" + args.motion_region] = float(motion.detach())

        if args.w_temporal_face:
            l_time = temporal_loss(pred, tgt, s["landmarks"].to(device), m, s["is_real"].to(device))
            loss = loss + args.w_temporal_face * l_time
            parts["temporal_face"] = float(l_time.detach())

        if args.w_flow > 0:
            # Read the flow the generator actually applies at full resolution,
            # at the sampled target points, and ask it to agree with geometry.
            # fp32 throughout: the target precision is 0.3 px = 0.0024 in
            # normalised units, and fp16 quantises to about 0.001 near 1.0.
            fine = aux["deformation_fine"]
            if fine is None:
                fine = F.interpolate(
                    aux["deformation"].permute(0, 3, 1, 2),
                    size=pred.shape[-2:], mode="bilinear",
                    align_corners=True).permute(0, 2, 3, 1)
            t = s["tgt_xy"].to(device)[:, :, None, :].float()
            g = s["src_xy"].to(device).float()
            ok = s["flow_ok"].to(device).float()[:, None]
            got = F.grid_sample(fine.float().permute(0, 3, 1, 2), t,
                                mode="bilinear", padding_mode="border",
                                align_corners=True)[:, :, :, 0].permute(0, 2, 1)
            l_flow = ((got - g).abs().mean(-1) * ok).sum() / (
                ok.sum() * got.shape[1] + 1e-6)
            wf = flow_weight(step, args.steps, args.w_flow,
                             args.w_flow_end, args.flow_hold)
            loss = loss + wf * l_flow
            parts["w_flow"] = wf
            # logged in pixels, which is the unit every measurement of this
            # defect has been reported in
            parts["flow_px"] = float(l_flow.detach()) * 255. / 2.

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt); scaler.update()
        step += 1

        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + float(v)
        run["loss"] = run.get("loss", 0.0) + float(loss.detach())

        if step % args.log_every == 0:
            n = args.log_every
            el = time.time() - t0
            row = {"step": step, "ips": args.batch * step / max(el, 1e-6),
                   **{k: v / n for k, v in run.items()}}
            print(f"step {step:6d}/{args.steps} | " +
                  " ".join(f"{k} {v:.4f}" for k, v in row.items()
                           if k not in ("step", "ips")) +
                  f" | {row['ips']:.1f} img/s", flush=True)
            logf.write(json.dumps(row) + "\n"); logf.flush()
            run = {}

        if step % args.val_every == 0 or step == args.steps:
            v = validate(model, vl, device, stats, max_batches=val_batches,
                         measure_mouth=args.anatomical_heatmaps)
            print("  val " + "  ".join(
                f"{k.replace('val_l1_','yaw ')} {v[k]:.4f}"
                for k in v if k.startswith("val_l1_")) +
                f"  | overall {v['val_l1']:.4f}"
                + (f"  | flow {v['val_flow_px']:.2f} px" if "val_flow_px" in v else ""),
                flush=True)
            if rvl is not None:
                vr = validate(model, rvl, device, stats, max_batches=20,
                              measure_mouth=args.anatomical_heatmaps)
                print(f"  real holdout (masked) l1 {vr['val_l1']:.4f}"
                      + (f"  mouth {vr['val_mouth_rgb']:.4f}" if "val_mouth_rgb" in vr else ""),
                      flush=True)
                v.update({"real_" + k: x for k, x in vr.items()})
                if vr["val_l1"] < best.get("real", float("inf")):
                    best["real"] = vr["val_l1"]
                    save(step, "best_real.pt")
                    print(f"  new best real l1 {vr['val_l1']:.4f} at step {step}", flush=True)
            logf.write(json.dumps({"step": step, **v}) + "\n"); logf.flush()
            # Keep the best checkpoint, not only the last. The first run of this
            # script saved only last.pt and converged at step ~18k, then drifted
            # until 60k -- so the best weights were overwritten and lost.
            selection_metric = "val_mouth_rgb" if args.mouth_only_tune else "val_l1"
            if v[selection_metric] < best["val"]:
                best.update(val=v[selection_metric], step=step)
                save(step, "best.pt")
                print(f"  new best {selection_metric} {v[selection_metric]:.4f} at step {step}", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            save(step, "last.pt")
    save(step, "last.pt")
    print(f"done at step {step}, {(time.time()-t0)/60:.1f} min")
    print(f"best val {best['val']:.4f} at step {best['step']} -> best.pt")


if __name__ == "__main__":
    main()
