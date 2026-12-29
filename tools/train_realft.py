# coding: utf-8
"""Fine-tune the light receiver's refiner on REAL multi-view frames (Ava-256 training people).

Input: the 50k sparse splat's 32-channel features, rendered from the FRONTAL reference photo at
each camera's viewing angle (exactly the light receiver at test time). Targets, from
tools/prep_realft.py:

    real   the real camera frame, aligned like the benchmark, head crop 256  (LPIPS-VGG + L1)
    gaga   GAGAvatar's own render at the same pose, full frame                (LPIPS-VGG + L1,
           weight --w-teacher): keeps the refiner anchored where photos say nothing

Validation is on held-out TRAINING people (--val), never on the test set: DISTS and LPIPS(alex)
of the head crop against the real frame, the same measure as score.py, per yaw band, next to
GAGAvatar's own render on the same samples. best.pt is saved by mean validation DISTS, in the
same checkpoint format as the starting refiner, so render.py --refiner reads it.

    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/train_realft.py \\
      --data ~/ava256/realft --init ~/lite_runs/splat_refiner/sparse50k_b5/student.pt \\
      --run-dir ~/lite_runs/realft/r1
"""
import argparse
import importlib.util
import json
import random
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MV = ROOT / "files/multiview-bench"
spec = importlib.util.spec_from_file_location("mvrender", MV / "render.py")
mv = importlib.util.module_from_spec(spec); spec.loader.exec_module(mv)

import lpips  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from lite.third_party.dists import DISTS  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.render.fast_refiner import FastRefiner, FastRefinerConfig  # noqa: E402
from semface.render.gagavatar import GAGAvatarRenderer  # noqa: E402

AVA = Path.home() / "ava256"
BANDS = [(0, 25), (25, 55), (55, 96)]


def img(path, flag=cv2.IMREAD_COLOR):
    a = cv2.imread(str(path), flag)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(a).permute(2, 0, 1).float().div(255)
    return torch.from_numpy(a).float().div(255)[None]


def move(avatar, dev):
    """a shallow copy of an Avatar with every tensor in its state on dev (dicts of tensors included)"""
    from copy import copy as _copy
    mv_ = lambda v: v.to(dev, non_blocking=True) if torch.is_tensor(v) else ({k: mv_(x) for k, x in v.items()} if isinstance(v, dict) else v)
    out = _copy(avatar)
    out.state = {k: mv_(v) for k, v in avatar.state.items()}
    return out


FULL_SPLAT = False   # set from --full-splat in main()
LIPFIX = False       # set from --lipfix in main()


class Person:
    def __init__(self, d, r, mapping):
        info = json.loads((d / "samples.json").read_text())
        self.d, self.name, self.samples = d, d.name, info["samples"]
        with np.load(d / "drive.npz") as z:
            drive = dict(z)
        self.motion = mapping(drive["blend"], drive["pose"])["global_pose"]
        if (d / "calib.npy").is_file():           # prep_realft.py --calib photo
            self.motion = mv.apply_calibration(self.motion, np.load(d / "calib.npy"))
        self.exp = drive["expression_code"]
        if LIPFIX and (d / "lipfix.npz").is_file():   # tools/prep_lipfix_train.py: the jaw the final sender sends
            dj = np.load(d / "lipfix.npz")["jaw_delta"][:len(self.exp)]
            self.exp = self.exp.copy()
            self.exp[:, 100] = np.maximum(self.exp[:, 100] + dj, np.minimum(self.exp[:, 100], 0.0))
        self.mouth = json.loads((d / "mouth.json").read_text()) if (d / "mouth.json").is_file() else {}
        self.eyes = json.loads((d / "eyes.json").read_text()) if (d / "eyes.json").is_file() else {}
        ref = cv2.cvtColor(cv2.imread(str(d / "ref.png")), cv2.COLOR_BGR2RGB)
        tracked, _, _ = r.track(ref)
        avatar = r.build_from_tracked(tracked)
        im = torch.as_tensor(np.asarray(tracked["image"]), dtype=torch.float32)
        self.photo = (im / 255 if im.max() > 1.5 else im).half()          # aligned enrolment photo (--refcond)
        pc = np.asarray(tracked["posecode"], np.float32)
        self.refp = dict(expression=np.asarray(tracked["expcode"], np.float32), jaw_pose=pc[3:6].copy(),
                         eye_pose=np.asarray(tracked["eyecode"], np.float32), global_pose=np.zeros(3, np.float32))
        self.sparse = avatar if FULL_SPLAT else mv.sparse_avatar(avatar, 50000)[0]   # --full-splat (26 Dec): GAGAvatar's whole splat
        del avatar
        self.gp = {}
        self.outside_px = None
        self.full = json.loads((d / "full.json").read_text()) if (d / "full.json").is_file() else {}   # prep_hdtf_full.py

    def params(self, s):
        key = (s["cam"],)
        if key not in self.gp:
            self.gp[key] = mv.view_poses(self.motion, s["yaw"], s["pitch"], -1.0, 1.0)
        i = s["frame"]
        return dict(expression=self.exp[i, :100], jaw_pose=self.exp[i, 100:103], eye_pose=self.exp[i, 103:109],
                    global_pose=self.gp[key][i])

    def targets(self, s):
        """real head crop, its mask, GAGAvatar's render, whole aligned real frame (or zeros), rows supervised in it (0 = none)"""
        t = self.d / "t" / s["key"]
        if s.get("teacher_only"):                 # prep_hdtf.py: GAGAvatar at a turned pose, no real frame there
            return torch.zeros(3, 256, 256), torch.zeros(1, 256, 256), img(f"{t}_g.jpg"), \
                torch.zeros(3 if self.outside_px is None else 4, 512, 512), 0
        cut = self.full.get(s["key"], 0)
        full = img(f"{t}_f.jpg") if cut else torch.zeros(3, 512, 512)
        m = (img(f"{t}_m.png", cv2.IMREAD_GRAYSCALE) > 0.5).float()
        if cut and self.outside_px is not None:   # --full-outside: drop the (eroded) head mask from the whole-frame term
            b0, b1, a0, a1 = s["box"]
            head = np.zeros((512, 512), np.uint8)
            head[b0:b1, a0:a1] = cv2.resize((m[0].numpy() * 255).astype(np.uint8), (a1 - a0, b1 - b0), interpolation=cv2.INTER_NEAREST) > 127
            if self.outside_px:
                head = cv2.erode(head, np.ones((2 * self.outside_px + 1,) * 2, np.uint8))
            full = torch.cat([full, torch.from_numpy(1 - head).float()[None]])
        elif self.outside_px is not None:
            full = torch.cat([full, torch.zeros(1, 512, 512)])
        return img(f"{t}.jpg"), m, img(f"{t}_g.jpg"), full, cut


def lowpass(x, lo=0.34, hi=0.42):
    """Remove what folds back when a ~376 px head crop is shrunk to 256 (fold = 0.34 cycles/px): full pass
    below lo, nothing above hi, on either axis. Without it the real-frame loss sees a pixel-level
    checkerboard as extra texture and rewards it (RESULTS.md, 20 Dec 2026)."""
    with torch.autocast("cuda", enabled=False):
        f = torch.fft.fftfreq(x.shape[-1], device=x.device).abs()
        w = 0.5 - 0.5 * torch.cos(torch.pi * ((hi - f) / (hi - lo)).clamp(0, 1))
        return torch.fft.ifft2(torch.fft.fft2(x.float()) * (w[:, None] * w[None])).real


def colour_gain(real, gaga_crop, mask):
    """One RGB gain per sample that gives the real frame GAGAvatar's mean head colour. GAGAvatar takes its colour
    from the enrolment photo; the studio's cameras do not, and a refiner supervised with them tints every other
    video (RESULTS.md, 20 Dec 2026)."""
    k = mask * (gaga_crop.amax(1, keepdim=True) > 12 / 255)
    gain = ((gaga_crop * k).sum((2, 3)) / (real * k).sum((2, 3)).clamp(min=1e-3)).clamp(0.5, 2.0)
    return torch.where(k.sum((2, 3)) > 500, gain, torch.ones_like(gain))[..., None, None]


def match_colour(real, gaga_crop, mask):
    return (real * colour_gain(real, gaga_crop, mask)).clamp(0, 1)


def above(x, cuts, region=None):
    """whole 512 frames -> 256, black at and below each sample's cut row (the torso is not aligned), and outside
    `region` (B,1,512,512) when given"""
    rows = torch.arange(x.shape[-2], device=x.device)[None, None, :, None]
    keep = (rows < torch.tensor(cuts, device=x.device)[:, None, None, None]).to(x.dtype)
    if region is not None:
        keep = keep * region
    return F.interpolate(x * keep, size=256, mode="area")


def outside(gaga, r=9):
    """1 where GAGAvatar's render has nothing within r pixels: any light there is glow."""
    return 1 - F.max_pool2d((gaga.amax(1, keepdim=True) > 12 / 255).float(), 2 * r + 1, 1, r)


def crop(pred, boxes, masks):
    """(B,3,512,512) -> head crops (B,3,256,256), black outside the head mask, as score.py."""
    out = [F.interpolate(p[None, :, y0:y1, x0:x1], size=(256, 256), mode="area")[0] for p, (y0, y1, x0, x1) in zip(pred, boxes)]
    return torch.stack(out) * masks


def mouth_grid(cs, S=192, L=48, R=144, Y=84):
    """(n,4) mouth corners (ax, ay, bx, by; 512 px, continuous) -> grid_sample grid (n,S,S,2): the corners land at
    (L, Y) and (R, Y) of an S px crop, as tools/mouth_score.py cuts its crops (align_corners=False)"""
    a, b = cs[:, :2], cs[:, 2:]
    d = b - a
    ln = d.norm(dim=1, keepdim=True).clamp(min=1e-3)
    u = d / ln
    perp = torch.stack([-u[:, 1], u[:, 0]], 1)
    k = ln / (R - L)
    j = torch.arange(S, device=cs.device, dtype=torch.float32) + 0.5
    X, Yg = j[None, :].expand(S, S), j[:, None].expand(S, S)
    src = a[:, None, None, :] + (X - L)[None, ..., None] * k[:, None, None] * u[:, None, None, :] \
        + (Yg - Y)[None, ..., None] * k[:, None, None] * perp[:, None, None, :]
    return src / 256.0 - 1.0


def eye_grid(es, W=256, H=96, L=32, R=224, Y=48):
    """(n,4) outer eye corners (MediaPipe 33 and 263; 512 px) -> grid_sample grid (n,H,W,2): a strip over both eyes"""
    a, b = es[:, :2], es[:, 2:]
    d = b - a
    ln = d.norm(dim=1, keepdim=True).clamp(min=1e-3)
    u = d / ln
    perp = torch.stack([-u[:, 1], u[:, 0]], 1)
    k = ln / (R - L)
    jx = torch.arange(W, device=es.device, dtype=torch.float32) + 0.5
    jy = torch.arange(H, device=es.device, dtype=torch.float32) + 0.5
    X, Yg = jx[None, :].expand(H, W), jy[:, None].expand(H, W)
    src = a[:, None, None, :] + (X - L)[None, ..., None] * k[:, None, None] * u[:, None, None, :] \
        + (Yg - Y)[None, ..., None] * k[:, None, None] * perp[:, None, None, :]
    return src / 256.0 - 1.0


def mouth_ellipse(cs, W=512):
    """(n,4) mouth corners -> (n,1,W,W) soft ellipse over lips and teeth (1 inside, 0 beyond 1.3x the radius)"""
    a, b = cs[:, :2], cs[:, 2:]
    d = b - a
    ln = d.norm(dim=1).clamp(min=1e-3)
    u = d / ln[:, None]
    perp = torch.stack([-u[:, 1], u[:, 0]], 1)
    c = (a + b) / 2 + 0.15 * ln[:, None] * perp
    j = torch.arange(W, device=cs.device, dtype=torch.float32) + 0.5
    X, Yg = j[None, :].expand(W, W), j[:, None].expand(W, W)
    dx, dy = X[None] - c[:, 0, None, None], Yg[None] - c[:, 1, None, None]
    pu = (dx * u[:, 0, None, None] + dy * u[:, 1, None, None]) / (0.75 * ln[:, None, None])
    pv = (dx * perp[:, 0, None, None] + dy * perp[:, 1, None, None]) / (0.55 * ln[:, None, None])
    return ((1.3 - (pu ** 2 + pv ** 2).sqrt()) / 0.3).clamp(0, 1)[:, None]


class LipCritic(torch.nn.Module):
    """Projected patch critic on 192 px mouth crops, after LivePortrait's lip discriminator (D_lip). The features are the
    frozen LPIPS-VGG network's relu2_2 / relu3_3 / relu4_3, so only three small spectral-normalised heads learn: a
    critic on frozen pretrained features learns in hundreds of steps, not the ~10,000 a scratch critic needed here
    (CLAUDE.md section 3). Training only: the receiver itself is unchanged."""
    def __init__(self, lp):
        super().__init__()
        self.lp = [lp]                                       # not a submodule: its weights stay frozen and unsaved
        sn = torch.nn.utils.spectral_norm
        def head(c):
            return torch.nn.Sequential(sn(torch.nn.Conv2d(c, 64, 3, 1, 1)), torch.nn.LeakyReLU(0.2),
                                       sn(torch.nn.Conv2d(64, 64, 3, 1, 1)), torch.nn.LeakyReLU(0.2),
                                       sn(torch.nn.Conv2d(64, 1, 1)))
        self.heads = torch.nn.ModuleList([head(128), head(256), head(512)])

    def forward(self, x):                                    # x in 0..1 -> list of patch-logit maps
        lp = self.lp[0]
        f = lp.net(lp.scaling_layer(x * 2 - 1))
        return [h(z) for h, z in zip(self.heads, (f[1], f[2], f[3]))]


def lip_aug(x, pad=8):
    """the same kind of random shift (up to +-pad px) and horizontal flip for real and fake crops (DiffAugment style)"""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    d = torch.randint(0, 2 * pad + 1, (n, 2)).tolist()
    fl = torch.rand(n).tolist()
    out = [xp[i:i + 1, :, dy:dy + h, dx:dx + w] for i, (dy, dx) in enumerate(d)]
    return torch.cat([o.flip(3) if f < 0.5 else o for o, f in zip(out, fl)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, action="append",
                    help="repeatable: several data folders (e.g. studio and HDTF); a batch item picks a folder uniformly, then a person")
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val", default="BLY735,AJR151", help="held-out TRAINING people")
    ap.add_argument("--exclude", default="", help="people left out entirely (neither training nor validation)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w-l1", type=float, default=1.0)
    ap.add_argument("--w-teacher", type=float, default=0.5)
    ap.add_argument("--teacher-res", type=int, default=256, choices=(256, 512),
                    help="resolution of the teacher term. 256 (r1, r2) leaves patterns near the 512 px Nyquist "
                         "frequency unconstrained: they produced a visible grid (RESULTS.md, non-Ava check)")
    ap.add_argument("--antialias", action="store_true",
                    help="low-pass the render before the real-frame loss AND before validation, so a checkerboard "
                         "cannot fold into rewarded texture or win the checkpoint choice")
    ap.add_argument("--w-hf", type=float, default=0.0,
                    help="weight of L1 between the finest frequencies of the render and of GAGAvatar's render")
    ap.add_argument("--match-colour", action="store_true",
                    help="give each real target GAGAvatar's mean head colour (training and validation)")
    ap.add_argument("--w-glow", type=float, default=0.0, help="weight of L1 on light outside the rendered head")
    ap.add_argument("--w-tint", type=float, default=0.0,
                    help="weight of |mean head colour / GAGAvatar's - 1|, per sample and channel (VGG barely sees it)")
    ap.add_argument("--w-full", type=float, default=0.0,
                    help="weight of the WHOLE-FRAME real loss above the chin line (prep_hdtf_full.py targets: hair edge "
                         "and black background included), on samples with an accepted alignment and silhouette IoU >= --full-min-iou")
    ap.add_argument("--full-min-iou", type=float, default=0.9)
    ap.add_argument("--full-outside", type=int, default=None, metavar="PX",
                    help="whole-frame term only OUTSIDE the head mask eroded by PX (hair edge + background); the head "
                         "itself stays with the sharper head-crop loss")
    ap.add_argument("--avatars-on-cpu", action="store_true",
                    help="keep every person's splat in main memory and copy it to the GPU per sample (shared, full GPU)")
    ap.add_argument("--accum", type=int, default=1, help="split each batch into this many passes (same batch, less GPU memory)")
    ap.add_argument("--keep-all", action="store_true", help="also save every validated checkpoint")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr-new", type=float, default=0.0,
                    help="learning rate for the RefRefiner's new parts (photo encoder, attention); default = --lr (addendum (w))")
    ap.add_argument("--refcond", type=int, default=0, metavar="LEVEL",
                    help="27 Dec, addendum (v): wrap the refiner in lite.ref_refiner.RefRefiner (cross-attention to the "
                         "enrolment photo at this encoder level; zero-initialised, so step 0 = the init refiner)")
    ap.add_argument("--real-frac", type=float, default=0.0,
                    help="if > 0 and a person has teacher-only samples (prep_hdtf.py), draw a real sample with this probability")
    ap.add_argument("--track-cache", type=Path, default=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    ap.add_argument("--dyn-teacher", action="store_true",
                    help="inside the expression-driven region (where the splat changes between this sample's expression and a "
                         "neutral one: mouth, jaw, eyes), the head-crop target is GAGAvatar's render, not the real frame; the real "
                         "frame supervises everything else. The real frame never matches the tracked expression exactly, and "
                         "averaging over that mismatch damps motion (RESULTS.md, 26 Dec 2026)")
    ap.add_argument("--dyn-thr", type=float, default=0.03, help="splat RGB change that counts as expression-driven")
    ap.add_argument("--dyn-grow", type=int, default=12, help="px the expression region is dilated and then softened by, at 512")
    ap.add_argument("--full-splat", action="store_true", help="train on the full GAGAvatar splat instead of the 50k sparse one")
    ap.add_argument("--w-pair", type=float, default=0.0,
                    help="weight of the expression-CHANGE loss: each micro-batch is one person, and for every two of its real, "
                         "photometrically aligned samples from the same camera, L1 between the change of the render and the "
                         "change of the real frame inside both head masks. Penalises errors that vary with expression, i.e. a "
                         "refiner that flattens the mouth between frames (RESULTS.md, test1 FVD, 25 Dec 2026)")
    ap.add_argument("--w-tpair", type=float, default=0.0,
                    help="weight of the TEACHER expression-change loss: each micro-batch is one person, and for every two of its "
                         "samples from the same camera, L1 between the change of our render and the change of GAGAvatar's render, "
                         "inside both head masks. A constant colour or style offset from GAGAvatar costs nothing; only motion that "
                         "differs from GAGAvatar's does, so the real-frame look stays while the amount of motion follows GAGAvatar "
                         "(RESULTS.md, test1 FVD probe, 26 Dec 2026). Unlike --w-pair, the target change has no tracking mismatch")
    ap.add_argument("--tpair-pool", type=int, default=1,
                    help="compare the two changes after averaging over blocks of this many px of the 256 px head crop (8 -> 32x32 "
                         "cells): coarse motion only, not GAGAvatar's frame-to-frame texture changes. Only cells wholly inside "
                         "both head masks count. r16 (pool 1, weight 8) mostly chased texture and lost 9 points of validation")
    ap.add_argument("--lipfix", action="store_true",
                    help="drive with each person's lipfix.npz jaw (tools/prep_lipfix_train.py), as the final sender does")
    ap.add_argument("--live-teacher", action="store_true",
                    help="GAGAvatar's target rendered now from the same codes (its StyleUNet on the splat features) instead of the "
                         "t/*_g.jpg made at prep time; required with --lipfix, whose jaw the stored renders do not have")
    ap.add_argument("--w-mouth", type=float, default=0.0,
                    help="weight of LPIPS-VGG + L1 on a 192 px mouth crop (corners from mouth.json) of the 512 output against "
                         "the 512 whole real frame; inside a mouth ellipse the GAGAvatar teacher term is switched off")
    ap.add_argument("--w-eye", type=float, default=0.0,
                    help="eye strip (both eyes, MediaPipe corners from tools/prep_eye_train.py) at full resolution against "
                         "the real whole frame, LPIPS-VGG + L1 (28 Dec: r20a draws smaller blinks than GAGAvatar on the same codes)")
    ap.add_argument("--w-gan-eye", type=float, default=0.0,
                    help="weight of a hinge GAN term from a second critic (same design as LipCritic) on the eye strips "
                         "(28 Dec: the eye term alone, r21, made the eyes and brows softer and cost face LPIPS)")
    ap.add_argument("--eye-shift", type=int, default=0, metavar="P",
                    help="eye term: per sample, the smallest loss over target shifts of -P/0/+P px in x and y (9 shifts), "
                         "so a 1-2 px misplacement of the rendered eyes against the real frame is not averaged into blur")
    ap.add_argument("--eye-extra", type=int, default=0, metavar="K",
                    help="K extra samples per micro-batch for the eye term only, half of them from frames with the eyes "
                         "closing (eye ratio below the person's 15th percentile)")
    ap.add_argument("--mouth-extra", type=int, default=0, metavar="K",
                    help="per micro-batch, K more training samples with a usable mouth crop, used only for the mouth terms "
                         "(--w-mouth, --w-gan-mouth); the main batch and its losses are unchanged")
    ap.add_argument("--w-gan-mouth", type=float, default=0.0,
                    help="weight of the hinge GAN term from LipCritic on the 192 px mouth crops (after LivePortrait's D_lip)")
    ap.add_argument("--gan-warmup", type=int, default=300, help="steps the lip critic trains alone before the GAN term acts")
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--all-alignments", dest="ecc_only", action="store_false",
                    help="also supervise with real frames whose photometric alignment was rejected")
    args = ap.parse_args()
    global FULL_SPLAT, LIPFIX
    FULL_SPLAT = args.full_splat
    LIPFIX = args.lipfix
    if args.lipfix and not args.live_teacher:
        raise SystemExit("--lipfix needs --live-teacher: the stored GAGAvatar renders carry the old jaw (r19a/b, 28 Dec)")
    test = set()
    if (AVA / "test_ids.txt").is_file():         # deleted with ~/ava256 by the admin, 22 Dec 2026
        test = {l.strip().split("--")[-1] for l in (AVA / "test_ids.txt").read_text().splitlines()
                if l.strip() and not l.startswith("#")}
    test |= set(json.loads((ROOT / "files/hdtf-bench/split.json").read_text())["test"])        # HDTF TEST speakers
    spent = ROOT / "files/multiview-bench/spent_ava_ids.txt"
    if spent.is_file():
        test |= {l.strip() for l in spent.read_text().splitlines() if l.strip() and not l.startswith("#")}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0")
    r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=args.track_cache)
    r.load()
    # Read the tracking cache once (27 Dec). The renderer re-reads the whole file on every track(); the merged
    # r18 cache is 3.7 GB, so each person took ~16 s to load (~4 h for ~900 people). Same tracked dicts as before,
    # copied on read so nothing is shared between people; a miss is tracked and kept in memory only.
    class _OnceCache(dict):
        def __getitem__(self, k):
            return deepcopy(dict.__getitem__(self, k))
    _tc = _OnceCache(r._read_cache())
    _tc_miss = []
    r._read_cache = lambda: _tc
    r._write_cache = lambda c: _tc_miss.append(1)
    print(f"tracking cache: {len(_tc)} entries, read once", flush=True)
    mapping = ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    people = []
    excluded = {x for x in args.exclude.split(",") if x}
    for gi, root in enumerate(args.data):
        for d in sorted(root.iterdir()):
            if d.name in excluded:
                continue
            if (d / "samples.json").is_file():
                if d.name in test:
                    raise SystemExit(f"{d.name} is a TEST person; refusing")
                people.append(Person(d, r, mapping))
                people[-1].group = gi
                people[-1].outside_px = args.full_outside
                if args.avatars_on_cpu:
                    people[-1].sparse = move(people[-1].sparse, "cpu")
                    torch.cuda.empty_cache()
    print(f"loaded {len(people)} people; tracking-cache misses (tracked now, not saved): {len(_tc_miss)}", flush=True)
    val_names = set(args.val.split(","))
    train = [p for p in people if p.name not in val_names]
    val = [p for p in people if p.name in val_names]
    print(f"train {[p.name for p in train]} ({sum(len(p.samples) for p in train)} samples), "
          f"val {[p.name for p in val]}", flush=True)
    vrng = random.Random(1)
    # validate only where the photometric alignment was accepted: elsewhere the target can be
    # off by a whole pose (BGR645, BMP511: GAGAvatar's head pitched up vs the photo)
    vset = [(p, s) for p in val for s in p.samples if s.get("ecc") is not None]
    vset = vrng.sample(vset, min(args.val_n, len(vset)))

    ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
    from lite.ref_refiner import RefRefiner, build as build_refiner, ref_config
    model = build_refiner(ckpt)
    if args.refcond and not isinstance(model, RefRefiner):
        model = RefRefiner(model, level=args.refcond)
    model = model.to(dev).train()
    refcond = isinstance(model, RefRefiner)
    print("refiner:", type(model).__name__, sum(q.numel() for q in model.parameters()), "params", flush=True)
    if refcond and args.lr_new:
        new = [q for n, q in model.named_parameters() if not n.startswith("base.")]
        old = [q for n, q in model.named_parameters() if n.startswith("base.")]
        opt = torch.optim.Adam([{"params": old, "lr": args.lr}, {"params": new, "lr": args.lr_new}])
        print(f"lr {args.lr} for {sum(q.numel() for q in old)} base params, {args.lr_new} for {sum(q.numel() for q in new)} new", flush=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = torch.amp.GradScaler()

    def mouth_ok(p, s):
        c, cut = p.mouth.get(s["key"]), p.full.get(s["key"], 0)
        return c is not None and (s.get("ecc") is not None or not args.ecc_only) and cut > 0 \
            and s.get("iou", 0) >= args.full_min_iou and max(c[1], c[3]) + 0.6 * abs(c[2] - c[0]) < cut
    mouth_pool = [(p, s) for p in train for s in p.samples if mouth_ok(p, s)] if args.mouth_extra else []
    if args.mouth_extra:
        if refcond or not mouth_pool:
            raise SystemExit("--mouth-extra needs mouth.json crops (tools/prep_lipfix_train.py) and no --refcond")
        print(f"mouth pool: {len(mouth_pool)} samples from {len({p.name for p, _ in mouth_pool})} training people", flush=True)
    def eye_ok(p, s):
        e, cut = p.eyes.get(s["key"]), p.full.get(s["key"], 0)
        return e is not None and (s.get("ecc") is not None or not args.ecc_only) and cut > 0 \
            and s.get("iou", 0) >= args.full_min_iou and max(e[1], e[7]) + 0.3 * abs(e[6] - e[0]) < cut
    eye_pool, blink_pool = [], []
    if args.w_eye:
        for p in train:
            ok = [s for s in p.samples if eye_ok(p, s)]
            if len(ok) < 5:
                continue
            ears = np.array([min(p.eyes[s["key"]][8], p.eyes[s["key"]][9]) for s in ok])
            lo = np.percentile(ears, 15)
            eye_pool += [(p, s) for s in ok]
            blink_pool += [(p, s) for s, e in zip(ok, ears) if e <= lo]
        if refcond or not eye_pool:
            raise SystemExit("--w-eye needs eyes.json (tools/prep_eye_train.py) and no --refcond")
        print(f"eye pool: {len(eye_pool)} samples ({len(blink_pool)} with the eyes closing) from "
              f"{len({p.name for p, _ in eye_pool})} training people", flush=True)
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    vgg_sp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(dev).eval() if args.w_mouth else None
    alex = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dists = DISTS().to(dev).eval()
    for m in (vgg, alex, dists) + ((vgg_sp,) if vgg_sp is not None else ()):
        for q in m.parameters():
            q.requires_grad_(False)

    critic = optd = None
    if args.w_gan_mouth:
        critic = LipCritic(vgg).to(dev).train()
        optd = torch.optim.Adam(critic.heads.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
        print(f"lip critic: {sum(q.numel() for q in critic.heads.parameters())} trainable params on frozen VGG features", flush=True)
    ecritic = optde = None
    if args.w_gan_eye:
        ecritic = LipCritic(vgg).to(dev).train()
        optde = torch.optim.Adam(ecritic.heads.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
        print(f"eye critic: {sum(q.numel() for q in ecritic.heads.parameters())} trainable params on frozen VGG features", flush=True)
    if (args.w_gan_eye or args.eye_shift) and not args.w_eye:
        raise SystemExit("--w-gan-eye and --eye-shift work on the eye strips of --w-eye")
    see = lowpass if args.antialias else (lambda x: x)      # what the real-frame loss and validation look at

    def features(batch):
        if args.avatars_on_cpu:
            return torch.cat([r.render_features(move(p.sparse, dev), p.params(s)) for p, s in batch])
        return torch.cat([r.render_features(p.sparse, p.params(s)) for p, s in batch])

    def ref_inputs(batch):
        """the splat at each item's photo codes and the aligned photo (--refcond); rendered in fp32, outside autocast"""
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            xr = torch.cat([r.render_features(move(p.sparse, dev) if args.avatars_on_cpu else p.sparse, p.refp) for p, _ in batch])
        return xr, torch.stack([p.photo for p, _ in batch]).to(dev).float()

    def reference(batch):
        """keys/values of each item's enrolment photo (None without --refcond); differentiable"""
        return model.reference(*ref_inputs(batch)) if refcond else None

    def dyn_mask(batch, x):
        """(B,1,512,512) soft mask of where the expression moves the splat, from a second, neutral-expression splat render"""
        neutral = []
        for p, s in batch:
            q = p.params(s)
            q = dict(q, expression=np.zeros_like(q["expression"]), jaw_pose=np.zeros_like(q["jaw_pose"]),
                     eye_pose=np.zeros_like(q["eye_pose"]))
            neutral.append(r.render_features(move(p.sparse, dev) if args.avatars_on_cpu else p.sparse, q))
        d = (x[:, :3].float() - torch.cat(neutral)[:, :3].float()).abs().amax(1, keepdim=True)
        m = (d > args.dyn_thr).float()
        g = args.dyn_grow
        m = F.max_pool2d(m, 2 * g + 1, 1, g)
        return F.avg_pool2d(m, 2 * g + 1, 1, g, count_include_pad=False)

    @torch.no_grad()
    def validate():
        model.eval()
        rows, hf, col, fulls = [], [], [], []
        for k in range(0, len(vset), 8):
            b = vset[k:k + 8]
            xb = features(b)
            pred = model(xb, reference(b)).float().clamp(0, 1) if refcond else model(xb).float().clamp(0, 1)
            tg = [p.targets(s) for p, s in b]
            real = torch.stack([t[0] for t in tg]).to(dev)
            mask = torch.stack([t[1] for t in tg]).to(dev)
            gaga = r.refine(xb).float().clamp(0, 1) if args.live_teacher else torch.stack([t[2] for t in tg]).to(dev)
            boxes = [s["box"] for _, s in b]
            for i, (p, s) in enumerate(b):
                if tg[i][4]:
                    ff, cc = torch.stack([tg[i][3][:3]]).to(dev), [tg[i][4]]
                    fr = above(ff * colour_gain(real[i:i + 1], crop(gaga[i:i + 1], boxes[i:i + 1], mask[i:i + 1]), mask[i:i + 1]), cc).clamp(0, 1)
                    fulls.append((float(alex(above(see(pred[i:i + 1]), cc) * 2 - 1, fr * 2 - 1)),
                                  float(alex(above(see(gaga[i:i + 1]), cc) * 2 - 1, fr * 2 - 1))))
            hf.append([float((q - lowpass(q, 0.42, 0.47)).square().mean()) for q in (pred, gaga)])
            pc, gc = crop(see(pred), boxes, mask), crop(see(gaga), boxes, mask)
            if args.match_colour:
                real = match_colour(real, gc, mask)
            bg, km = outside(gaga), mask * (gc.amax(1, keepdim=True) > 12 / 255)
            col.append([float((pred * bg).sum() / bg.sum() / 3 * 255)] + [float(v) for v in ((pc * km).sum((0, 2, 3)) / (gc * km).sum((0, 2, 3)) - 1) * 100])
            for i, (_, s) in enumerate(b):
                rows.append({"yaw": abs(s["yaw"]), "group": b[i][0].group,
                             "m": (float(dists(pc[i:i + 1], real[i:i + 1])), float(alex(pc[i:i + 1] * 2 - 1, real[i:i + 1] * 2 - 1))),
                             "g": (float(dists(gc[i:i + 1], real[i:i + 1])), float(alex(gc[i:i + 1] * 2 - 1, real[i:i + 1] * 2 - 1)))})
        model.train()
        h = np.sum(hf, 0)
        c = np.mean(col, 0).round(2).tolist()
        out = {"hf_ratio": float(np.sqrt(h[0] / h[1])), "glow": c[0], "tint_rgb_pct": c[1:]}      # finest detail over GAGAvatar's, 1 = same
        for lo, hi in BANDS + [(0, 96)]:
            sel = [x for x in rows if lo <= x["yaw"] < hi]
            if sel:
                m = np.mean([x["m"] for x in sel], 0); g = np.mean([x["g"] for x in sel], 0)
                out[f"{lo}-{hi}"] = {"n": len(sel), "dists": float(m[0]), "lpips": float(m[1]),
                                     "dists_vs_gaga_pct": float(100 * (m[0] / g[0] - 1)),
                                     "lpips_vs_gaga_pct": float(100 * (m[1] / g[1] - 1))}
        for gi in sorted({x["group"] for x in rows}):
            sel = [x for x in rows if x["group"] == gi]
            m = np.mean([x["m"] for x in sel], 0); g = np.mean([x["g"] for x in sel], 0)
            out[f"group{gi}"] = {"n": len(sel), "dists_vs_gaga_pct": float(100 * (m[0] / g[0] - 1)),
                                 "lpips_vs_gaga_pct": float(100 * (m[1] / g[1] - 1))}
        if fulls:
            f = np.mean(fulls, 0)
            out["full"] = {"n": len(fulls), "lpips": float(f[0]), "lpips_vs_gaga_pct": float(100 * (f[0] / f[1] - 1))}
        return out

    for p in people:
        p.real = [s for s in p.samples if not s.get("teacher_only")]
        p.side = [s for s in p.samples if s.get("teacher_only")]

    groups = [[p for p in train if p.group == gi] for gi in range(len(args.data))]
    groups = [g for g in groups if g]

    def pick_person():
        return rng.choice(train) if len(groups) < 2 else rng.choice(rng.choice(groups))

    def draw(p):
        if args.real_frac > 0 and p.side and p.real:
            return rng.choice(p.real if rng.random() < args.real_frac else p.side)
        return rng.choice(p.samples)

    log = (args.run_dir / "log.jsonl").open("a")
    best = None
    t0 = time.time()
    run = {"loss": 0.0, "real": 0.0, "teacher": 0.0, "pair": 0.0, "mouth": 0.0, "gan": 0.0, "eye": 0.0, "gan_eye": 0.0, "n": 0, "d": 0.0, "dr": 0.0, "df": 0.0, "nd": 0, "de": 0.0, "nde": 0, "eshift0": 0.0, "nes": 0}

    def draw_like(p, s):
        """a second sample of person p drawn as draw() would, preferring the same camera and kind (real / teacher-only)"""
        pool = [x for x in p.samples if x is not s and x["cam"] == s["cam"] and bool(x.get("teacher_only")) == bool(s.get("teacher_only"))]
        if s.get("ecc") is not None and any(x.get("ecc") is not None for x in pool):    # so the change loss can apply
            pool = [x for x in pool if x.get("ecc") is not None]
        return rng.choice(pool) if pool else draw(p)

    def micro_batch(n):
        if not (args.w_pair or args.w_tpair):
            return [(p, draw(p)) for p in (pick_person() for _ in range(n))]
        p = pick_person(); s0 = draw(p)            # one person per micro-batch; each sample still drawn as draw() would
        return [(p, s0)] + [(p, draw_like(p, s0)) for _ in range(n - 1)]
    for step in range(args.steps + 1):
        if step % args.val_every == 0:
            v = validate()
            all_ = v["0-96"]
            line = {"step": step, "val": v, "train": {k: run[k] / max(run["n"], 1) for k in ("loss", "real", "teacher", "pair", "mouth", "gan", "eye", "gan_eye")},
                    "critic": {k: run[k] / max(run["nd"], 1) for k in ("d", "dr", "df")},
                    "eye_critic": run["de"] / max(run["nde"], 1), "eye_unshifted": run["eshift0"] / max(run["nes"], 1),
                    "min": round((time.time() - t0) / 60, 1)}
            log.write(json.dumps(line) + "\n"); log.flush()
            print(f"step {step:5d}  " + "  ".join(f"{b}: {x['dists_vs_gaga_pct']:+.1f}%/{x['lpips_vs_gaga_pct']:+.1f}%"
                                                  for b, x in v.items() if "-" in b) +
                  "".join(f"  {b}: {x['dists_vs_gaga_pct']:+.1f}%/{x['lpips_vs_gaga_pct']:+.1f}%" for b, x in v.items() if b.startswith("group")) +
                  (f"  full LPIPS {v['full']['lpips_vs_gaga_pct']:+.1f}%" if "full" in v else "") + f"  hf x{v['hf_ratio']:.2f} glow {v['glow']} tint {v['tint_rgb_pct']}" + f"  (DISTS/LPIPS vs GAGAvatar) "
                  f"train {line['train']['loss']:.4f}  {line['min']} min" +
                  (f"  critic hinge {line['critic']['d']:.3f} real {line['critic']['dr']:+.2f} fake {line['critic']['df']:+.2f} gan {line['train']['gan']:+.3f}" if critic is not None else "") +
                  (f"  eye critic hinge {line['eye_critic']:.3f} gan {line['train']['gan_eye']:+.3f}" if ecritic is not None else "") +
                  (f"  eye best shift = none {line['eye_unshifted']:.2f}" if args.eye_shift else ""), flush=True)
            run = {"loss": 0.0, "real": 0.0, "teacher": 0.0, "pair": 0.0, "mouth": 0.0, "gan": 0.0, "eye": 0.0, "gan_eye": 0.0, "n": 0, "d": 0.0, "dr": 0.0, "df": 0.0, "nd": 0, "de": 0.0, "nde": 0, "eshift0": 0.0, "nes": 0}
            if args.keep_all or best is None or all_["dists"] < best:
                is_best = best is None or all_["dists"] < best
                best = all_["dists"] if is_best else best
                out = deepcopy(ckpt)
                out["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                out.pop("ema", None)
                if refcond:
                    out["refcond"] = ref_config(model)
                out["meta"] = {**{k: ckpt["meta"].get(k) for k in ("preset",)}, "realft": vars(args) | {
                    "data": [str(x) for x in args.data], "init": str(args.init), "run_dir": str(args.run_dir)},
                    "step": step, "val": v}
                if is_best:
                    torch.save(out, args.run_dir / "best.pt")
                if args.keep_all:
                    torch.save(out, args.run_dir / f"step{step:05d}.pt")
        if step == args.steps:
            break
        opt.zero_grad(set_to_none=True)
        for micro in range(args.accum):       # gradient accumulation: same batch, less memory
            batch = micro_batch(args.batch // args.accum)
            with torch.no_grad():
                x = features(batch)
                tg = [p.targets(s) for p, s in batch]
                real = torch.stack([t[0] for t in tg]).to(dev)
                mask = torch.stack([t[1] for t in tg]).to(dev)
                gaga = torch.stack([t[2] for t in tg]).to(dev)
                if args.live_teacher:
                    live = r.refine(x).float().clamp(0, 1)
                    if step == 0 and micro == 0:
                        jd = [float(np.abs(p.exp[s['frame'], 100] - np.load(p.d / 'drive.npz')['expression_code'][s['frame'], 100])) for p, s in batch]
                        print(f"live teacher: mean |live - stored| {[round(float((live[i] - gaga[i]).abs().mean()), 4) for i in range(len(batch))]} "
                              f"(jaw change {[round(v, 3) for v in jd]})", flush=True)
                    gaga = live
            xr = ref_inputs(batch) if refcond else None
            with torch.autocast("cuda", dtype=torch.float16):
                pred = (model(x, model.reference(*xr)) if refcond else model(x)).float()
            pc = crop(see(pred), [s["box"] for _, s in batch], mask)
            if args.match_colour:
                real = match_colour(real, crop(gaga, [s["box"] for _, s in batch], mask), mask)
            if args.dyn_teacher:
                with torch.no_grad():
                    mc = crop(dyn_mask(batch, x), [s["box"] for _, s in batch], mask)
                    real = real * (1 - mc) + crop(gaga, [s["box"] for _, s in batch], mask) * mc
                    if step == 0 and micro == 0:
                        dbg = torch.cat([torch.cat([real[i], mc[i].expand(3, -1, -1), pc[i].detach()], 2) for i in range(len(batch))], 1)
                        cv2.imwrite(str(args.run_dir / "dyn_debug.jpg"), (dbg.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).clip(0, 255).astype(np.uint8))
                        print(f"dyn-teacher: mean masked share of the head crop {float(mc.sum() / mask.sum().clamp(min=1)):.3f}", flush=True)
            # real-frame loss only where the photometric alignment was accepted (prep_realft.py "ecc");
            # silhouette-only alignments are too loose on profiles to supervise pixels with
            w = torch.tensor([1.0 if (s.get("ecc") is not None or not args.ecc_only) else 0.0 for _, s in batch], device=dev)
            per = vgg(pc * 2 - 1, real * 2 - 1).flatten() + args.w_l1 * (pc - real).abs().flatten(1).mean(1)
            l_real = (w * per).sum() / w.sum().clamp(min=1)
            if args.w_full:
                cuts = [t[4] for t in tg]
                wf = torch.tensor([float(w[i] > 0 and cuts[i] > 0 and s.get("iou", 0) >= args.full_min_iou) for i, (_, s) in enumerate(batch)], device=dev)
                if wf.sum() > 0:
                    full = torch.stack([t[3] for t in tg]).to(dev)
                    region = full[:, 3:] if full.shape[1] == 4 else None
                    full = full[:, :3]
                    gain = colour_gain(torch.stack([t[0] for t in tg]).to(dev), crop(gaga, [s["box"] for _, s in batch], mask), mask) \
                        if args.match_colour else 1.0
                    fr, fp = above(full * gain, cuts, region).clamp(0, 1), above(see(pred), cuts, region)
                    per_f = vgg(fp * 2 - 1, fr * 2 - 1).flatten() + args.w_l1 * (fp - fr).abs().flatten(1).mean(1)
                    l_real = l_real + args.w_full * (wf * per_f).sum() / wf.sum()
            M, l_mouth, l_gan = None, torch.zeros((), device=dev), torch.zeros((), device=dev)
            mcp, mcr = [], []
            if args.w_mouth or args.w_gan_mouth:            # --w-mouth: the mouth at full resolution against the real frame, not GAGAvatar
                cuts = [t[4] for t in tg]
                sel, cs = [], []
                for i, (p_, s_) in enumerate(batch):
                    c = p_.mouth.get(s_["key"])
                    if c is not None and w[i] > 0 and cuts[i] > 0 and s_.get("iou", 0) >= args.full_min_iou \
                            and max(c[1], c[3]) + 0.6 * abs(c[2] - c[0]) < cuts[i]:
                        sel.append(i); cs.append(c)
                M = torch.zeros(len(batch), 1, 512, 512, device=dev)
                if sel:
                    cs_t = torch.tensor(cs, device=dev, dtype=torch.float32)
                    M[sel] = mouth_ellipse(cs_t)
                    with torch.no_grad():
                        fm = torch.stack([tg[i][3][:3] for i in sel]).to(dev)
                        if args.match_colour:
                            fm = fm * colour_gain(torch.stack([tg[i][0] for i in sel]).to(dev),
                                                  crop(gaga[sel], [batch[i][1]["box"] for i in sel], mask[sel]), mask[sel])
                        g = mouth_grid(cs_t)
                        cr = F.grid_sample(fm.clamp(0, 1), g, mode="bilinear", align_corners=False)
                    cp = F.grid_sample(see(pred)[sel], g, mode="bilinear", align_corners=False)
                    mcp.append(cp); mcr.append(cr)
                    if step == 0 and micro == 0:
                        ov = fm[0] * (1 - 0.5 * M[sel[0]]) + 0.5 * M[sel[0]] * torch.tensor([1.0, 0, 0], device=dev)[:, None, None]
                        dbg = torch.cat([F.interpolate(ov[None], size=192, mode="area")[0], cr[0], cp[0].detach().clamp(0, 1)], 2)
                        cv2.imwrite(str(args.run_dir / "mouth_debug.jpg"), (dbg.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).clip(0, 255).astype(np.uint8))
                        print(f"mouth: {len(sel)} of {len(batch)} samples in the first micro-batch have a usable mouth crop", flush=True)
            if args.mouth_extra:        # extra samples for the mouth terms only (--mouth-extra)
                ex = [rng.choice(mouth_pool) for _ in range(args.mouth_extra)]
                with torch.no_grad():
                    xe = features(ex)
                    tge = [p_.targets(s_) for p_, s_ in ex]
                    fe = torch.stack([t[3][:3] for t in tge]).to(dev)
                    if args.match_colour:
                        me = torch.stack([t[1] for t in tge]).to(dev)
                        fe = fe * colour_gain(torch.stack([t[0] for t in tge]).to(dev),
                                              crop(torch.stack([t[2] for t in tge]).to(dev), [s_["box"] for _, s_ in ex], me), me)
                    ge_ = mouth_grid(torch.tensor([p_.mouth[s_["key"]] for p_, s_ in ex], device=dev, dtype=torch.float32))
                    mcr.append(F.grid_sample(fe.clamp(0, 1), ge_, mode="bilinear", align_corners=False))
                with torch.autocast("cuda", dtype=torch.float16):
                    pe = model(xe).float()
                mcp.append(F.grid_sample(see(pe), ge_, mode="bilinear", align_corners=False))
            if mcp:
                cpa, cra = torch.cat(mcp), torch.cat(mcr)
                if args.w_mouth:
                    l_mouth = vgg(cpa * 2 - 1, cra * 2 - 1).mean() + args.w_l1 * (cpa - cra).abs().mean()
                if critic is not None:
                    with torch.autocast("cuda", enabled=False):
                        n_ = len(cpa)                # critic step: real mouth crops vs this step's (detached) ones
                        for q in critic.heads.parameters():
                            q.requires_grad_(True)
                        out = critic(torch.cat([lip_aug(cra), lip_aug(cpa.detach().clamp(0, 1))]))
                        l_d = sum(F.relu(1 - o[:n_]).mean() + F.relu(1 + o[n_:]).mean() for o in out) / len(out)
                        optd.zero_grad(set_to_none=True); l_d.backward(); optd.step()
                        run["d"] += float(l_d); run["dr"] += float(sum(o[:n_].mean() for o in out) / len(out))
                        run["df"] += float(sum(o[n_:].mean() for o in out) / len(out)); run["nd"] += 1
                        if step >= args.gan_warmup:
                            for q in critic.heads.parameters():
                                q.requires_grad_(False)
                            l_gan = -sum(o.mean() for o in critic(lip_aug(cpa.clamp(0, 1)))) / len(out)
            l_eye = torch.zeros((), device=dev); l_gan_eye = torch.zeros((), device=dev)
            if args.w_eye:                  # --w-eye: the eye strip at full resolution against the real whole frame
                ecp, ecr = [], []
                sel = [i for i, (p_, s_) in enumerate(batch) if w[i] > 0 and eye_ok(p_, s_)]
                ex = [rng.choice(blink_pool if k % 2 == 0 and blink_pool else eye_pool) for k in range(args.eye_extra)]
                def eye_target(items, tgs):
                    with torch.no_grad():
                        fe = torch.stack([t[3][:3] for t in tgs]).to(dev)
                        if args.match_colour:
                            me = torch.stack([t[1] for t in tgs]).to(dev)
                            fe = fe * colour_gain(torch.stack([t[0] for t in tgs]).to(dev),
                                                  crop(torch.stack([t[2] for t in tgs]).to(dev), [s_["box"] for _, s_ in items], me), me)
                        e4 = torch.tensor([[p_.eyes[s_["key"]][k] for k in (0, 1, 6, 7)] for p_, s_ in items], device=dev)
                        g = eye_grid(e4)
                        if args.eye_shift:          # (S, n, 3, H, W): the target strip at each shift, S = 9
                            P = args.eye_shift / 256.0
                            sh = [(dx * P, dy * P) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
                            return g, torch.stack([F.grid_sample(fe.clamp(0, 1), g + torch.tensor(d, device=dev), mode="bilinear",
                                                                 align_corners=False) for d in sh])
                        return g, F.grid_sample(fe.clamp(0, 1), g, mode="bilinear", align_corners=False)
                if sel:
                    g, cr = eye_target([batch[i] for i in sel], [tg[i] for i in sel])
                    ecp.append(F.grid_sample(see(pred)[sel], g, mode="bilinear", align_corners=False)); ecr.append(cr)
                if ex:
                    with torch.no_grad():
                        xe = features(ex)
                    g, cr = eye_target(ex, [p_.targets(s_) for p_, s_ in ex])
                    with torch.autocast("cuda", dtype=torch.float16):
                        pe = model(xe).float()
                    ecp.append(F.grid_sample(see(pe), g, mode="bilinear", align_corners=False)); ecr.append(cr)
                if ecp:
                    cpa, cra = torch.cat(ecp), torch.cat(ecr, dim=1 if args.eye_shift else 0)
                    if args.eye_shift:              # per sample, the best of 9 shifts
                        per = torch.stack([vgg(cpa * 2 - 1, c * 2 - 1).flatten() + args.w_l1 * (cpa - c).abs().mean((1, 2, 3)) for c in cra])
                        k_ = per.argmin(0)
                        l_eye = per.min(0).values.mean()
                        cra = cra[k_, torch.arange(len(k_), device=dev)]
                        run["eshift0"] += float((k_ == 4).float().mean()); run["nes"] += 1
                    else:
                        l_eye = vgg(cpa * 2 - 1, cra * 2 - 1).mean() + args.w_l1 * (cpa - cra).abs().mean()
                    if ecritic is not None:
                        with torch.autocast("cuda", enabled=False):
                            n_ = len(cpa)            # eye critic step: real eye strips vs this step's (detached) ones
                            for q in ecritic.heads.parameters():
                                q.requires_grad_(True)
                            out = ecritic(torch.cat([lip_aug(cra), lip_aug(cpa.detach().clamp(0, 1))]))
                            l_de = sum(F.relu(1 - o[:n_]).mean() + F.relu(1 + o[n_:]).mean() for o in out) / len(out)
                            optde.zero_grad(set_to_none=True); l_de.backward(); optde.step()
                            run["de"] += float(l_de); run["nde"] += 1
                            if step >= args.gan_warmup:
                                for q in ecritic.heads.parameters():
                                    q.requires_grad_(False)
                                l_gan_eye = -sum(o.mean() for o in ecritic(lip_aug(cpa.clamp(0, 1)))) / len(out)
                    if step == 0 and micro == 0:
                        dbg = torch.cat([torch.cat([cra[i], cpa[i].detach().clamp(0, 1)], 2) for i in range(len(cra))], 1)
                        cv2.imwrite(str(args.run_dir / "eye_debug.jpg"), (dbg.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).clip(0, 255).astype(np.uint8))
                        print(f"eye: {len(sel)} of {len(batch)} main samples and {len(ex)} extra have an eye strip", flush=True)
            if args.teacher_res == 512:
                p256, g256 = pred, gaga      # full resolution: pins the high frequencies to GAGAvatar's
            else:
                p256, g256 = F.interpolate(pred, size=256, mode="area"), F.interpolate(gaga, size=256, mode="area")
            if M is not None and float(M.sum()) > 0:      # --w-mouth: no GAGAvatar teacher inside the mouth ellipse
                keep = 1 - (M if p256.shape[-1] == 512 else F.interpolate(M, size=p256.shape[-1], mode="area"))
                l_teach = (vgg_sp(p256 * 2 - 1, g256 * 2 - 1) * keep).mean() + args.w_l1 * ((p256 - g256).abs() * keep).mean()
            else:
                l_teach = vgg(p256 * 2 - 1, g256 * 2 - 1).mean() + args.w_l1 * (p256 - g256).abs().mean()
            loss = l_real + args.w_teacher * l_teach + args.w_mouth * l_mouth + args.w_gan_mouth * l_gan + args.w_eye * l_eye + args.w_gan_eye * l_gan_eye
            l_pair = torch.zeros((), device=dev)
            if args.w_pair:
                terms = []
                for i in range(len(batch)):
                    for j in range(i + 1, len(batch)):
                        (pi, si), (pj, sj) = batch[i], batch[j]
                        if pi is pj and si["cam"] == sj["cam"] and si is not sj and w[i] > 0 and w[j] > 0 \
                                and not si.get("teacher_only") and not sj.get("teacher_only"):
                            k = mask[i] * mask[j]
                            terms.append(((pc[i] - pc[j]) - (real[i] - real[j])).abs().mul(k).sum() / (3 * k.sum()).clamp(min=1))
                if terms:
                    l_pair = torch.stack(terms).mean()
                    loss = loss + args.w_pair * l_pair
            if args.w_tpair:
                gcp = crop(gaga, [s["box"] for _, s in batch], mask)
                terms = []
                for i in range(len(batch)):
                    for j in range(i + 1, len(batch)):
                        (pi, si), (pj, sj) = batch[i], batch[j]
                        if pi is pj and si["cam"] == sj["cam"] and si is not sj:
                            k, dp, dg = mask[i] * mask[j], pc[i] - pc[j], gcp[i] - gcp[j]
                            if args.tpair_pool > 1:
                                q = args.tpair_pool
                                dp, dg = F.avg_pool2d(dp[None], q)[0], F.avg_pool2d(dg[None], q)[0]
                                k = (F.avg_pool2d(k[None], q)[0] > 0.999).float()
                            terms.append((dp - dg).abs().mul(k).sum() / (3 * k.sum()).clamp(min=1))
                if terms:
                    l_tp = torch.stack(terms).mean()
                    l_pair = l_pair + l_tp
                    loss = loss + args.w_tpair * l_tp
            if args.w_hf:
                e = pred - gaga
                loss = loss + args.w_hf * (e - lowpass(e)).abs().mean()
            if args.w_tint:
                gc = crop(gaga, [s["box"] for _, s in batch], mask)
                k = mask * (gc.amax(1, keepdim=True) > 12 / 255)
                ratio = (pc * k).sum((2, 3)) / (gc * k).sum((2, 3)).clamp(min=1.0)
                big = (k.sum((2, 3)) > 500).float()
                loss = loss + args.w_tint * (big * (ratio - 1).abs()).mean()
            if args.w_glow:
                loss = loss + args.w_glow * (pred.abs() * outside(gaga)).mean()
            scaler.scale(loss / args.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run["loss"] += float(loss); run["real"] += float(l_real); run["teacher"] += float(l_teach); run["pair"] += float(l_pair); run["mouth"] += float(l_mouth); run["gan"] += float(l_gan); run["eye"] += float(l_eye); run["gan_eye"] += float(l_gan_eye); run["n"] += 1
    print(f"TRAIN DONE best val DISTS {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
