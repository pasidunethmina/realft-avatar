# coding: utf-8
"""Score a trained LiteRenderer against LivePortrait on the held-out videos.

Everything quoted during training came from one validation batch of one person, which is
how a misplaced region box survived 185,000 steps. This walks the **whole val split** --
people the model has never seen -- and scores the student and the teacher against the
same real frames, so the two columns are directly comparable.

    cd /home/pasindu
    ./lite-venv/bin/python -I "Lightweight model/tools/evaluate.py" \\
        --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2/last.pt --per-video

Metrics
-------
Ordered by how much they can be trusted ON THIS KIND OF CONTENT. Chen et al.,
"Generative Models at the Frontier of Compression: A Survey on Generative Face Video
Coding" (2025), Table 5, measured 18 metrics against human mean opinion scores on
GFVC-compressed face video -- which is exactly what this project produces. Their
Pearson correlations are quoted below, and they are not flattering to the metrics this
tool reported first:

    DISTS 0.86   TOPIQ 0.86   LPIPS 0.85   FVD 0.85   MSVGG 0.80 ... SSIM 0.53   PSNR 0.52

* **DISTS**: the best of the 18, and what the GFVC literature reports. Lower is better.
  Also given per region, on crops resized to 128 px because VGG-16 downsamples 32x and
  a 30 px eye would vanish; both columns get the same treatment, so the comparison is
  fair, but a region DISTS is not comparable with a whole-frame one.
* **L1, PSNR, SSIM** against the real driving frame. Kept for continuity and because
  reviewers expect them, but at PLCC ~0.52 they are the weakest measures here, and the
  survey notes GFVC systems systematically lose on them because they optimise
  perceptual rather than pixel fidelity. Do not lead with these.
* **VGG distance**: mean L1 between VGG-19 relu1_1..relu5_1 features, the perceptual
  measure the training loss uses. Deliberately NOT called LPIPS: LPIPS adds learned
  per-channel weights and needs its own download. Lower is better; it is comparable
  between the two columns here but not with published LPIPS numbers.
* **Sharpness**: Laplacian variance, as a percentage of the real frame's. 100% means as
  sharp as reality, below is soft, above is over-sharpened or noisy. This is a
  DIAGNOSTIC, not a quality score: it is not in the survey's table at all, it reads
  high on ringing, and it has already misled this project twice -- once on a misplaced
  eye box, once rating a bicubic warp +37 points for a change that was barely visible.
  Use it to localise a problem, never to claim a result.
* The same four, restricted to the **eye and mouth boxes** from `lite/losses.py`.

Why per-region matters: over a whole face, Laplacian variance is dominated by skin, hair
and the silhouette, so a 30 px eye barely moves it. The w32 run scored 95-100% of real
sharpness on the eye box while the eyes themselves were visibly soft, because the box was
mostly forehead. Region numbers are only as good as the boxes; `--show-boxes` writes a
picture of where they land so that can be checked rather than assumed.

The teacher column is the honest reference point: the student is not trying to beat the
real frame, it is trying not to be worse than the 100.9 M model it replaces.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

import cv2  # noqa: E402
from skimage.metrics import structural_similarity as ssim_fn  # noqa: E402

from lite.model import LiteRenderer  # noqa: E402
from lite.losses import RegionLoss, Vgg19Features  # noqa: E402

try:
    from lite.third_party.dists import DISTS
except Exception as _e:                      # pragma: no cover
    DISTS = None
    _DISTS_ERR = _e

try:
    import lpips as _lpips_pkg
except Exception as _e2:                     # pragma: no cover
    _lpips_pkg = None
    _LPIPS_ERR = _e2


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * float(np.log10(1.0 / mse))


def sharpness(x_uint8):
    g = cv2.cvtColor(x_uint8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def crop_box(img, box):
    y0, y1, x0, x1 = box
    h, w = img.shape[:2]
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


class Scorer:
    """Accumulates one row of the result table."""

    def __init__(self, vgg, device, dists=None, lp=None):
        self.vgg, self.device, self.dists, self.lp = vgg, device, dists, lp
        self.acc = {}

    def _add(self, k, v):
        self.acc.setdefault(k, []).append(v)

    @torch.no_grad()
    def _vgg_dist(self, a, b):
        def t(x):
            return torch.from_numpy(x).permute(2, 0, 1)[None].float().to(self.device) / 255.
        fa, fb = self.vgg(t(a)), self.vgg(t(b))
        return float(np.mean([torch.abs(x - y).mean().item() for x, y in zip(fa, fb)]))

    def _prep(self, x, min_side=128):
        """RGB uint8 -> 1,3,H,W in [0,1], enlarged if a crop is too small.

        Both deep metrics halve the resolution several times, so a 30 px eye crop is
        gone before the last stage. Enlarging both sides identically keeps student and
        teacher comparable; it does mean a region score cannot be read against a
        whole-frame score.
        """
        if min(x.shape[:2]) < min_side:
            sc = min_side / min(x.shape[:2])
            x = cv2.resize(x, (max(min_side, int(round(x.shape[1] * sc))),
                               max(min_side, int(round(x.shape[0] * sc)))),
                           interpolation=cv2.INTER_CUBIC)
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None] \
                    .float().to(self.device) / 255.

    @torch.no_grad()
    def _dists(self, a, b, min_side=128):
        """DISTS between two RGB uint8 images."""
        return float(self.dists(self._prep(a, min_side), self._prep(b, min_side)))

    @torch.no_grad()
    def _lpips(self, a, b, min_side=128):
        """LPIPS between two RGB uint8 images.

        normalize=True because _prep hands over [0,1]; the package's own default
        expects [-1,1] and silently returns a plausible but wrong number otherwise.
        """
        return float(self.lp(self._prep(a, min_side), self._prep(b, min_side),
                             normalize=True))

    def add(self, pred_u8, real_u8, boxes):
        p = pred_u8.astype(np.float32) / 255.
        r = real_u8.astype(np.float32) / 255.
        self._add("l1", float(np.mean(np.abs(p - r))))
        self._add("psnr", psnr(p, r))
        self._add("ssim", float(ssim_fn(real_u8, pred_u8, channel_axis=2)))
        self._add("vgg", self._vgg_dist(pred_u8, real_u8))
        if self.dists is not None:
            self._add("dists", self._dists(pred_u8, real_u8))
        if self.lp is not None:
            self._add("lpips", self._lpips(pred_u8, real_u8))
        s_real = sharpness(real_u8)
        self._add("sharp%", 100.0 * sharpness(pred_u8) / max(s_real, 1e-6))
        for name, box in boxes.items():
            cp, cr = crop_box(pred_u8, box), crop_box(real_u8, box)
            self._add(f"{name}:psnr", psnr(cp.astype(np.float32) / 255.,
                                           cr.astype(np.float32) / 255.))
            self._add(f"{name}:vgg", self._vgg_dist(cp, cr))
            if self.dists is not None:
                self._add(f"{name}:dists", self._dists(cp, cr))
            if self.lp is not None:
                self._add(f"{name}:lpips", self._lpips(cp, cr))
            self._add(f"{name}:sharp%",
                      100.0 * sharpness(cp) / max(sharpness(cr), 1e-6))

    def mean(self):
        return {k: float(np.mean(v)) for k, v in self.acc.items()}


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


def _lite_motion(path, device):
    """Build LiteMotion with the preset its checkpoint was TRAINED with.

    The preset lives at sd["args"]["preset"]. Both call sites used to guess
    ("preset" at top level, or sd["config"]["preset"]) and silently fall back to
    "wide" -- which worked only because the first two runs happened to be wide.
    The xl run then failed with a shape mismatch. Guessing is not allowed here:
    a wrong preset is either a crash or, worse, a silently different model.
    """
    import torch
    from lite.motion_lite import LiteMotion
    sd = torch.load(path, map_location=device, weights_only=False)
    preset = sd.get("args", {}).get("preset") or sd.get("config", {}).get("preset")
    if preset is None:
        raise SystemExit(f"{path}: no preset recorded in the checkpoint; refusing "
                         f"to guess one. Keys present: {sorted(sd)}")
    lm = LiteMotion(preset=preset).to(device).eval()
    lm.load_state_dict(sd["model"] if "model" in sd else sd)
    return lm, preset, sd.get("step", "?")


def _as_info(out, num_kp=21):
    """Flat motion-extractor output -> the dict Teacher.compose/transform_keypoint want."""
    from src.utils.camera import headpose_pred_to_degree
    bs = out["kp"].shape[0]
    return {
        "pitch": headpose_pred_to_degree(out["pitch"])[:, None],
        "yaw": headpose_pred_to_degree(out["yaw"])[:, None],
        "roll": headpose_pred_to_degree(out["roll"])[:, None],
        "kp": out["kp"].view(bs, num_kp, 3),
        "exp": out["exp"].view(bs, num_kp, 3),
        "t": out["t"],
        "scale": out["scale"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2/last.pt")
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--frames-per-video", type=int, default=24)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per-video", action="store_true")
    ap.add_argument("--feat-resample", default="bilinear",
                    choices=("bilinear", "bicubic"),
                    help="grid_sample interpolation for the feature warps. bicubic "
                         "recovers detail the bilinear warp low-passes away (see "
                         "tools/diagnose_flow.py) at about +20%% render time.")
    ap.add_argument("--no-dists", action="store_true",
                    help="skip DISTS (the metric here that best tracks human judgement)")
    ap.add_argument("--no-lpips", action="store_true", help="skip LPIPS")
    ap.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"],
                    help="LPIPS backbone. 'alex' is what the literature reports as "
                         "plain 'LPIPS', so it is the one that compares with other "
                         "papers; 'vgg' reuses the VGG-16 already on disk.")
    ap.add_argument("--motion", default=None,
                    help="LiteMotion checkpoint. Default: use the teacher's stored codes "
                         "from motion.npz. Given one, x_d/R_d/scale_d are recomputed with "
                         "LiteMotion on the DRIVING frames (M still encodes the source "
                         "once, as a live session does) and composed by Teacher.compose, "
                         "so the only variable is which extractor read each frame.")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--show-boxes", default=None,
                    help="write a picture of where the region boxes land, then exit")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    boxes = dict(RegionLoss.DEFAULT_BOXES)

    split_path = os.path.join(args.data_root, "split.json")
    if not os.path.isfile(split_path):
        print(f"no {split_path}; run training once so the split is written")
        return 2
    val = json.load(open(split_path))["val"]

    if args.show_boxes:
        vid = val[0]
        img = cv2.imread(os.path.join(args.data_root, "clips", vid, "frames", "000000.jpg"))
        img = cv2.resize(img, (512, 512))
        h, w = img.shape[:2]
        for nm, (y0, y1, x0, x1) in boxes.items():
            cv2.rectangle(img, (int(x0*w), int(y0*h)), (int(x1*w), int(y1*h)), (0, 255, 0), 2)
            cv2.putText(img, nm, (int(x0*w)+4, int(y0*h)-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(args.show_boxes, img)
        print(f"wrote {args.show_boxes}")
        return 0

    model, cfg, step = load_student(args.checkpoint, device)

    if args.feat_resample != "bilinear":
        # One substitution reaches all three pyramid warps, because GeneratorLite
        # calls the module-level name rather than holding a reference.
        import torch.nn.functional as _F
        from lite import generator as _gen

        def _warp(feature, deformation, _mode=args.feat_resample):
            _, hf, wf, _ = deformation.shape
            _, _, h, w = feature.shape
            d = deformation
            if (hf, wf) != (h, w):
                d = d.permute(0, 3, 1, 2)
                d = _F.interpolate(d, size=(h, w), mode="bilinear", align_corners=True)
                d = d.permute(0, 2, 3, 1)
            return _F.grid_sample(feature, d, mode=_mode,
                                  align_corners=_gen.ALIGN_CORNERS,
                                  padding_mode="border")

        _gen.warp_with = _warp
        print(f"  feature warps resampled with {args.feat_resample}")

    vgg = Vgg19Features(pretrained=True).to(device).eval()

    dists = None
    if not args.no_dists:
        if DISTS is None:
            print(f"  DISTS unavailable ({_DISTS_ERR}); continuing without it. "
                  f"The remaining metrics correlate 0.52-0.80 with human judgement.")
        else:
            dists = DISTS().to(device).eval()

    lp = None
    if not args.no_lpips:
        if _lpips_pkg is None:
            print(f"  LPIPS unavailable ({_LPIPS_ERR}); continuing without it.")
        else:
            lp = _lpips_pkg.LPIPS(net=args.lpips_net, verbose=False).to(device).eval()

    lm = teach = None
    if args.motion:
        sys.path.insert(0, HERE)
        sys.path.insert(0, "/home/pasindu/LivePortrait-encodec")
        from teacher_pass import Teacher
        lm, _preset, _mstep = _lite_motion(args.motion, device)
        teach = Teacher(device=device)
        print(f"  motion from LiteMotion '{_preset}' {lm.num_params()/1e6:.2f} M "
              f"(step {_mstep}); source still encoded by M")

    print("=" * 78)
    print(f"EVALUATION  |  {os.path.basename(os.path.dirname(args.checkpoint))} "
          f"step {step}  |  width {cfg.get('width')}  stage {cfg.get('stage')}"
          f"  |  warp {args.feat_resample}")
    print(f"{len(val)} held-out videos, up to {args.frames_per_video} frames each")
    print("=" * 78, flush=True)

    S = Scorer(vgg, device, dists, lp)   # student
    T = Scorer(vgg, device, dists, lp)   # LivePortrait
    rows = []
    for vi, vid in enumerate(val):
        cd = os.path.join(args.data_root, "clips", vid)
        src_dir = os.path.join(cd, "pairs", "src0000")
        npz = os.path.join(src_dir, "motion.npz")
        if not os.path.isfile(npz):
            continue
        d = np.load(npz)
        src = cv2.cvtColor(cv2.imread(os.path.join(src_dir, "source.jpg")), cv2.COLOR_BGR2RGB)
        src_t = torch.from_numpy(cv2.resize(src, (256, 256))).permute(2, 0, 1)[None]
        src_t = (src_t.float() / 255.).to(device)
        x_s = torch.from_numpy(d["x_s"])[None].to(device)
        R_s = torch.from_numpy(d["R_s"])[None].to(device)
        sc_s = torch.tensor([[float(d["scale_s"])]], device=device)

        with torch.no_grad():
            call = model.prepare_call(src_t, x_s)

        idx = d["driving_idx"]
        pick = np.linspace(0, len(idx) - 1, min(args.frames_per_video, len(idx))).astype(int)

        xd_use, Rd_use, sd_use = d["x_d"], d["R_d"], d["scale_d"]
        if lm is not None:
            # M on the source (once per session), LiteMotion on every driving frame,
            # composed exactly as teacher_pass.py composed the stored codes.
            drv_imgs = []
            keep = []
            for j in pick:
                fp = os.path.join(cd, "frames", f"{int(idx[j]):06d}.jpg")
                if not os.path.isfile(fp):
                    continue
                im = cv2.cvtColor(cv2.imread(fp), cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
                drv_imgs.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.)
                keep.append(int(j))
            if not drv_imgs:
                continue
            batch = torch.stack(drv_imgs).to(device)
            with torch.no_grad():
                src_info = teach.M(src_t)
                src_info = {k: v.float() for k, v in src_info.items()}
                src_info = _as_info(src_info)
                s_out = {k: v.float() for k, v in lm(batch).items()}
                drv_info = _as_info(s_out)
                xs_t = teach.transform_keypoint(src_info)
                n = batch.shape[0]
                si = {k: (v.expand(n, *v.shape[1:]) if v.shape[0] == 1 else v)
                      for k, v in src_info.items()}
                xd_b, Rd_b, sd_b = teach.compose(si, drv_info,
                                                 xs_t.expand(n, *xs_t.shape[1:]))
            xd_use = {j: xd_b[i].cpu().numpy() for i, j in enumerate(keep)}
            Rd_use = {j: Rd_b[i].cpu().numpy() for i, j in enumerate(keep)}
            sd_use = {j: float(sd_b[i]) for i, j in enumerate(keep)}
            pick = np.array(keep)
        sv, tv = Scorer(vgg, device, dists, lp), Scorer(vgg, device, dists, lp)
        for j in pick:
            fi = int(idx[j])
            real_p = os.path.join(cd, "frames", f"{fi:06d}.jpg")
            tea_p = os.path.join(src_dir, "teacher", f"{fi:06d}.jpg")
            if not (os.path.isfile(real_p) and os.path.isfile(tea_p)):
                continue
            real = cv2.cvtColor(cv2.imread(real_p), cv2.COLOR_BGR2RGB)
            tea = cv2.cvtColor(cv2.imread(tea_p), cv2.COLOR_BGR2RGB)
            real = cv2.resize(real, (args.size, args.size), interpolation=cv2.INTER_AREA)
            tea = cv2.resize(tea, (args.size, args.size), interpolation=cv2.INTER_AREA)

            with torch.no_grad():
                pred = model(call["pyramid"], x_s,
                             torch.from_numpy(xd_use[j])[None].to(device),
                             R_s, torch.from_numpy(Rd_use[j])[None].to(device),
                             sc_s,
                             torch.tensor([[float(sd_use[j] if lm is not None
                                                  else sd_use[j])]], device=device),
                             ref=call)
            out = (pred[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
            out = out.astype(np.uint8)
            if out.shape[0] != args.size:
                out = cv2.resize(out, (args.size, args.size))
            for sc, img in ((S, out), (T, tea)):
                sc.add(img, real, boxes)
            for sc, img in ((sv, out), (tv, tea)):
                sc.add(img, real, boxes)
        rows.append((vid, sv.mean(), tv.mean()))
        print(f"  [{vi+1}/{len(val)}] {vid}", flush=True)

    s, t = S.mean(), T.mean()
    keys = ["dists", "lpips", "vgg", "l1", "psnr", "ssim", "sharp%",
            "eyes:dists", "eyes:lpips", "eyes:vgg", "eyes:psnr", "eyes:sharp%",
            "mouth:dists", "mouth:lpips", "mouth:vgg", "mouth:psnr", "mouth:sharp%"]
    better = {"l1": "lower", "vgg": "lower", "dists": "lower", "lpips": "lower",
              "psnr": "higher", "ssim": "higher"}
    # Pearson correlation with human MOS on GFVC-compressed face video, from Table 5
    # of the 2025 GFVC survey. Printed so nobody leads with a 0.52 metric again.
    plcc = {"dists": "0.86", "lpips": "0.85", "vgg": "0.80", "ssim": "0.53",
            "psnr": "0.52", "l1": "-", "sharp%": "diag"}
    print()
    print("=" * 78)
    print(f"{'metric':>14} {'student':>10} {'LivePortrait':>14} {'better':>10} "
          f"{'vs human':>9}")
    print("-" * 78)
    for k in keys:
        if k not in s:
            continue
        base = k.split(":")[-1]
        want = better.get(base, "—")
        if want == "lower":
            win = "student" if s[k] < t[k] else "teacher"
        elif want == "higher":
            win = "student" if s[k] > t[k] else "teacher"
        else:
            win = "—"      # sharpness: closer to 100 is better, not higher
            if abs(s[k] - 100) < abs(t[k] - 100):
                win = "student"
            elif abs(s[k] - 100) > abs(t[k] - 100):
                win = "teacher"
        print(f"{k:>14} {s[k]:10.4f} {t[k]:14.4f} {win:>10} "
              f"{plcc.get(base, ''):>9}")
    print("=" * 78)
    print("sharpness: 100% = as sharp as the real frame; 'better' = closer to 100")
    print("'vs human': Pearson correlation with human opinion on GFVC-compressed face")
    print("  video (2025 GFVC survey, Table 5). Lead with DISTS; PSNR and SSIM are the")
    print("  two weakest of the 18 metrics tested, and sharpness is a diagnostic only.")
    print("region DISTS is on crops enlarged to 128 px -- comparable between the two")
    print("  columns, NOT with the whole-frame DISTS above it.")

    if args.per_video:
        print()
        print(f"{'video':>26} {'PSNR s/t':>14} {'eyes sharp% s/t':>18} "
              f"{'mouth sharp% s/t':>18}")
        for vid, sv, tv in rows:
            print(f"{vid:>26} {sv['psnr']:6.2f}/{tv['psnr']:6.2f} "
                  f"{sv['eyes:sharp%']:8.0f}/{tv['eyes:sharp%']:<8.0f} "
                  f"{sv['mouth:sharp%']:8.0f}/{tv['mouth:sharp%']:<8.0f}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "step": str(step),
                       "feat_resample": args.feat_resample,
                       "student": s, "teacher": t,
                       "per_video": [{"video": v, "student": a, "teacher": b}
                                     for v, a, b in rows]}, f, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
