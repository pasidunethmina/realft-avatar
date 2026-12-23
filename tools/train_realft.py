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
        ref = cv2.cvtColor(cv2.imread(str(d / "ref.png")), cv2.COLOR_BGR2RGB)
        tracked, _, _ = r.track(ref)
        avatar = r.build_from_tracked(tracked)
        self.sparse, _ = mv.sparse_avatar(avatar, 50000)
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
    ap.add_argument("--real-frac", type=float, default=0.0,
                    help="if > 0 and a person has teacher-only samples (prep_hdtf.py), draw a real sample with this probability")
    ap.add_argument("--track-cache", type=Path, default=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    ap.add_argument("--all-alignments", dest="ecc_only", action="store_false",
                    help="also supervise with real frames whose photometric alignment was rejected")
    args = ap.parse_args()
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
    model = FastRefiner(FastRefinerConfig(**ckpt["config"]))
    model.load_state_dict(ckpt.get("ema") or ckpt["model"])
    model = model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = torch.amp.GradScaler()
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    alex = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dists = DISTS().to(dev).eval()
    for m in (vgg, alex, dists):
        for q in m.parameters():
            q.requires_grad_(False)

    see = lowpass if args.antialias else (lambda x: x)      # what the real-frame loss and validation look at

    def features(batch):
        if args.avatars_on_cpu:
            return torch.cat([r.render_features(move(p.sparse, dev), p.params(s)) for p, s in batch])
        return torch.cat([r.render_features(p.sparse, p.params(s)) for p, s in batch])

    @torch.no_grad()
    def validate():
        model.eval()
        rows, hf, col, fulls = [], [], [], []
        for k in range(0, len(vset), 8):
            b = vset[k:k + 8]
            pred = model(features(b)).float().clamp(0, 1)
            tg = [p.targets(s) for p, s in b]
            real = torch.stack([t[0] for t in tg]).to(dev)
            mask = torch.stack([t[1] for t in tg]).to(dev)
            gaga = torch.stack([t[2] for t in tg]).to(dev)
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
    run = {"loss": 0.0, "real": 0.0, "teacher": 0.0, "n": 0}
    for step in range(args.steps + 1):
        if step % args.val_every == 0:
            v = validate()
            all_ = v["0-96"]
            line = {"step": step, "val": v, "train": {k: run[k] / max(run["n"], 1) for k in ("loss", "real", "teacher")},
                    "min": round((time.time() - t0) / 60, 1)}
            log.write(json.dumps(line) + "\n"); log.flush()
            print(f"step {step:5d}  " + "  ".join(f"{b}: {x['dists_vs_gaga_pct']:+.1f}%/{x['lpips_vs_gaga_pct']:+.1f}%"
                                                  for b, x in v.items() if "-" in b) +
                  "".join(f"  {b}: {x['dists_vs_gaga_pct']:+.1f}%/{x['lpips_vs_gaga_pct']:+.1f}%" for b, x in v.items() if b.startswith("group")) +
                  (f"  full LPIPS {v['full']['lpips_vs_gaga_pct']:+.1f}%" if "full" in v else "") + f"  hf x{v['hf_ratio']:.2f} glow {v['glow']} tint {v['tint_rgb_pct']}" + f"  (DISTS/LPIPS vs GAGAvatar) "
                  f"train {line['train']['loss']:.4f}  {line['min']} min", flush=True)
            run = {"loss": 0.0, "real": 0.0, "teacher": 0.0, "n": 0}
            if args.keep_all or best is None or all_["dists"] < best:
                is_best = best is None or all_["dists"] < best
                best = all_["dists"] if is_best else best
                out = deepcopy(ckpt)
                out["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                out.pop("ema", None)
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
            batch = [(p, draw(p)) for p in (pick_person() for _ in range(args.batch // args.accum))]
            with torch.no_grad():
                x = features(batch)
                tg = [p.targets(s) for p, s in batch]
                real = torch.stack([t[0] for t in tg]).to(dev)
                mask = torch.stack([t[1] for t in tg]).to(dev)
                gaga = torch.stack([t[2] for t in tg]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(x).float()
            pc = crop(see(pred), [s["box"] for _, s in batch], mask)
            if args.match_colour:
                real = match_colour(real, crop(gaga, [s["box"] for _, s in batch], mask), mask)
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
            if args.teacher_res == 512:
                p256, g256 = pred, gaga      # full resolution: pins the high frequencies to GAGAvatar's
            else:
                p256, g256 = F.interpolate(pred, size=256, mode="area"), F.interpolate(gaga, size=256, mode="area")
            l_teach = vgg(p256 * 2 - 1, g256 * 2 - 1).mean() + args.w_l1 * (p256 - g256).abs().mean()
            loss = l_real + args.w_teacher * l_teach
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
        run["loss"] += float(loss); run["real"] += float(l_real); run["teacher"] += float(l_teach); run["n"] += 1
    print(f"TRAIN DONE best val DISTS {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
