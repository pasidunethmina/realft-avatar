# coding: utf-8
"""
Training the lightweight receiver (README section 3).

Stage 1 (no GAN, 256 px) until the motion is right, then stage 2 adds the GAN, then
optionally the 512 head. Pick the stage with --stage.

FP16, not BF16: these are Turing cards (sm_75), which have FP16 tensor cores but no
BF16, so this uses autocast(float16) with a GradScaler.

Smoke test -- runs with no dataset at all, on CPU or GPU:

    ./lite-venv/bin/python "Lightweight model/tools/train.py" --smoke

Real run (once tools/teacher_pass.py has produced data):

    ./lite-venv/bin/python "Lightweight model/tools/train.py" \
        --data-root /mnt/pasindu_drive/lite_data --width 32 --batch 32 \
        --steps 200000 --out /mnt/pasindu_drive/lite_runs/w32_stage1
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

from lite.data import build_datasets, collate                      # noqa: E402
from lite.losses import (LiteLoss, MultiScaleDiscriminator,
                         RegionDiscriminators, hinge_d_loss)  # noqa: E402
from lite.model import LiteRenderer, count_parameters              # noqa: E402
from lite.thermal import ThermalGuard                              # noqa: E402

try:
    import cv2
except ImportError:
    cv2 = None


# ---------------------------------------------------------------------------
def psnr(pred, target):
    mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1)).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def forward_batch(model, batch):
    return model.render(batch["source"], batch["x_s"], batch["x_d"],
                        batch["R_s"], batch["R_d"],
                        batch["scale_s"], batch["scale_d"])


def infinite(loader):
    while True:
        for b in loader:
            yield b


def save_grid(path, rows, max_cols=4):
    """rows: list of (B,3,H,W) tensors in [0,1]; writes one montage for eyeballing.

    Rows may differ in resolution -- the source is 256 px while the target and the
    prediction are 512 px when the 512 head is being trained -- so every row is
    resampled to the largest row's size before stacking.
    """
    if cv2 is None:
        return
    import numpy as np
    n = min(max_cols, rows[0].shape[0])
    size = max(r.shape[-1] for r in rows)
    strips = []
    for r in rows:
        if r.shape[-1] != size:
            r = F.interpolate(r.float(), size=(size, size), mode="nearest")
        imgs = [r[i].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                for i in range(n)]
        strips.append(np.concatenate(imgs, axis=1))
    grid = np.concatenate(strips, axis=0)
    grid = (grid[:, :, ::-1] * 255).astype("uint8")   # RGB -> BGR
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, grid)


@torch.no_grad()
def validate(model, loader, device, half, max_batches=20):
    model.eval()
    tot_l1, tot_psnr, tot_t_psnr, n = 0.0, 0.0, 0.0, 0
    first = None
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and device.type == "cuda"):
            pred = forward_batch(model, batch)
        pred = pred.float()
        tot_l1 += F.l1_loss(pred, batch["driving"]).item()
        tot_psnr += psnr(pred, batch["driving"])
        if "teacher" in batch:
            tot_t_psnr += psnr(pred, batch["teacher"])
        n += 1
        if first is None:
            first = (batch, pred)
    model.train()
    if n == 0:
        return {}, None
    out = {"val_l1": tot_l1 / n, "val_psnr": tot_psnr / n}
    if tot_t_psnr:
        out["val_psnr_vs_teacher"] = tot_t_psnr / n
    return out, first


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--data-root", default=None,
                    help="output of tools/teacher_pass.py; omit for synthetic")
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic data, a few steps, no pretrained VGG: checks the loop")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--color-jitter", type=float, default=0.05)
    ap.add_argument("--max-pairs-per-source", type=int, default=None)
    # model
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--upscale", type=int, default=1, help="2 trains the 512 head (stage 3)")
    ap.add_argument("--motion-block-expansion", type=int, default=32)
    ap.add_argument("--motion-num-blocks", type=int, default=4)
    # optimisation
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3],
                    help="1: no GAN. 2: + GAN. 3: 512 head")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    # losses
    ap.add_argument("--w-l1", type=float, default=10.0)
    ap.add_argument("--w-vgg", type=float, default=1.0)
    ap.add_argument("--w-teacher", type=float, default=0.5)
    ap.add_argument("--w-region", type=float, default=0.5)
    ap.add_argument("--w-gan", type=float, default=0.0)
    ap.add_argument("--w-gan-region", type=float, default=0.0,
                    help="GAN on the eye and mouth crops, after LivePortrait's "
                         "D_face/D_lip. Stage 2 turns it on with the global GAN.")
    ap.add_argument("--no-pretrained-vgg", action="store_true",
                    help="random VGG: only for smoke tests, the loss is meaningless")
    # bookkeeping
    ap.add_argument("--out", default=None, help="run directory for checkpoints and logs")
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--device", default="auto")

    # thermal guard -- see lite/thermal.py and tools/thermal_test.py
    ap.add_argument("--thermal-pause", type=float, default=90.0,
                    help="pause when the GPU holds this temperature (C); 0 disables")
    ap.add_argument("--thermal-resume", type=float, default=80.0,
                    help="resume once it falls back below this (C)")
    ap.add_argument("--thermal-hold", type=float, default=60.0,
                    help="seconds it must stay hot before pausing (ignores spikes)")
    ap.add_argument("--thermal-every", type=float, default=10.0,
                    help="seconds between temperature readings")
    args = ap.parse_args()

    if args.smoke:
        # a budget of steps to RUN, not an absolute stopping point -- otherwise
        # resuming a smoke run past step 12 would silently do nothing
        args.smoke_steps = 12
        args.batch = min(args.batch, 2)
        args.workers = 0
        args.no_pretrained_vgg = True
        args.log_every = 2
        args.val_every = 6
        args.save_every = 6
        args.image_size = 256
        if args.out is None:
            args.out = "/tmp/claude-1006/s/391460189950/scratchpad/lite_smoke"

    if args.stage == 2 and args.w_gan == 0.0:
        args.w_gan = 0.5          # stage 2 means the GAN is on
    if args.stage >= 2 and args.w_gan_region == 0.0:
        args.w_gan_region = 0.5   # and the region discriminators with it
    if args.stage == 3:
        args.upscale = 2

    if args.out is None:
        args.out = f"/mnt/pasindu_drive/lite_runs/w{args.width}_stage{args.stage}"
    os.makedirs(args.out, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
        else args.device)
    half = (not args.fp32) and device.type == "cuda"

    # ---- data ----
    # The source image is always 256 (SourceEncoder's pyramid is built for that); only
    # the target grows when the 512 head is trained.
    target_size = args.image_size * args.upscale
    train_set, val_set, info = build_datasets(
        root=args.data_root, image_size=args.image_size, target_size=target_size,
        synthetic=args.smoke or args.data_root is None,
        synthetic_len=64, max_pairs_per_source=args.max_pairs_per_source,
        color_jitter=args.color_jitter, seed=args.seed)

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate,
                              drop_last=True, pin_memory=device.type == "cuda",
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False,
                            num_workers=min(2, args.workers), collate_fn=collate,
                            pin_memory=device.type == "cuda")

    # ---- model ----
    model = LiteRenderer(width=args.width, upscale=args.upscale,
                         motion_block_expansion=args.motion_block_expansion,
                         motion_num_blocks=args.motion_num_blocks).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    _, n_params = count_parameters(model)

    criterion = LiteLoss(pretrained_vgg=not args.no_pretrained_vgg,
                         w_l1=args.w_l1, w_vgg=args.w_vgg, w_teacher=args.w_teacher,
                         w_region=args.w_region, w_gan=args.w_gan,
                         w_gan_region=args.w_gan_region, device=device)
    criterion = criterion.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=half)

    disc = opt_d = scaler_d = None
    disc_r = None
    if args.w_gan > 0 or args.w_gan_region > 0:
        params = []
        if args.w_gan > 0:
            disc = MultiScaleDiscriminator().to(device)
            params += list(disc.parameters())
        if args.w_gan_region > 0:
            # Boxes come from RegionLoss, so the discriminators and the perceptual
            # region term always look at the same pixels.
            disc_r = RegionDiscriminators().to(device)
            params += list(disc_r.parameters())
            print(f"region discriminators on {disc_r.names} "
                  f"({sum(p.numel() for p in disc_r.parameters())/1e6:.2f} M, "
                  f"training only)")
        # One optimiser over both: they play the same adversarial role and there is no
        # reason to schedule them apart.
        opt_d = torch.optim.Adam(params, lr=args.lr_d, betas=(0.5, 0.999))
        scaler_d = torch.amp.GradScaler("cuda", enabled=half)

    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        # Stage 3 swaps the output head: `conv_img` goes from a single Conv2d to a
        # Conv2d + PixelShuffle, so its weights change BOTH name and shape while the
        # other 139 tensors are identical. A strict load therefore refuses a perfectly
        # good stage-2 checkpoint. Keep everything that matches and let the new head
        # start fresh -- which is what it must do anyway, being a new layer.
        sd = ck["model"]
        own = model.state_dict()
        keep = {k: v for k, v in sd.items()
                if k in own and own[k].shape == v.shape}
        dropped = sorted(set(sd) - set(keep))
        missing = sorted(set(own) - set(keep))
        if dropped or missing:
            print(f"  head change: not loading {dropped}; "
                  f"freshly initialised {missing}", flush=True)
        model.load_state_dict(keep, strict=False)
        head_changed = bool(dropped or missing)
        if "opt" in ck and not head_changed:
            opt.load_state_dict(ck["opt"])
        elif head_changed:
            print("  optimiser state not restored: the parameter set changed",
                  flush=True)
        if "scaler" in ck and half:
            scaler.load_state_dict(ck["scaler"])
        if disc is not None and ck.get("disc") is not None:
            disc.load_state_dict(ck["disc"])
        if disc_r is not None and ck.get("disc_r") is not None:
            disc_r.load_state_dict(ck["disc_r"])
        # The discriminator optimiser is restored ONLY when it covers the same
        # parameters as the one that saved it. Adding the region discriminators to a
        # run that did not have them changes that set, and Adam state restored across
        # a changed parameter list is wrong rather than merely stale.
        if opt_d is not None and ck.get("opt_d") is not None:
            same = (ck.get("has_disc_r", False) == (disc_r is not None)
                    and ck.get("has_disc", False) == (disc is not None))
            if same:
                opt_d.load_state_dict(ck["opt_d"])
            else:
                print("  discriminator set changed: starting its optimiser fresh "
                      "(the new region discriminators have no history)", flush=True)
        start_step = int(ck.get("step", 0))
        print(f"resumed from {args.resume} at step {start_step}")

        # A checkpoint from ANOTHER run directory is a previous stage handing over its
        # weights, not this run being continued, so its step counter belongs to that
        # stage. Carrying it across made `range(start_step, args.steps)` empty whenever
        # the new stage's budget is the smaller number -- stage 2's 60k against stage
        # 1's 125k -- and training then exited immediately reporting SUCCESS, which is
        # the worst way for this to fail. Each stage counts its own steps; resuming the
        # same directory still continues where it left off.
        if os.path.abspath(os.path.dirname(args.resume)) != os.path.abspath(args.out):
            print(f"  checkpoint comes from another run -- counting this stage's "
                  f"{args.steps} steps from 0", flush=True)
            start_step = 0

    if args.smoke:
        args.steps = start_step + args.smoke_steps

    cfg = vars(args) | {"params": n_params, "device": str(device), "data": info}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    log_path = os.path.join(args.out, "log.jsonl")

    print("=" * 74)
    print(f"width {args.width} | stage {args.stage} | {n_params/1e6:.2f} M params | "
          f"{device} | {'FP16' if half else 'FP32'}")
    print(f"data: {'synthetic' if info['synthetic'] else args.data_root} | "
          f"train {len(train_set)} pairs | val {len(val_set)} pairs")
    if args.no_pretrained_vgg:
        print("WARNING: VGG is randomly initialised -- loss values are meaningless "
              "(smoke test only)")
    guard = ThermalGuard(device=device, pause_above=args.thermal_pause,
                         resume_below=args.thermal_resume, hold=args.thermal_hold,
                         check_every=args.thermal_every, log_path=log_path)
    print(guard.summary())
    print(f"out: {args.out}")
    print("=" * 74)

    # ---- loop ----
    model.train()
    it = infinite(train_loader)
    t0 = time.perf_counter()
    running = {}

    for step in range(start_step, args.steps):
        # Pause here, before any work is queued, if the card is too hot. Costs a
        # float comparison per step; reads the temperature every --thermal-every s.
        waited = guard.check(step=step + 1)
        if waited:
            t0 += waited          # a cooling pause is not slow training: keep s/step honest
        batch = to_device(next(it), device)
        if device.type == "cuda":
            batch["source"] = batch["source"].to(memory_format=torch.channels_last)

        # ---- discriminator ----
        if opt_d is not None:
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                with torch.no_grad():
                    fake = forward_batch(model, batch)
                loss_d = fake.new_zeros(())
                if disc is not None:
                    loss_d = loss_d + hinge_d_loss(disc(batch["driving"]),
                                                   disc(fake.detach()))
                if disc_r is not None:
                    # Same hinge, on the eye and mouth crops.
                    loss_dr = hinge_d_loss(disc_r(batch["driving"]),
                                           disc_r(fake.detach()))
                    loss_d = loss_d + loss_dr
                    running["dR"] = running.get("dR", 0.0) + float(loss_dr.detach())
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(loss_d).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(
                [p for g in (disc, disc_r) if g is not None for p in g.parameters()],
                args.clip_grad)
            scaler_d.step(opt_d)
            scaler_d.update()
            running["d"] = running.get("d", 0.0) + float(loss_d.detach())

        # ---- generator ----
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            pred = forward_batch(model, batch)
            fake_logits = disc(pred) if disc is not None else None
            region_logits = disc_r(pred) if disc_r is not None else None
            loss, parts = criterion(pred.float(), batch["driving"].float(),
                                    teacher=batch.get("teacher"),
                                    fake_logits=fake_logits,
                                    region_fake_logits=region_logits)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        scaler.step(opt)
        scaler.update()

        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v
        running["gnorm"] = running.get("gnorm", 0.0) + float(gnorm)

        # ---- logging ----
        if (step + 1) % args.log_every == 0:
            n = args.log_every
            msg = {k: round(v / n, 5) for k, v in running.items()}
            dt = (time.perf_counter() - t0) / n
            msg |= {"step": step + 1, "sec_per_step": round(dt, 4),
                    "imgs_per_sec": round(args.batch / dt, 1)}
            print(f"step {step+1:>7}/{args.steps}  "
                  + "  ".join(f"{k}={msg[k]}" for k in
                              ("total", "l1", "vgg", "teacher", "region",
                               "gan", "ganR", "d", "dR")
                              if k in msg)
                  + f"  {msg['imgs_per_sec']} img/s", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(msg) + "\n")
            running, t0 = {}, time.perf_counter()

        # ---- validation ----
        if (step + 1) % args.val_every == 0:
            metrics, first = validate(model, val_loader, device, half)
            if metrics:
                print(f"  [val] " + "  ".join(f"{k}={v:.4f}"
                                                  for k, v in metrics.items()),
                      flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": step + 1} | metrics) + "\n")
            if first is not None:
                b, p = first
                rows = [b["source"], b["driving"], p]
                if "teacher" in b:
                    rows.insert(2, b["teacher"])
                save_grid(os.path.join(args.out, "samples", f"{step+1:07d}.jpg"), rows)

        # ---- checkpoint ----
        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            ck = {"model": model.state_dict(), "opt": opt.state_dict(),
                  "step": step + 1, "config": cfg}
            if half:
                ck["scaler"] = scaler.state_dict()
            if disc is not None:
                ck["disc"] = disc.state_dict()
            if disc_r is not None:
                ck["disc_r"] = disc_r.state_dict()
            if opt_d is not None:
                ck["opt_d"] = opt_d.state_dict()
            ck["has_disc"] = disc is not None
            ck["has_disc_r"] = disc_r is not None
            tmp = os.path.join(args.out, "last.pt.tmp")
            torch.save(ck, tmp)
            os.replace(tmp, os.path.join(args.out, "last.pt"))   # atomic: a full disk
            print(f"  saved {args.out}/last.pt at step {step+1}")  # must not corrupt it

    print("done")


if __name__ == "__main__":
    main()
