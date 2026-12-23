# coding: utf-8
"""Distil LivePortrait's motion extractor (M) into LiteMotion.

Why
---
M is 28.1 M parameters and 41% of an endpoint's frame -- the largest cost in the pipeline
and, until now, the only part never attacked. LiteMotion is 3.08 M and 15x faster in
isolation (0.46 ms vs 7.07 ms, Quadro RTX 6000, fp16; `tools/bench_motion.py`). This script
teaches it to agree with the teacher.

    ./lite-venv/bin/python -I "Lightweight model/tools/train_motion.py" \\
        --out /mnt/pasindu_drive/lite_runs/motion_wide --preset wide --steps 60000

This is a much easier problem than the renderer's was. The teacher is a deterministic
function of one image, it is cheap enough to run inside the training loop, and there is no
uncertainty for the loss to average over -- so, unlike the renderer (see `TRAINING.md` 4e),
plain regression losses are the right tool here and will not cause damping.

What it optimises, and why each term is shaped the way it is
------------------------------------------------------------
* **Pose: KL on the 66 bins, not L1 on degrees.** M predicts a distribution over 66 angle
  bins and `headpose_pred_to_degree` takes its softmax expectation. Distilling the whole
  distribution carries the teacher's *uncertainty*: a pose it is unsure about should not be
  learned as a confident answer. L1 on the collapsed degree would throw that away. A degree
  L1 is still added with a small weight, because KL alone does not pin down the expectation
  the receiver actually consumes.
* **Rotation: geodesic, on the composed matrix.** Euler angles are not a metric space --
  equal errors in degrees are unequal rotations, and near gimbal configurations wildly so.
  The loss that matters is the angle between the true and predicted rotation matrices.
* **Keypoints and expression: plain L1**, in the units the receiver uses.
* **Scale: L1, relative.** The warp divides by scale, so a fixed absolute error matters more
  at small scale.
* **Render consistency (`--w-render`).** Compose the student's code into driving keypoints,
  render with the *frozen* v1 renderer, and compare against the render from the teacher's
  code. This is the term that knows a 0.5 px keypoint error is not equally harmful
  everywhere -- an error in the eye region costs more than the same error on the jaw, and no
  code-space loss can see that. It is also the expensive one, so it is sampled rather than
  applied every step (`--render-every`).

Validation reports **keypoint error in pixels at 256 px**, which is directly comparable to
the number `tools/motion_rate.py` calibrated: 0.47 px of keypoint error costs +0.0023 DISTS.
That gives an accept/reject threshold rather than a loss curve to squint at.

The split is by **video**, so validation identities were never trained on. A motion
extractor that has seen a face can memorise its geometry and a frame-level split would hide
it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from lite.data import LitePairDataset                      # noqa: E402
from lite.model import LiteRenderer                        # noqa: E402
from lite.motion_lite import LiteMotion, NUM_BINS          # noqa: E402
from teacher_pass import Teacher                           # noqa: E402

sys.path.insert(0, "/home/pasindu/LivePortrait-encodec")
from src.utils.camera import get_rotation_matrix, headpose_pred_to_degree  # noqa: E402


# ---------------------------------------------------------------------------
def to_info(out, num_kp=21):
    """LiteMotion's or M's flat output -> the dict `transform_keypoint` expects."""
    bs = out["kp"].shape[0]
    return {
        "pitch": headpose_pred_to_degree(out["pitch"])[:, None],
        "yaw": headpose_pred_to_degree(out["yaw"])[:, None],
        "roll": headpose_pred_to_degree(out["roll"])[:, None],
        "t": out["t"],
        "exp": out["exp"].reshape(bs, num_kp, 3),
        "scale": out["scale"],
        "kp": out["kp"].reshape(bs, num_kp, 3),
    }


def compose_from_canonical(kp_c, info):
    """Driving keypoints as `teacher_pass.Teacher.compose` builds them, minus stitching.

    kp_c is the SOURCE's canonical keypoint set (M, once per session). `info` supplies only
    what a packet carries: pose, exp, t, scale. t_z is dropped, as transform_keypoint does.
    """
    R = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
    kp = info["scale"][..., None] * (kp_c @ R + info["exp"])
    return torch.cat([kp[:, :, 0:2] + info["t"][:, None, 0:2], kp[:, :, 2:3]], dim=2)


def geodesic(Ra, Rb):
    """Mean angle in radians between two batches of rotation matrices.

    acos((tr(Ra^T Rb) - 1) / 2), clamped off the branch points: at exactly +/-1 the
    derivative of acos is infinite and the first backward pass produces NaN.
    """
    m = torch.einsum("bij,bij->b", Ra, Rb)       # == trace(Ra^T Rb)
    cos = ((m - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos).mean()


def pose_losses(s_out, t_out):
    """KL over the 66 bins plus a light L1 on the degree the receiver actually uses."""
    kl = 0.0
    deg = 0.0
    for k in ("pitch", "yaw", "roll"):
        kl = kl + F.kl_div(F.log_softmax(s_out[k], dim=1),
                           F.softmax(t_out[k].float(), dim=1),
                           reduction="batchmean")
        deg = deg + F.l1_loss(headpose_pred_to_degree(s_out[k]),
                              headpose_pred_to_degree(t_out[k].float()))
    return kl / 3.0, deg / 3.0


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="wide", choices=list(LiteMotion.presets))
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", default=None)

    ap.add_argument("--w-kp", type=float, default=2.0,
                    help="Canonical keypoints. A live session encodes the reference ONCE "
                         "with M, so the student's canonical head is never consumed -- "
                         "this term is auxiliary supervision for the backbone, not a "
                         "deployment target, and was weighted 10.0 (equal to exp) until "
                         "11 Dec. Set 0 to drop the head's supervision entirely.")
    ap.add_argument("--w-exp", type=float, default=10.0)
    ap.add_argument("--w-t", type=float, default=10.0)
    ap.add_argument("--w-scale", type=float, default=1.0)
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-deg", type=float, default=0.05,
                    help="L1 on degrees. Small: KL carries the shape, this pins the mean")
    ap.add_argument("--w-geo", type=float, default=1.0)
    ap.add_argument("--w-render", type=float, default=1.0,
                    help="0 disables the render-consistency term entirely")
    ap.add_argument("--render-every", type=int, default=4,
                    help="apply the render term every Nth step; it needs the renderer")
    ap.add_argument("--renderer",
                    default="/mnt/pasindu_drive/lite_runs/w32_stage2b/last.pt",
                    help="frozen v1 checkpoint used only to score the student's code")

    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-batches", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true",
                    help="20 steps, tiny batch: proves the loop runs before the GPU is held")
    args = ap.parse_args()

    if args.smoke:
        args.steps, args.batch, args.workers = 20, 2, 0
        args.val_every, args.save_every, args.log_every = 10, 1000, 5
        args.val_batches = 2

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"

    split = json.load(open(os.path.join(args.data_root, "split.json")))
    train_ds = LitePairDataset(args.data_root, videos=split["train"], use_teacher=False)
    val_ds = LitePairDataset(args.data_root, videos=split["val"], use_teacher=False)
    print(f"train {len(train_ds)} pairs / {len(split['train'])} videos | "
          f"val {len(val_ds)} / {len(split['val'])} videos", flush=True)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True,
                          pin_memory=cuda, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=min(2, args.workers), pin_memory=cuda)

    # ---- teacher: frozen, fp16, never trained -----------------------------
    teacher = Teacher(device, half=cuda)
    for p in teacher.M.parameters():
        p.requires_grad_(False)
    teacher.M.eval()

    # ---- frozen renderer, only to score the code --------------------------
    renderer = None
    if args.w_render > 0:
        ck = torch.load(args.renderer, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        renderer = LiteRenderer(width=cfg.get("width", 32),
                                upscale=cfg.get("upscale", 1)).to(device).eval()
        renderer.load_state_dict(ck["model"], strict=False)
        for p in renderer.parameters():
            p.requires_grad_(False)
        print(f"  render-consistency on, frozen {os.path.basename(os.path.dirname(args.renderer))}"
              f" step {ck.get('step')}", flush=True)

    student = LiteMotion(args.preset).to(device)
    print(f"  LiteMotion '{args.preset}': {student.num_params()/1e6:.2f} M params", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    step = 0
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck.get("step", 0)
        print(f"  resumed from step {step}", flush=True)

    log_path = os.path.join(args.out, "log.jsonl")
    log = open(log_path, "a")

    @torch.no_grad()
    def validate():
        """Keypoint error in PIXELS at 256 px -- the unit motion_rate.py calibrated."""
        student.eval()
        acc = {"kp_px": 0.0, "exp_px": 0.0, "deg": 0.0, "scale": 0.0,
               "canon_px": 0.0, "n": 0}
        for i, b in enumerate(val_dl):
            if i >= args.val_batches:
                break
            drv = b["driving"].to(device, non_blocking=True)
            src = b["source"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                t_out = teacher.M(drv)
                t_src = teacher.M(src)
            # back to fp32 before any geometry: transform_keypoint does a matmul against
            # the student's fp32 output and torch will not promote across the two.
            t_out = {k: v.float() for k, v in t_out.items()}
            s_out = {k: v.float() for k, v in student(drv).items()}
            ti, si = to_info(t_out), to_info(s_out)
            kp_c = to_info({k: v.float() for k, v in t_src.items()})["kp"]
            # x_d is in [-1,1] normalised coordinates, so one unit is 128 px at 256.
            # Both sides use the TEACHER's source canonical keypoints, because that is
            # what a session does: M encodes the reference once, and only exp/pose/t/scale
            # travel per frame. Composing from the student's own canonical (as this did
            # until 11 Dec) reported 3.30 px where the deployable error is 0.48 px.
            kp_t = compose_from_canonical(kp_c, ti)
            kp_s = compose_from_canonical(kp_c, si)
            acc["kp_px"] += float((kp_t[..., :2] - kp_s[..., :2]).abs().mean()) * 128.0
            acc["canon_px"] += float(
                (kp_c[..., :2] - si["kp"][..., :2]).abs().mean()) * 128.0
            acc["exp_px"] += float((ti["exp"][..., :2] - si["exp"][..., :2]).abs().mean()) * 128.0
            acc["deg"] += float(sum(
                (ti[k] - si[k]).abs().mean() for k in ("pitch", "yaw", "roll")) / 3.0)
            acc["scale"] += float((ti["scale"] - si["scale"]).abs().mean())
            acc["n"] += 1
        student.train()
        n = max(acc.pop("n"), 1)
        return {k: v / n for k, v in acc.items()}

    print("=" * 78, flush=True)
    t0 = time.time()
    student.train()
    it = iter(train_dl)
    while step < args.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(train_dl)
            b = next(it)

        drv = b["driving"].to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            t_out = teacher.M(drv)
        t_out = {k: v.float() for k, v in t_out.items()}

        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            s_out = student(drv)
        s_out = {k: v.float() for k, v in s_out.items()}

        ti, si = to_info(t_out), to_info(s_out)
        l_kp = F.l1_loss(si["kp"], ti["kp"])
        l_exp = F.l1_loss(si["exp"], ti["exp"])
        l_t = F.l1_loss(si["t"], ti["t"])
        l_scale = (si["scale"] - ti["scale"]).abs().mean() / ti["scale"].abs().mean().clamp(min=1e-3)
        l_kl, l_deg = pose_losses(s_out, t_out)
        l_geo = geodesic(get_rotation_matrix(si["pitch"], si["yaw"], si["roll"]),
                         get_rotation_matrix(ti["pitch"], ti["yaw"], ti["roll"]))

        loss = (args.w_kp * l_kp + args.w_exp * l_exp + args.w_t * l_t
                + args.w_scale * l_scale + args.w_kl * l_kl + args.w_deg * l_deg
                + args.w_geo * l_geo)

        l_render = torch.zeros((), device=device)
        # `step` is still pre-increment here, so test (step + 1) -- otherwise the render
        # term fires on steps where step%render_every==0 while the log prints steps where
        # (step+1)%log_every==0, and with log_every a multiple of render_every the log is
        # systematically blind to it. The 60k run of 10 Dec printed `render 0.0000` on all
        # 300 logged steps for exactly this reason, while the term was in fact active.
        if renderer is not None and (step + 1) % args.render_every == 0:
            src = b["source"].to(device, non_blocking=True)
            x_s = b["x_s"].to(device, non_blocking=True)
            with torch.no_grad():
                pyr = renderer.encode_source(src)
                R_s = b["R_s"].to(device)
                sc_s = b["scale_s"].to(device)
                tgt = renderer(pyr, x_s, b["x_d"].to(device), R_s,
                               b["R_d"].to(device), sc_s, b["scale_d"].to(device))
                # The canonical keypoints come from the SOURCE, which a live session
                # encodes once with M -- so they are the teacher's, in both the target and
                # the prediction. Composing the prediction from the student's own
                # driving-frame canonical (as this did until 11 Dec) penalises a mismatch
                # deployment never has, and spends the student's capacity on a head whose
                # output is thrown away.
                kp_c = to_info({k: v.float()
                                for k, v in teacher.M(src).items()})["kp"]
            x_d_s = compose_from_canonical(kp_c, si)
            R_d_s = get_rotation_matrix(si["pitch"], si["yaw"], si["roll"])
            got = renderer(pyr, x_s, x_d_s, R_s, R_d_s, sc_s, si["scale"])
            l_render = F.l1_loss(got, tgt)
            loss = loss + args.w_render * l_render

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % args.log_every == 0:
            msg = {"step": step, "loss": float(loss), "kp": float(l_kp),
                   "exp": float(l_exp), "t": float(l_t), "scale": float(l_scale),
                   "kl": float(l_kl), "deg": float(l_deg), "geo_rad": float(l_geo),
                   "render": float(l_render), "lr": sched.get_last_lr()[0],
                   "img_s": step * args.batch / max(time.time() - t0, 1e-9)}
            log.write(json.dumps(msg) + "\n")
            log.flush()
            print(f"step {step:6}/{args.steps}  loss {float(loss):7.4f}  kp {float(l_kp):.4f}"
                  f"  exp {float(l_exp):.4f}  geo {float(l_geo):.4f}"
                  f"  render {float(l_render):.4f}  {msg['img_s']:.1f} img/s", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            v = validate()
            log.write(json.dumps({"step": step} | {f"val_{k}": x for k, x in v.items()}) + "\n")
            log.flush()
            verdict = ("WITHIN the +0.0023 DISTS budget" if v["kp_px"] <= 0.47
                       else "above the 0.47 px reference")
            print(f"  val  kp {v['kp_px']:.3f} px | exp {v['exp_px']:.3f} px | "
                  f"pose {v['deg']:.3f} deg | scale {v['scale']:.4f} | "
                  f"canon {v['canon_px']:.2f} px (unused in deployment)   [{verdict}]",
                  flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = {"model": student.state_dict(), "opt": opt.state_dict(), "step": step,
                  "config": {"preset": args.preset, "num_params": student.num_params()},
                  "args": vars(args)}
            tmp = os.path.join(args.out, "last.pt.tmp")
            torch.save(ck, tmp)
            os.replace(tmp, os.path.join(args.out, "last.pt"))

    log.close()
    print("=" * 78)
    print(f"done at step {step}. Next: tools/bench_motion.py on the RTX 2050, then wire it")
    print("into webapp/server.py behind lite/schedule.py and re-measure the endpoint.")


if __name__ == "__main__":
    main()
