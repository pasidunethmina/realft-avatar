"""Enrolment-time adaptation of a refiner (27 Dec 2026, FINAL_PROTOCOL addendum (s)).

At enrolment every method gets one photo of the person. GAGAvatar's tracker aligns it to 512x512 and fits its FLAME
codes, so the avatar rendered at the photo's own codes should reproduce the photo. This tunes a copy of our refiner for
a few steps to do exactly that (L1 + LPIPS-VGG on random crops), while a second term keeps its output on other poses
and expressions close to the untouched refiner, so it learns this person's skin, beard and colour without drifting.
No test frame is used: only the enrolment photo every arm already receives.

    adapted = adapt(renderer, avatar, tracked, student, steps=200, lr=5e-5)

CLI (a quick look on one bench):  python -I tools/enrol_adapt.py <bench> <checkpoint> [--steps 200] [--out img.jpg]
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEM = Path("/mnt/pasindu_drive/semface")
sys.path[:0] = [str(SEM), str(Path(__file__).resolve().parents[1])]


def ref_params(tracked):
    """FLAME codes that reproduce the enrolment photo (global rotation 0: the photo's view is the avatar's base camera)."""
    pc = np.asarray(tracked["posecode"], np.float32)
    return dict(expression=np.asarray(tracked["expcode"], np.float32), jaw_pose=pc[3:6].copy(),
                eye_pose=np.asarray(tracked["eyecode"], np.float32), global_pose=np.zeros(3, np.float32))


def anchor_params(tracked, n, seed=0):
    """n other poses and expressions around the photo's, for the drift term (seeded: same for every run)."""
    rng = np.random.default_rng(seed)
    base = ref_params(tracked)
    out = []
    for _ in range(n):
        p = {k: v.copy() for k, v in base.items()}
        p["expression"] = p["expression"] + rng.normal(0, 0.6, 100).astype(np.float32) * (np.arange(100) < 20)
        p["jaw_pose"][0] = max(0.0, p["jaw_pose"][0] + rng.uniform(-0.05, 0.2))
        p["global_pose"] = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.45, 0.45), 0.0], np.float32)
        out.append(p)
    return out


def adapt(renderer, avatar, tracked, student, steps=200, lr=5e-5, crop=320, w_keep=1.0, n_keep=8, seed=0, log=None):
    """-> a tuned fp16 copy of `student` (a FastRefiner, any precision). The renderer must be loaded."""
    with torch.inference_mode(False), torch.enable_grad():
        return _adapt(renderer, avatar, tracked, student, steps, lr, crop, w_keep, n_keep, seed, log)


def _adapt(renderer, avatar, tracked, student, steps, lr, crop, w_keep, n_keep, seed, log):
    import lpips
    dev = renderer.device
    torch.manual_seed(seed)
    model = copy.deepcopy(student).float().train()
    for p in model.parameters():
        p.requires_grad_(True)
    frozen = copy.deepcopy(student).float().eval()
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    for p in list(vgg.parameters()) + list(frozen.parameters()):
        p.requires_grad_(False)
    with torch.no_grad():
        x_ref = renderer.render_features(avatar, ref_params(tracked)).float()
        target = torch.as_tensor(np.asarray(tracked["image"]), dtype=torch.float32, device=dev)[None]
        if target.max() > 1.5:
            target = target / 255
        x_keep = torch.cat([renderer.render_features(avatar, p).float() for p in anchor_params(tracked, n_keep, seed)])
        y_keep = frozen(x_keep).clamp(0, 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    H = x_ref.shape[-1]
    t0 = time.perf_counter()
    for step in range(steps):
        i, j = (int(torch.randint(0, H - crop + 1, (1,), generator=g)) for _ in range(2))
        xr, tr = x_ref[..., i:i + crop, j:j + crop], target[..., i:i + crop, j:j + crop]
        y = model(xr)
        loss = (y - tr).abs().mean() + vgg(y * 2 - 1, tr * 2 - 1).mean()
        if w_keep:
            k = int(torch.randint(0, n_keep, (1,), generator=g))
            yk = model(x_keep[k:k + 1, :, i:i + crop, j:j + crop])
            loss = loss + w_keep * (yk - y_keep[k:k + 1, :, i:i + crop, j:j + crop]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (step % 50 == 0 or step == steps - 1):
            log(f"  adapt step {step:4d} loss {loss.item():.4f}")
    torch.cuda.synchronize()
    if log:
        log(f"  adapted in {time.perf_counter() - t0:.1f} s ({steps} steps, crop {crop})")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.half()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--w-keep", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import cv2
    from semface.render.gagavatar import GAGAvatarRenderer
    from semface.render.fast_refiner import load_student
    renderer = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=args.bench / "track.pt")
    renderer.load()
    ref = cv2.cvtColor(cv2.imread(str(args.bench / "ref.png")), cv2.COLOR_BGR2RGB)
    tracked, _, cached = renderer.track(ref)
    torch.inference_mode(False).__enter__()
    avatar = renderer.build_from_tracked(tracked)
    student = load_student(args.checkpoint, renderer.device, half=True)
    tuned = adapt(renderer, avatar, tracked, student, args.steps, args.lr, w_keep=args.w_keep, log=print)
    target = torch.as_tensor(np.asarray(tracked["image"]), dtype=torch.float32)
    rows = []
    with torch.no_grad():
        for name, p in (("photo pose", ref_params(tracked)), ("other", anchor_params(tracked, 12, seed=99)[3])):
            outs = []
            for m in (None, student, tuned):
                renderer.student = None
                x = renderer.render_features(avatar, p)
                y = renderer.refine(x, m).float().clamp(0, 1)[0].cpu()
                outs.append(y)
            if name == "photo pose":
                for lbl, y in zip(("gagavatar", "r15", "r15 adapted"), outs):
                    print(f"  photo reconstruction {lbl:<12} L1 {float((y - target).abs().mean()):.4f}")
                outs = [target] + outs
            else:
                outs = [torch.zeros_like(target)] + outs
            rows.append(torch.cat(outs, 2))
    if args.out:
        im = (torch.cat(rows, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        cv2.imwrite(str(args.out), cv2.cvtColor(cv2.resize(im, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
