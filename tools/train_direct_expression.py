"""Fit only the direct ARKit feature offsets on aligned real frames."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train3d import attach_blendshapes, GagaSet, conditioning, normalise, mouth_rgb_error
from lite.expression import architecture_options
from lite.model3d import LiteRenderer3D
from lite.motion_targets import local_motion_loss, motion_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--init-from", type=Path, default="/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt")
    parser.add_argument("--real", type=Path, default=Path.home() / "real_data")
    parser.add_argument("--targets", type=Path, default=Path.home() / "lite_runs/gaga3d_v33/targets")
    parser.add_argument("--stage", choices=("direct", "eyes", "geometry", "personal"), default="direct")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.manual_seed(42)
    checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=False)
    config = dict(checkpoint["args"])
    if args.stage == "personal":
        config["personal_basis"] = True
        module = "personal_basis"
    elif args.stage == "geometry":
        config["geometry_flow"] = True
        module = "geometry_flow"
    else:
        config.update(direct_expression=True, eyes_only=args.stage == "eyes")
        module = "direct_expression"
    model = LiteRenderer3D(preset=checkpoint["preset"], num_kp=config["num_kp"],
                           upscale=config["size"] // config["ref_size"],
                           flow_refine=config["flow_refine"], max_shift_px=config["max_shift_px"],
                           **architecture_options(config))
    missing, extra = model.load_state_dict(checkpoint["model"], strict=False)
    adapter = getattr(model.generator, module)
    if extra or set(missing) != {f"generator.{module}." + k for k in adapter.state_dict()}:
        raise ValueError(f"Incompatible baseline {missing}, {extra}")
    model.cuda().eval().requires_grad_(False)
    adapter.requires_grad_(True)
    stats = tuple(torch.as_tensor(checkpoint[key], device="cuda").float() for key in ("kp_mean", "kp_std"))
    data = GagaSet(args.real / "built", "train", config["size"], config["ref_size"],
                   real=True, expression_film=True, anatomical_heatmaps=True)
    weights = motion_weights(data, args.targets, "eyes")
    data.motion_supervision = True
    attach_blendshapes(data, args.real / "drives")
    # Keep the last four training identities for adapter selection only.
    valid = [i for i, (di, fi) in enumerate(data.index)
             if di >= len(data.dirs) - 4 and fi % 5 == 0 and weights[i] > 0]
    weights[[i for i, (di, _) in enumerate(data.index) if di >= len(data.dirs) - 4]] = 0
    sampler = WeightedRandomSampler(weights, args.steps * 4, replacement=True)
    train = DataLoader(data, batch_size=4, sampler=sampler, num_workers=2)
    validation = DataLoader(Subset(data, valid), batch_size=4, num_workers=2)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.001)
    scaler = torch.amp.GradScaler("cuda")
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(stage=args.stage, steps=args.steps, batch=4, lr=.001, init_from=str(args.init_from),
                    train=data.dirs[:-4], validation=data.dirs[-4:], seed=42)
    (args.out / "config.json").write_text(json.dumps(settings, indent=2))

    def loss(batch):
        xs, xd = normalise(batch["x_s"].cuda(), batch["x_d"].cuda(), stats)
        ref = batch["ref"].cuda()
        target = batch["target"].cuda()
        one = torch.ones(len(xs), 1, device="cuda")
        call = model.prepare_call(ref, xs)
        with torch.autocast("cuda"):
            pred = model(call["pyramid"], xs, xd, batch["R_s"].cuda(), batch["R_d"].cuda(),
                         one, one, ref=call, **conditioning(batch, "cuda"))
        points = batch["motion_points"].cuda()
        eyes = local_motion_loss(pred, target, points, batch["closed"].cuda(),
                                 batch["loss_mask"].cuda(), batch["is_real"].cuda(), "eyes")
        if args.stage == "eyes":
            return eyes
        return eyes + mouth_rgb_error(pred, target, points).mean()

    def save(name, step, current):
        for key, original in checkpoint["model"].items():
            if not torch.equal(original, current[key]):
                raise RuntimeError(f"Frozen weight changed: {key}")
        temp = args.out / (name + ".tmp")
        torch.save(dict(model=current, args=config, preset=checkpoint["preset"], step=step,
                        kp_mean=checkpoint["kp_mean"], kp_std=checkpoint["kp_std"]), temp)
        temp.replace(args.out / name)

    best = float("inf")
    iterations = iter(train)
    start = time.monotonic()
    for step in range(args.steps + 1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            objective = loss(next(iterations))
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite objective")
            scaler.scale(objective).backward()
            scaler.step(optimizer)
            scaler.update()
        if step % 25 and step != args.steps:
            continue
        row = {"step": step, "ips": 4 * step / (time.monotonic() - start)}
        if step:
            row["loss"] = objective.item()
        if step % 150 == 0 or step == args.steps:
            with torch.no_grad():
                score = np.average([loss(batch).item() for batch in validation])
            row["val_local"] = float(score)
            current = {key: value.cpu() for key, value in model.state_dict().items()}
            if score < best:
                best = score
                save("best.pt", step, current)
            if step == args.steps:
                save("last.pt", step, current)
        print(row, flush=True)
        with (args.out / "log.jsonl").open("a") as log:
            print(json.dumps(row, allow_nan=False), file=log)


if __name__ == "__main__":
    main()
