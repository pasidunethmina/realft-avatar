"""Train a frozen renderer's mouth residual on consecutive real HDTF frames."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lite.expression import architecture_options
from lite.model3d import LiteRenderer3D


PATCH_WIDTH, PATCH_HEIGHT = 96, 64
CORNER_X = 18
CORNER_Y = 32


def real_patch(frame, corners):
    left, right = corners
    delta = right - left
    perpendicular = np.array([-delta[1], delta[0]], dtype=np.float32)
    anchors = np.stack([left, right, left + perpendicular]).astype(np.float32)
    span = PATCH_WIDTH - 1 - 2 * CORNER_X
    canonical = np.float32([[CORNER_X, CORNER_Y], [CORNER_X + span, CORNER_Y],
                            [CORNER_X, CORNER_Y + span]])
    transform = cv2.getAffineTransform(anchors, canonical)
    patch = cv2.warpAffine(frame, transform, (PATCH_WIDTH, PATCH_HEIGHT))
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


class SpeechPairs(Dataset):
    def __init__(self, drive_dir, videos):
        self.clips = []
        self.pairs = []
        for path in sorted(drive_dir.glob("*.npz")):
            with np.load(path) as z:
                data = dict(z)
            lips = data["source_lips_px"]
            corners = lips[:, [0, 4]]
            projected = data["face_landmarks"][:, [8, 12]]
            valid = (data["face"] & np.isfinite(lips).all(axis=(1, 2))
                     & (np.abs(data["pose"][:, 0]) < 30)
                     & (np.abs(data["pose"][:, 1]) < 30)
                     & (np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1) >= 16)
                     & (np.linalg.norm(projected[:, 1] - projected[:, 0], axis=1) > .08))
            patches = np.zeros((len(lips), PATCH_HEIGHT, PATCH_WIDTH, 3), dtype=np.uint8)
            source = videos / str(data["video"])
            capture = cv2.VideoCapture(str(source))
            try:
                for index, keep in enumerate(valid):
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"{source} ended at frame {index}")
                    if keep:
                        patches[index] = real_patch(frame, corners[index])
            finally:
                capture.release()
            adjacent = valid[:-1] & valid[1:]
            if "scene_cut" in data:
                adjacent &= ~data["scene_cut"][1:]
            clip_id = len(self.clips)
            self.pairs.extend((clip_id, i) for i in np.flatnonzero(adjacent))
            data["target"] = patches
            data["ref"] = cv2.resize(data["ref_rgb"], (256, 256), interpolation=cv2.INTER_AREA)
            self.clips.append(data)
            print(f"{path.stem}: {valid.sum()}/{len(valid)} valid frames, "
                  f"{adjacent.sum()} consecutive pairs", flush=True)
        if not self.pairs:
            raise ValueError(f"no valid speech pairs in {drive_dir}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        clip_id, start = self.pairs[index]
        data = self.clips[clip_id]
        frames = slice(start, start + 2)
        return {
            "ref": data["ref"],
            "target": data["target"][frames],
            "source": data["kp_source"][0],
            "source_rotation": data["rot_source"][0],
            "drive": data["keypoints"][frames],
            "drive_rotation": data["rotation"][frames],
            "expression": data["expression_code"][frames],
            "landmarks": data["face_landmarks"][frames],
        }


def render_patches(model, batch, mean, std, lattice):
    ref = batch["ref"].cuda().permute(0, 3, 1, 2).float() / 255
    src = (batch["source"].cuda() - mean) / std
    drive = (batch["drive"].cuda().flatten(0, 1) - mean) / std
    source_rotation = batch["source_rotation"].cuda().repeat_interleave(2, dim=0)
    drive_rotation = batch["drive_rotation"].cuda().flatten(0, 1)
    landmarks = batch["landmarks"].cuda().flatten(0, 1)
    expression = batch["expression"].cuda().flatten(0, 1)
    one = torch.ones(len(drive), 1, device=drive.device)
    with torch.autocast("cuda", dtype=torch.float16):
        call = model.prepare_call(ref, src)
        ref_pairs = {group: {key: value if key == "grid" else value.repeat_interleave(2, dim=0)
                             for key, value in features.items()}
                     for group, features in call.items()}
        output = model(ref_pairs["pyramid"], src.repeat_interleave(2, dim=0), drive,
                       source_rotation, drive_rotation, one, one, ref=ref_pairs,
                       expression=expression, landmarks=landmarks)
    left, right = landmarks[:, [8, 12]].unbind(dim=1)
    delta = right - left
    normal = torch.stack((-delta[:, 1], delta[:, 0]), dim=1)
    x, y = lattice
    grid = left[:, None, None] + x * delta[:, None, None] + y * normal[:, None, None]
    patches = F.grid_sample(output.float(), grid, align_corners=True, padding_mode="border")
    return patches.reshape(-1, 2, 3, PATCH_HEIGHT, PATCH_WIDTH)


def losses(model, batch, mean, std, lattice, mask):
    prediction = render_patches(model, batch, mean, std, lattice)
    target = batch["target"].cuda().permute(0, 1, 4, 2, 3).float() / 255
    rgb = ((prediction - target).abs() * mask).mean()
    delta = ((prediction.diff(dim=1) - target.diff(dim=1)).abs() * mask).mean()
    return rgb, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-drives", type=Path, required=True)
    parser.add_argument("--val-drives", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=2, help="consecutive pairs per step")
    parser.add_argument("--temporal-weight", type=float, default=.5)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.lr <= 0 or args.temporal_weight < 0:
        parser.error("steps, batch and learning rate must be positive and temporal weight nonnegative")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    args.out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = {**ck["args"], "mouth_patch": True, "mouth_only_tune": True,
              "steps": args.steps, "batch": args.batch * 2, "lr": args.lr,
              "w_gan": 0, "w_gan_region": 0, "w_flow": 0,
              "temporal_weight": args.temporal_weight, "training_data": "HDTF",
              "init_from": str(args.checkpoint), "out": str(args.out),
              "train_drives": str(args.train_drives), "val_drives": str(args.val_drives),
              "videos": str(args.videos)}
    if config["size"] != 512 or not config["anatomical_heatmaps"] or config.get("facial_patches"):
        parser.error("requires the native 512 checkpoint with anatomical heatmaps and no facial patches")
    if config.get("native_reference_detail"):
        parser.error("requires a checkpoint with a 256-pixel reference pyramid input")
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    model = LiteRenderer3D(preset=ck["preset"], upscale=2,
                           flow_refine=config.get("flow_refine", "none"),
                           max_shift_px=config.get("max_shift_px", 2.0),
                           **architecture_options(config)).cuda().eval()
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected or any(not key.startswith("generator.mouth_patch.") for key in missing):
        raise ValueError(f"incompatible warm start: {missing}, {unexpected}")
    model.requires_grad_(False)
    patch = model.generator.mouth_patch.float().requires_grad_(True)
    optimizer = torch.optim.AdamW(patch.parameters(), lr=args.lr)
    mean = torch.as_tensor(ck["kp_mean"], device="cuda")
    std = torch.as_tensor(ck["kp_std"], device="cuda")
    span = PATCH_WIDTH - 1 - 2 * CORNER_X
    vertical, horizontal = torch.meshgrid(torch.arange(PATCH_HEIGHT, device="cuda"),
                                         torch.arange(PATCH_WIDTH, device="cuda"), indexing="ij")
    lattice = ((horizontal - CORNER_X)[None, ..., None] / span,
               (vertical - CORNER_Y)[None, ..., None] / span)
    mask = torch.exp(-.5 * (((horizontal - (PATCH_WIDTH - 1) / 2) / 24).square() +
                            ((vertical - CORNER_Y) / 13).square()))
    mask = mask / mask.mean()
    train = DataLoader(SpeechPairs(args.train_drives, args.videos),
                       batch_size=args.batch, shuffle=True, drop_last=True)
    val = DataLoader(SpeechPairs(args.val_drives, args.videos), batch_size=args.batch)
    if not len(train):
        raise ValueError("not enough training pairs for one batch")

    def save(name, step):
        output = args.out / name
        temp = output.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "args": config, "preset": ck["preset"],
                    "kp_mean": ck["kp_mean"], "kp_std": ck["kp_std"], "step": step}, temp)
        temp.replace(output)

    @torch.no_grad()
    def validate():
        totals = np.zeros(2)
        for batch in val:
            scores = losses(model, batch, mean, std, lattice, mask)
            totals += np.array([float(score) for score in scores]) * len(batch["target"])
        return totals / len(val.dataset)

    def log(row):
        with (args.out / "log.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(row, flush=True)

    start = time.monotonic()
    best = float("inf")
    iterator = iter(train)
    for step in range(args.steps + 1):
        if step:
            batch = next(iterator, None)
            if batch is None:
                iterator = iter(train)
                batch = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            rgb, delta = losses(model, batch, mean, std, lattice, mask)
            loss = rgb + args.temporal_weight * delta
            loss.backward()
            torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 25 == 0:
                log({"step": step, "lip_rgb": float(rgb.detach()), "mouth_delta": float(delta.detach()),
                     "loss": float(loss.detach()), "ips": step * args.batch * 2 / (time.monotonic()-start)})
        if step % 100 == 0 or step == args.steps:
            rgb, delta = validate()
            score = rgb + args.temporal_weight * delta
            log({"step": step, "val_l1": float(rgb), "val_mouth_rgb": float(rgb),
                 "val_mouth_delta": float(delta)})
            if score < best:
                best = score
                save("best.pt", step)
    save("last.pt", args.steps)
    print(f"done at step {args.steps}", flush=True)


if __name__ == "__main__":
    main()
