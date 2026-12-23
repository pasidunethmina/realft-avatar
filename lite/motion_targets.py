"""Training-only masks and sampling from tracked, aligned real frames."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .blocks import kp2gaussian


def aperture(points, upper, lower, left, right):
    gap = np.linalg.norm(points[:, upper] - points[:, lower], axis=-1)
    width = np.linalg.norm(points[:, left] - points[:, right], axis=-1)
    return gap / np.maximum(width, 1e-5)


def motion_weights(dataset, directory, region):
    weights = []
    counts = np.zeros(4, dtype=int)
    for folder, meta in zip(dataset.dirs, dataset.meta):
        path = Path(directory) / (Path(folder).name + ".npz")
        with np.load(path) as data:
            if not np.array_equal(data["source_frame"], meta["source_frame"]):
                raise ValueError(f"wrong source frames in {path}")
            points = data["points"]
        valid = np.isfinite(points).all(axis=(1, 2))
        if valid.sum() < 2:
            raise ValueError(f"insufficient tracks for {path}")
        meta["motion_points"] = np.nan_to_num(points)
        eyes = np.stack([aperture(points, i+1, i+3, i, i+2) for i in (0, 4)], axis=1)
        closed = eyes < .6 * np.percentile(eyes[valid], 80, axis=0)
        meta["closed"] = closed
        if region == "eyes":
            weights.append(valid * (1 + 3 * closed.any(axis=1)))
            continue

        mouth = aperture(points, 10, 14, 8, 12)
        change = np.diff(mouth)
        paired = valid[:-1] & valid[1:] & np.isin(np.diff(meta["source_frame"]), (1, 2))
        if not paired.any():
            weights.append(np.zeros(len(valid)))
            continue
        # Keep a quarter of the probability for general adjacent motion.
        threshold = max(.005, np.percentile(np.abs(change[paired]), 60))
        resting = np.minimum(mouth[1:], mouth[:-1]) <= np.percentile(mouth[valid], 20)
        groups = [paired, paired & (change >= threshold), paired & (change <= -threshold),
                  paired & resting]
        counts += [group.sum() for group in groups]
        mass = sum(group / max(1, group.sum()) for group in groups)
        weights.append(np.r_[mass / mass.sum(), 0.])
    if region == "mouth":
        print("real pairs: valid, opening, closing, near closed", counts.tolist())
    return np.concatenate(weights)


def local_motion_loss(prediction, target, points, closed, valid, real, region):
    """Match real image edges at lip contours or each eyelid, plus lip changes."""
    residual = prediction.float() - target
    if region == "eyes":
        heat = kp2gaussian(points[:, :8], (64, 64), kp_variance=.0016)
        heat = heat.reshape(len(points), 2, 4, 64, 64).amax(2)
    else:
        heat = kp2gaussian(points[:, 8:], (64, 64), kp_variance=.0016).amax(1, keepdim=True)
    mask = F.interpolate(heat, size=target.shape[-2:], mode="bilinear", align_corners=True)
    mask = mask * valid * real[:, None, None, None]
    if region == "eyes":
        # Normalize each eye separately so a larger mask cannot dominate.
        intensity = residual.abs().mean(1, keepdim=True)
        edge = F.pad(residual.diff(dim=2).abs().mean(1, keepdim=True), (0, 0, 0, 1))
        per_eye = ((intensity + edge) * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)
        return (per_eye * (1 + 2 * closed.float())).sum() / (2 * real.sum()).clamp_min(1)

    gradient = 0.
    for dim in (2, 3):
        edge = residual.diff(dim=dim).abs().mean(1, keepdim=True)
        weight = mask.narrow(dim, 0, edge.shape[dim])
        gradient = gradient + (edge * weight).sum() / weight.sum().clamp_min(1)
    pair_mask = torch.maximum(mask[::2], mask[1::2]) * torch.minimum(valid[::2], valid[1::2])
    change_error = (residual[1::2] - residual[::2]).abs().mean(1, keepdim=True)
    temporal = (pair_mask * change_error).sum() / pair_mask.sum().clamp_min(1)
    return gradient * .5 + temporal
