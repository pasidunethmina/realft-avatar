"""Frozen FAN landmark supervision for aligned portraits during training."""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class LipGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        # Load the pure PyTorch definition without importing the detector or
        # adding a different interpreter's binary extensions to sys.path.
        source = Path("/mnt/pasindu_drive/semface/.venv-train/lib/python3.11/site-packages/face_alignment/models/fan.py")
        spec = importlib.util.spec_from_file_location("fan", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.fan = module.FAN(4)
        weights = Path.home() / ".cache/torch/hub/checkpoints/2DFAN4-11f355bf06.pth.tar"
        self.fan.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        self.fan.requires_grad_(False).eval()

    def lips(self, image):
        image = F.interpolate(image.float(), size=(256, 256), mode="bilinear", align_corners=False)
        heat = self.fan(image)[-1][:, 48:68].float()
        size = heat.shape[-1]
        # A local soft argmax only around the most likely peak avoids
        # contributions from background pixels on the 64x64 grid.
        peak = heat.flatten(2).argmax(-1)
        axis = torch.arange(size, device=image.device, dtype=heat.dtype)
        x = axis.view(1, 1, 1, size)
        y = axis.view(1, 1, size, 1)
        dx = x - (peak % size)[..., None, None]
        dy = y - (peak // size)[..., None, None]
        logits = (heat * 12).masked_fill(dx.square() + dy.square() > 16, -1e4)
        prob = logits.flatten(2).softmax(-1).view_as(heat)
        xy = torch.stack(((prob*x).sum((2, 3)), (prob*y).sum((2, 3))), dim=-1)
        return xy, heat.amax((2, 3))

    def forward(self, prediction, target):
        with torch.no_grad():
            truth, confidence = self.lips(target)
            width = (truth[:, 12] - truth[:, 16]).norm(dim=-1).clamp_min(2)
            valid = (confidence.mean(1) > .15).float()
        predicted, _ = self.lips(prediction)
        shape = (truth - predicted).abs().mean((1, 2)) / width
        gap = lambda p: (p[:, 14] - p[:, 18]).norm(dim=-1)
        opening = (gap(predicted) - gap(truth)).abs() / width
        return ((shape + opening) * valid).sum() / valid.sum().clamp_min(1)
