"""CUDA compositor for cached body plates."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .scene3d import BODY_FADE, fit_portrait


class CudaBodyPlate:
    def __init__(self, background, device, portrait_size, torso=None):
        self.shape = background.shape
        self.size = portrait_size
        self.device = device
        self.background = self.upload(cv2.cvtColor(background, cv2.COLOR_BGR2RGB))
        h, w = self.shape[:2]
        self.canvas = np.diag([(w-1)*.5, (h-1)*.5, 1.])
        self.canvas[:2, 2] = self.canvas.diagonal()[:2]
        half = (portrait_size-1)*.5
        self.to_normal = np.array([[1/half, 0, -1], [0, 1/half, -1]])
        self.rows = torch.arange(portrait_size, device=device, dtype=torch.float32)
        ramp = (torch.minimum(self.rows, portrait_size - 1 - self.rows) /
                max(1, portrait_size // 12)).clamp(0, 1)
        self.ramp = ramp[:, None] * ramp[None, :]
        self.torso = None if torso is None else self.upload(torso)
        if torso is not None:
            x = torch.linspace(-1, 1, w, device=device)
            y = torch.linspace(-1, 1, h, device=device)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            self.grid = torch.stack((xx, yy), dim=-1)[None]
            self.mix = ((xx + .65) / 1.3).clamp(0, 1)[None, :, :, None]

    def upload(self, image):
        return torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None].float().div_(255)

    def __call__(self, portrait, placement, flame, shoulders=None):
        fit = fit_portrait(self.shape, (self.size, self.size), placement, flame)
        if fit is None:
            return None
        affine, source = fit
        eye, mouth = source[:4, 1].mean(), source[4:, 1].mean()
        span = mouth - eye
        if span < 1:
            return None
        inverse = np.eye(3)
        inverse[:2] = cv2.invertAffineTransform(affine)
        theta = torch.as_tensor(self.to_normal @ inverse @ self.canvas,
                                dtype=torch.float32, device=self.device)[None]
        grid = F.affine_grid(theta, self.background.size(), align_corners=True)
        rgb = portrait.float().clamp(0, 1)
        mask = (F.avg_pool2d(rgb, 4).amax(dim=1, keepdim=True) > (10 / 255)).float()
        mask = -F.max_pool2d(-F.max_pool2d(mask, 3, 1, 1), 7, 1, 3)
        mask = F.avg_pool2d(mask, 7, 1, 3, count_include_pad=False)
        alpha = F.interpolate(mask, size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
        fade = ((mouth + BODY_FADE[1] * span - self.rows) /
                ((BODY_FADE[1] - BODY_FADE[0]) * span)).clamp(0, 1)
        alpha = alpha * self.ramp * fade[:, None]
        rgba = torch.cat((rgb * alpha, alpha), dim=1)
        patch = F.grid_sample(rgba, grid, align_corners=True)
        background = self.background
        if self.torso is not None and shoulders is not None:
            offsets = torch.as_tensor(shoulders, dtype=torch.float32, device=self.device)
            offset = torch.lerp(offsets[0], offsets[1], self.mix) * 2
            layer = F.grid_sample(self.torso, self.grid - offset, align_corners=True)
            background = layer[:, :3] + self.background * (1 - layer[:, 3:])
        return patch[:, :3] + background * (1 - patch[:, 3:])
