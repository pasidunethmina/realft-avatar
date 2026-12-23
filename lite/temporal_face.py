"""Consecutive real-frame supervision with asymmetric motion penalties."""
import numpy as np
import torch
import torch.nn.functional as F
from .blocks import kp2gaussian


class PairedRealSampler:
    """Draw original teacher examples and same-clip real pairs in adjacent slots."""
    def __init__(self, dataset, teacher_weights, real_weights, fraction, generator):
        self.offset = len(teacher_weights)
        self.fraction = fraction
        self.generator = generator
        self.teacher = torch.as_tensor(teacher_weights, dtype=torch.double)
        valid = np.zeros(len(dataset), dtype=bool)
        start = 0
        for meta in dataset.meta:
            frames = meta["source_frame"]
            # HDTF samples use stride two. Reject gaps due to dropped detections.
            valid[start:start+len(frames)-1] = np.isin(np.diff(frames), (1,2))
            start += len(frames)
        if not valid.any():
            raise ValueError("temporal supervision requires adjacent real samples")
        self.real = torch.as_tensor(real_weights * valid, dtype=torch.double)

    def __len__(self):
        return self.offset // 2 * 2

    def __iter__(self):
        count = len(self)//2
        real = torch.rand(count, generator=self.generator) < self.fraction
        indices = torch.multinomial(self.teacher, 2*count, True, generator=self.generator).view(-1,2)
        if real.any():
            first = self.offset + torch.multinomial(self.real, int(real.sum()), True, generator=self.generator)
            indices[real] = torch.stack((first, first+1), dim=1)
        yield from indices.flatten().tolist()


def temporal_loss(pred, target, landmarks, validity, real):
    # Use the union of each pair's eyes and lips. Penalize motion shortfalls
    # more heavily, while retaining the sign to discourage reversed movement.
    points = landmarks[:, :16]
    heat = kp2gaussian(points, (64,64), kp_variance=.005).amax(dim=1, keepdim=True)
    mask = F.interpolate(heat, size=target.shape[-2:], mode="bilinear", align_corners=True)
    weight = torch.maximum(mask[::2], mask[1::2])
    weight *= torch.minimum(validity[::2], validity[1::2])
    weight *= (real[::2] & real[1::2])[:,None,None,None]
    delta = pred[1:].float()[::2] - pred[::2].float()
    desired = target[1::2] - target[::2]
    error = (delta-desired).abs() + (desired.abs()-delta*desired.sign()).relu()
    return (error.mean(dim=1, keepdim=True)*weight).sum() / weight.sum().clamp_min(1)
