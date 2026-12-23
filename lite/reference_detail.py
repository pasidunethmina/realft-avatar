"""Optional low-yaw transfer of high-frequency texture from the reference."""
import torch
import torch.nn.functional as F

from .blocks import kp2gaussian
from .generator import warp_with


def stable_regions(landmarks):
    # Protect the eyes, brows and mouth. The broader lower-face mask also
    # covers moving cheeks and the jaw beneath the lips.
    mouth = landmarks[:, 8:16]
    jaw = mouth.mean(dim=1, keepdim=True)
    jaw = torch.stack((jaw[..., 0], jaw[..., 1] + .16), dim=-1)
    upper = torch.cat((landmarks[:, :8], landmarks[:, 16:]), dim=1)
    upper_mask = kp2gaussian(upper, (64, 64), kp_variance=.025).amax(dim=1, keepdim=True)
    lower_mask = kp2gaussian(torch.cat((mouth, jaw), dim=1), (64, 64),
                            kp_variance=.065).amax(dim=1, keepdim=True)
    return (1 - torch.maximum(upper_mask, lower_mask)).square()


def transfer_detail(frame, warped, visibility, landmarks, yaw_weight):
    coverage = F.interpolate(stable_regions(landmarks) * visibility.float(), size=frame.shape[-2:],
                             mode="bilinear", align_corners=True)
    # Reject regions where the warp and reconstruction visibly disagree.
    difference = (warped - frame).abs().mean(dim=1, keepdim=True)
    agreement = (1 - F.avg_pool2d(difference, 7, 1, 3) / .15).clamp(0, 1)
    blend = .65 * yaw_weight[:, :, None, None] * coverage * agreement
    residual = warped - frame
    detail = residual - F.avg_pool2d(residual, 5, stride=1, padding=2,
                                     count_include_pad=False)
    return (frame + blend * detail).clamp(0, 1)


def warped_reference(reference, motion):
    deformation = motion["deformation_fine"]
    if deformation is None:
        deformation = motion["deformation"]
    return warp_with(reference, deformation.float())
