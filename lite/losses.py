# coding: utf-8
"""
Training objectives for the lightweight receiver (README section 3).

    total = w_l1       * L1(pred, real)
          + w_vgg      * perceptual(pred, real)        multi-scale VGG-19 pyramid
          + w_teacher  * perceptual(pred, teacher)     distillation from LivePortrait
          + w_region   * perceptual+L1 on eye and mouth crops
          + w_gan      * GAN (stage 2 only)

Notes
-----
* The real frame and the teacher's render are BOTH targets, on purpose. The real frame
  is the ground truth; the teacher's render is what we must not be worse than, and it
  is a smoother target that carries LivePortrait's own handling of occlusion and
  identity. Distillation alone would cap us at the teacher.
* The mouth region is weighted separately because MuseTalk drives the lips downstream;
  a blurry mouth costs more than the pixel count suggests.
* `perceptual` uses a VGG-19 pyramid, as FOMM and LivePortrait do. LPIPS proper is left
  to evaluation (`pipeline/compare_videos.py`), so training needs no extra package.
"""

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# VGG-19 feature indices for relu1_1 .. relu5_1
VGG_SLICES = (1, 6, 11, 20, 29)


class Vgg19Features(nn.Module):
    """Frozen VGG-19 trunk returning five feature maps.

    `pretrained=False` keeps random weights, which makes the loss meaningless but lets
    the whole training loop run offline (smoke tests). Real training needs
    `pretrained=True`, which downloads ~550 MB on first use.
    """

    def __init__(self, pretrained=True, requires_grad=False):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19
        weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        features = vgg19(weights=weights).features
        self.pretrained = pretrained

        self.blocks = nn.ModuleList()
        prev = 0
        for idx in VGG_SLICES:
            self.blocks.append(nn.Sequential(*[features[i] for i in range(prev, idx + 1)]))
            prev = idx + 1

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        for p in self.parameters():
            p.requires_grad_(requires_grad)
        self.eval()

    def train(self, mode=True):
        # never put the frozen trunk into training mode
        return super().train(False)

    def forward(self, x):
        x = (x - self.mean) / self.std
        out = []
        for blk in self.blocks:
            x = blk(x)
            out.append(x)
        return out


class ImagePyramid(nn.Module):
    """Downsampled copies of an image, as FOMM's ImagePyramide.

    Comparing features at several scales penalises large-scale structure errors that a
    single-scale loss at 256 px barely sees.
    """

    def __init__(self, scales=(1.0, 0.5, 0.25)):
        super().__init__()
        self.scales = scales

    def forward(self, x):
        out = []
        for s in self.scales:
            if s == 1.0:
                out.append(x)
            else:
                out.append(F.interpolate(x, scale_factor=s, mode="bilinear",
                                         align_corners=False, antialias=True))
        return out


class PerceptualLoss(nn.Module):
    """L1 between VGG features, over a scale pyramid."""

    def __init__(self, vgg: Vgg19Features, scales=(1.0, 0.5, 0.25),
                 layer_weights=(1.0, 1.0, 1.0, 1.0, 1.0)):
        super().__init__()
        self.vgg = vgg
        self.pyramid = ImagePyramid(scales)
        self.layer_weights = layer_weights

    def forward(self, pred, target):
        loss = pred.new_zeros(())
        for p, t in zip(self.pyramid(pred), self.pyramid(target)):
            fp = self.vgg(p)
            with torch.no_grad():
                ft = self.vgg(t)
            for w, a, b in zip(self.layer_weights, fp, ft):
                loss = loss + w * F.l1_loss(a, b.detach())
        return loss / max(1, len(self.pyramid.scales))


class RegionLoss(nn.Module):
    """Extra loss on the eye and mouth regions.

    The boxes are fixed fractions of the frame, which works because every frame is an
    aligned LivePortrait crop (`CropConfig`: scale 2.3, vy_ratio -0.125), so the eyes
    and mouth land in the same place in every sample. They are approximate by design --
    the point is to spend more capacity on those areas, not to segment them. Pass
    `boxes=` to override, e.g. from stored landmarks.
    """

    # name: (y0, y1, x0, x1) as fractions of height / width.
    #
    # MEASURED, not guessed: the 5th-95th percentile of LivePortrait's 203 landmarks
    # over 60 aligned crops from the training set, padded by 0.03 (9 Dec 2026,
    # reproduce with the snippet in TRAINING.md section 4).
    #
    # The first version of these boxes was eyeballed, and both were wrong in ways that
    # mattered. The eye box sat at y 0.26-0.50 when the eyes are at 0.37-0.59: its
    # centre was off by 10% of the frame's height, so roughly two thirds of it was
    # forehead, hair and the crop's black padding, and the term meant to protect eye
    # detail barely saw an eye. The mouth box was centred correctly but about twice
    # the area it should be, diluting the mouth with chin, cheeks and neck.
    DEFAULT_BOXES = {
        "eyes": (0.37, 0.59, 0.28, 0.76),
        "mouth": (0.62, 0.78, 0.37, 0.64),
    }

    def __init__(self, perceptual: PerceptualLoss, boxes=None, out_size=128,
                 weights=None):
        super().__init__()
        self.perceptual = perceptual
        self.boxes = boxes or dict(self.DEFAULT_BOXES)
        self.out_size = out_size
        self.weights = weights or {"eyes": 1.0, "mouth": 1.5}

    def _crop(self, x, box):
        _, _, h, w = x.shape
        y0, y1, x0, x1 = box
        c = x[:, :, int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        # resized to a fixed size so VGG sees a consistent scale regardless of the box
        return F.interpolate(c, size=(self.out_size, self.out_size),
                             mode="bilinear", align_corners=False)

    def forward(self, pred, target):
        loss = pred.new_zeros(())
        for name, box in self.boxes.items():
            w = self.weights.get(name, 1.0)
            p, t = self._crop(pred, box), self._crop(target, box)
            loss = loss + w * (self.perceptual(p, t) + F.l1_loss(p, t))
        return loss


# ---------------------------------------------------------------------------
# GAN (stage 2)
# ---------------------------------------------------------------------------
class PatchDiscriminator(nn.Module):
    """Light PatchGAN: 4 strided convolutions, spectral norm, no normalisation layers."""

    def __init__(self, in_channels=3, width=32, n_layers=3):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        layers = [sn(nn.Conv2d(in_channels, width, 4, stride=2, padding=1)),
                  nn.LeakyReLU(0.2, inplace=True)]
        c = width
        for _ in range(n_layers):
            nxt = min(c * 2, 256)
            layers += [sn(nn.Conv2d(c, nxt, 4, stride=2, padding=1)),
                       nn.LeakyReLU(0.2, inplace=True)]
            c = nxt
        layers += [nn.Conv2d(c, 1, 4, stride=1, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MultiScaleDiscriminator(nn.Module):
    """Two PatchGANs, at full and half resolution."""

    def __init__(self, in_channels=3, width=32, scales=(1.0, 0.5)):
        super().__init__()
        self.scales = scales
        self.nets = nn.ModuleList(
            [PatchDiscriminator(in_channels, width) for _ in scales])

    def forward(self, x):
        out = []
        for s, net in zip(self.scales, self.nets):
            xi = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode="bilinear",
                                                  align_corners=False, antialias=True)
            out.append(net(xi))
        return out


class RegionDiscriminators(nn.Module):
    """One PatchGAN per face region, after LivePortrait's `D_face` and `D_lip`.

    Why this exists. A perceptual or L1 term on a crop lowers the error there, but its
    best answer under uncertainty is still an average, which is smooth. Only a
    discriminator asks "does this look real?", and that is the question that produces
    crisp teeth and eyelashes. LivePortrait's cascaded GAN loss is
    `L_GAN,global + L_GAN,face + L_GAN,lip` with each discriminator trained from scratch;
    this project had only the global one, which is why the mouth could have correct lip
    shape and mushy teeth at the same time.

    Each region is cropped with the same boxes as `RegionLoss` and resized to a fixed
    `out_size`, so a discriminator sees a consistent scale whatever the box's shape --
    and so the eye crop, which is small, is not judged at a handful of pixels.

    Returns a flat list of logits, like `MultiScaleDiscriminator`, so `hinge_d_loss`
    and `hinge_g_loss` take it unchanged.
    """

    def __init__(self, boxes=None, out_size=128, width=32, in_channels=3):
        super().__init__()
        self.boxes = boxes or dict(RegionLoss.DEFAULT_BOXES)
        self.out_size = out_size
        self.names = sorted(self.boxes)
        self.nets = nn.ModuleList(
            [PatchDiscriminator(in_channels, width) for _ in self.names])

    def _crop(self, x, box):
        _, _, h, w = x.shape
        y0, y1, x0, x1 = box
        c = x[:, :, int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        return F.interpolate(c, size=(self.out_size, self.out_size),
                             mode="bilinear", align_corners=False)

    def forward(self, x):
        return [net(self._crop(x, self.boxes[n])) for n, net in zip(self.names, self.nets)]


def hinge_d_loss(real_logits, fake_logits):
    loss = 0.0
    for r, f in zip(real_logits, fake_logits):
        loss = loss + F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean()
    return loss / max(1, len(real_logits))


def hinge_g_loss(fake_logits):
    loss = 0.0
    for f in fake_logits:
        loss = loss - f.mean()
    return loss / max(1, len(fake_logits))


# ---------------------------------------------------------------------------
def charbonnier_error(residual, epsilon=1e-3):
    return (residual.square() + epsilon**2).sqrt() - epsilon


def high_frequency_error(residual):
    mean = F.avg_pool2d(residual, 5, 1, 2, count_include_pad=False)
    return (residual - mean).abs().mean()


def multiscale_ssim_loss(pred, target):
    """Five-scale SSIM loss on [0, 1] RGB with an 11-pixel Gaussian window."""
    weights = (.0448, .2856, .3001, .2363, .1333)
    channels = pred.shape[1]
    axis = torch.arange(-5, 6, device=pred.device, dtype=pred.dtype)
    gaussian = (-axis.square() / (2 * 1.5**2)).exp()
    gaussian = gaussian / gaussian.sum()
    horizontal = gaussian.expand(channels, 1, 1, -1).contiguous()
    vertical = horizontal.transpose(-1, -2).contiguous()

    def smooth(value):
        value = F.conv2d(value, horizontal, groups=channels)
        return F.conv2d(value, vertical, groups=channels)

    score = 1.0
    for i, weight in enumerate(weights):
        mean_p, mean_t = smooth(pred), smooth(target)
        var_p = (smooth(pred.square()) - mean_p.square()).clamp_min(0)
        var_t = (smooth(target.square()) - mean_t.square()).clamp_min(0)
        covariance = smooth(pred * target) - mean_p * mean_t
        contrast = (2 * covariance + .03**2) / (var_p + var_t + .03**2)
        if i == len(weights) - 1:
            luminance = (2 * mean_p * mean_t + .01**2) / (mean_p.square() + mean_t.square() + .01**2)
            contrast = contrast * luminance
        else:
            pred = F.avg_pool2d(pred, 2)
            target = F.avg_pool2d(target, 2)
        score = score * contrast.mean(dim=(-2,-1)).clamp(1e-6, 1).pow(weight)
    return 1 - score.mean()


class LiteLoss(nn.Module):
    """The full objective. Returns (total, parts) with parts as plain floats."""

    def __init__(self, pretrained_vgg=True, w_l1=10.0, w_vgg=1.0, w_teacher=0.5,
                 w_region=0.5, w_gan=0.0, w_gan_region=0.0,
                 scales=(1.0, 0.5, 0.25), device=None, charbonnier=False):
        super().__init__()
        self.vgg = Vgg19Features(pretrained=pretrained_vgg)
        if device is not None:
            self.vgg = self.vgg.to(device)
        self.perceptual = PerceptualLoss(self.vgg, scales=scales)
        self.region = RegionLoss(self.perceptual)
        self.charbonnier = charbonnier
        self.w = {"l1": w_l1, "vgg": w_vgg, "teacher": w_teacher,
                  "region": w_region, "gan": w_gan, "gan_region": w_gan_region}

    def forward(self, pred, real, teacher=None, fake_logits=None,
                region_fake_logits=None):
        parts = {}
        total = pred.new_zeros(())

        if self.w["l1"]:
            v = charbonnier_error(pred.float() - real.float()).mean() if self.charbonnier else F.l1_loss(pred, real)
            total = total + self.w["l1"] * v
            parts["l1"] = float(v.detach())

        if self.w["vgg"]:
            v = self.perceptual(pred, real)
            total = total + self.w["vgg"] * v
            parts["vgg"] = float(v.detach())

        if self.w["teacher"] and teacher is not None:
            v = self.perceptual(pred, teacher)
            total = total + self.w["teacher"] * v
            parts["teacher"] = float(v.detach())

        if self.w["region"]:
            v = self.region(pred, real)
            total = total + self.w["region"] * v
            parts["region"] = float(v.detach())

        if self.w["gan"] and fake_logits is not None:
            v = hinge_g_loss(fake_logits)
            total = total + self.w["gan"] * v
            parts["gan"] = float(v.detach())

        if self.w["gan_region"] and region_fake_logits is not None:
            v = hinge_g_loss(region_fake_logits)
            total = total + self.w["gan_region"] * v
            parts["ganR"] = float(v.detach())

        parts["total"] = float(total.detach())
        return total, parts
