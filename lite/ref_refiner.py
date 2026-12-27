"""A refiner that also sees the enrolment photo (27 Dec 2026, FINAL_PROTOCOL addendum (v)).

FastRefiner (the teammate's module, imported, not modified) maps the splat's feature image to RGB. It never sees the
photo, so detail the splat loses (beard texture, skin shading, the camera's look) cannot come back. Enrolment-time
adaptation (addendum (s)) showed that the photo holds that detail but copying it naively costs per-frame accuracy.

RefRefiner learns the copy instead, across many people, against real frames:
- keys:   the base encoder's features of the splat rendered at the PHOTO's own codes (same domain as the frame's own
          features, so a frame's mouth finds the photo's mouth whatever the pose or expression);
- values: a separate small encoder of the aligned photo itself (the detail);
- one multi-head cross-attention at one encoder level (default 3: 32x32 tokens for wide5), added to that level's
  features through a ZERO-initialised projection, so a fresh RefRefiner is exactly its base refiner.
The keys and values depend only on the enrolment photo: set_reference() computes them once per person; each frame then
pays for the queries, the attention and the projection.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from semface.render.fast_refiner import FastRefiner, FastRefinerConfig, ResBlock


class RefRefiner(nn.Module):
    def __init__(self, base: FastRefiner, level: int = 3, heads: int = 4) -> None:
        super().__init__()
        self.base, self.level, self.heads = base, level, heads
        cfg: FastRefinerConfig = base.config
        f, w = cfg.unshuffle, cfg.widths
        if not 0 < level < len(w):
            raise ValueError(f"level must be 1..{len(w) - 1}")
        C = w[level]
        if C % heads:
            raise ValueError("width at that level must divide by heads")
        self.p_unshuffle = nn.PixelUnshuffle(f) if f > 1 else nn.Identity()
        self.p_stem = nn.Conv2d(3 * f * f, w[0], 3, padding=1)
        self.p_down = nn.ModuleList(nn.Conv2d(w[l], w[l + 1], 3, stride=2, padding=1) for l in range(level))
        self.p_blocks = nn.ModuleList(ResBlock(w[l]) for l in range(level + 1))
        self.norm_q, self.norm_k = nn.GroupNorm(1, C), nn.GroupNorm(1, C)
        self.q, self.k, self.v = (nn.Conv2d(C, C, 1) for _ in range(3))
        self.o = nn.Conv2d(C, C, 1)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.ref: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    @property
    def config(self) -> FastRefinerConfig:
        return self.base.config

    # ── the reference ────────────────────────────────────────────────────────

    def _encode(self, x: torch.Tensor, upto: int) -> torch.Tensor:
        """the base encoder's features at level `upto` (same weights as forward())"""
        b = self.base
        feat = F.leaky_relu(b.stem(b.unshuffle(x)), 0.2)
        for i in range(upto + 1):
            if i > 0:
                feat = F.leaky_relu(b.down[i - 1](feat), 0.2)
            feat = b.enc[i](feat)
        return feat

    def reference(self, x_ref: torch.Tensor, photo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x_ref (B, in_ch, H, W): the splat at the photo's codes; photo (B, 3, H, W) in 0..1, aligned like the render.
        -> keys, values (B, heads, N, C/heads)"""
        kf = self._encode(x_ref, self.level)
        p = F.leaky_relu(self.p_stem(self.p_unshuffle(photo)), 0.2)
        for i in range(self.level + 1):
            if i > 0:
                p = F.leaky_relu(self.p_down[i - 1](p), 0.2)
            p = self.p_blocks[i](p)
        k, v = self.k(self.norm_k(kf)), self.v(p)
        return self._tokens(k), self._tokens(v)

    def set_reference(self, x_ref: torch.Tensor, photo: torch.Tensor) -> None:
        """compute and keep one person's keys and values (enrolment); forward(x) then uses them"""
        dt = next(self.parameters()).dtype
        with torch.no_grad():
            k, v = self.reference(x_ref.to(dt), photo.to(dt))
        self.ref = (k, v)

    def _tokens(self, t: torch.Tensor) -> torch.Tensor:
        B, C, H, W = t.shape
        return t.reshape(B, self.heads, C // self.heads, H * W).transpose(2, 3)

    # ── a frame ─────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor, ref: Optional[tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        ref = ref if ref is not None else self.ref
        b, cfg = self.base, self.base.config
        u = b.unshuffle(x)
        feat = F.leaky_relu(b.stem(u), 0.2)
        skips = []
        for i, blocks in enumerate(b.enc):
            if i > 0:
                feat = F.leaky_relu(b.down[i - 1](feat), 0.2)
            feat = blocks(feat)
            if i == self.level and ref is not None:
                feat = feat + self._attend(feat, ref)
            skips.append(feat)
        for i in reversed(range(len(b.dec))):
            feat = b.up[i](feat) + skips[i]
            feat = b.dec[i](feat)
        out = b.head(feat)
        if cfg.rgb_skip:
            n = cfg.out_ch * cfg.unshuffle ** 2
            out = out + u[:, :n]
        return b.shuffle(out)

    def _attend(self, feat: torch.Tensor, ref: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        k, v = ref
        B, C, H, W = feat.shape
        if k.shape[0] != B:
            k, v = k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)
        q = self._tokens(self.q(self.norm_q(feat)))
        a = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype))       # B, heads, N, C/heads
        a = a.transpose(2, 3).reshape(B, C, H, W)
        return self.o(a)


# ── checkpoints ───────────────────────────────────────────────────────────────

def ref_config(model: RefRefiner) -> dict:
    return {"level": model.level, "heads": model.heads}


def build(ckpt: dict) -> nn.Module:
    """a FastRefiner, or a RefRefiner when the checkpoint carries 'refcond' (weights loaded, eval mode)"""
    base = FastRefiner(FastRefinerConfig(**ckpt["config"]))
    state = ckpt.get("ema") or ckpt["model"]
    if "refcond" not in ckpt:
        base.load_state_dict(state)
        return base.eval()
    m = RefRefiner(base, **ckpt["refcond"])
    m.load_state_dict(state)
    return m.eval()


def load_any(path, device="cpu", half=False) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = build(ckpt).to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.half() if half else m
