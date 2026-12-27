"""Grow a trained FastRefiner into a wider/deeper one that computes EXACTLY the same image at the start.

Every level of FastRefiner is additive (skips are added, not concatenated), so widening is clean: old channels keep
their indices, new output channels get small random incoming weights (so they carry features and can learn) and every
weight READING a new channel starts at zero (so nothing old is disturbed). Extra residual blocks start as identity
(conv2 zero). The grown model's output equals the old one's to float precision; checked at the end.

    python tools/grow_refiner.py --src ~/lite_runs/realft/r10/chosen.pt --preset wide5 --out ~/lite_runs/realft/r10_wide5_init.pt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.render.fast_refiner import PRESETS, FastRefiner, FastRefinerConfig  # noqa: E402


def grow(old: FastRefiner, cfg: FastRefinerConfig, std=1e-3, seed=0) -> FastRefiner:
    g = torch.Generator().manual_seed(seed)
    new = FastRefiner(cfg)
    o_sd, n_sd = old.state_dict(), new.state_dict()
    out = {}
    for k, t in n_sd.items():
        if k in o_sd:
            s = o_sd[k]
            if k.endswith("weight"):
                w = torch.randn(t.shape, generator=g) * std        # new rows: small random
                w[:, s.shape[1]:] = 0                              # anything reading a new channel: zero
                w[:s.shape[0], :s.shape[1]] = s
                if k.startswith("head."):
                    w[s.shape[0]:] = 0                             # head has fixed out channels anyway
            else:
                w = torch.zeros(t.shape)
                w[:s.shape[0]] = s
            out[k] = w
        else:                                                      # an added residual block: identity at start
            w = torch.randn(t.shape, generator=g) * std if k.endswith("conv1.weight") else torch.zeros(t.shape)
            out[k] = w
    new.load_state_dict(out)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--preset", default="wide5")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    old = FastRefiner(FastRefinerConfig(**ck["config"]))
    old.load_state_dict(ck.get("ema") or ck["model"])
    cfg = PRESETS[a.preset]
    oc = old.config
    assert len(cfg.widths) == len(oc.widths) and all(n >= o for n, o in zip(cfg.widths, oc.widths)), "can only grow"
    assert all(n >= o for n, o in zip(cfg.enc_blocks, oc.enc_blocks)) and all(n >= o for n, o in zip(cfg.dec_blocks, oc.dec_blocks))
    cfg = FastRefinerConfig(**{**cfg.to_dict(), "in_ch": oc.in_ch, "out_ch": oc.out_ch, "unshuffle": oc.unshuffle,
                               "upsample": oc.upsample, "rgb_skip": oc.rgb_skip})
    new = grow(old, cfg)
    x = torch.randn(2, oc.in_ch, 512, 512)
    with torch.no_grad():
        d = (old.eval()(x) - new.eval()(x)).abs().max().item()
    n_old, n_new = (sum(p.numel() for p in m.parameters()) / 1e6 for m in (old, new))
    print(f"{a.preset}: {n_old:.2f} M -> {n_new:.2f} M params; max |old - grown| on random input = {d:.2e}")
    assert d < 1e-4, "grown model does not reproduce the old one"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "semface-fast-refiner-v1", "config": cfg.to_dict(), "model": new.state_dict(),
                "meta": {"grown_from": str(a.src), "preset": a.preset}}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
