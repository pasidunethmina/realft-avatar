# coding: utf-8
"""Score LiteRenderer3D against its teacher, by head pose.

Training validated on L1, which is cheap but not what the project quotes. This
scores the same held-out identities with DISTS and LPIPS -- the two metrics that
track human judgement on this content (0.86 and 0.85 against MOS; PSNR and SSIM
are 0.52 and 0.53, so they are reported but must not be used to rank).

Everything is reported per yaw band, because the whole point of a 3D teacher is
the poses no real dataset contains. A mean over uniformly sampled poses would be
dominated by the easy frontal ones and would hide the failure this exists to fix.

The ground truth here is GAGAvatar's own render, so these numbers say how
faithfully the student reproduces its teacher -- NOT how close it is to a
photograph. The student cannot beat GAGAvatar on this measure by construction.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "tools"))

from evaluate import Scorer                           # noqa: E402
from lite.losses import RegionLoss, Vgg19Features     # noqa: E402
from lite.model3d import LiteRenderer3D               # noqa: E402
from lite.expression import architecture_options
from train3d import GagaSet, conditioning                           # noqa: E402

try:
    from lite.third_party.dists import DISTS
except Exception as e:
    DISTS, _ERR = None, e
try:
    import lpips as _lpips_pkg
except Exception:
    _lpips_pkg = None

BANDS = [(0, 10), (10, 17), (17, 25), (25, 35), (35, 90)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",
                    default="/mnt/pasindu_drive/lite_runs/gaga3d_m256/last.pt")
    ap.add_argument("--data", default="/mnt/pasindu_drive/gaga_data")
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--ref-size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=1200)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--bands", default="",
                    help="override the yaw bands, 'lo:hi,lo:hi' (v5.0 wide set: "
                         "0:10,10:17,17:25,25:35,35:45,45:60,60:90)")
    args = ap.parse_args()
    if args.bands:
        global BANDS
        BANDS = [tuple(float(v) for v in b.split(":")) for b in args.bands.split(",")]

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    preset = ck.get("preset") or ck.get("args", {}).get("preset")
    if preset is None:
        raise SystemExit(f"{args.checkpoint}: no preset recorded; refusing to guess")
    # Read every architecture switch from the checkpoint. Defaulting one of
    # these silently is how the LiteMotion A/B came to score the wrong model
    # twice (RESULTS.md 6): `flow_refine` changes the parameter set, so a
    # mismatch would fail loudly here -- but `max_shift_px` would not, and a
    # wrong bound quietly changes what the model does.
    targs = ck.get("args", {})
    refine = targs.get("flow_refine", "none")
    shift = targs.get("max_shift_px", 2.0)
    num_kp = targs.get("num_kp", 21)
    arch = architecture_options(targs)
    model = LiteRenderer3D(preset=preset, num_kp=num_kp,
                           upscale=args.size // args.ref_size,
                           flow_refine=refine,
                           max_shift_px=shift, **arch).to(device).eval()
    model.load_state_dict(ck["model"])
    mu = torch.tensor(ck["kp_mean"], device=device)
    sd = torch.tensor(ck["kp_std"], device=device)
    print(f"{os.path.basename(os.path.dirname(args.checkpoint))} "
          f"step {ck.get('step','?')}, preset {preset}, num_kp {num_kp}, "
          f"flow_refine {refine}, {model.num_params()/1e6:.2f} M")

    image_ref_size = 512 if arch["native_reference_detail"] else args.ref_size
    ds = GagaSet(args.data, args.split, args.size, image_ref_size,
                 expression_film=arch["expression_film"],
                 anatomical_heatmaps=arch["anatomical_heatmaps"])
    if targs.get("eyelid_kp"):
        from lite.eyelids import extend_sample
        for meta in ds.meta:
            extend_sample(meta)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4)
    print(f"{len(ds)} samples over {len(ds.dirs)} unseen identities; "
          f"scoring {min(args.max_frames, len(ds))}")

    vgg = Vgg19Features(pretrained=True).to(device).eval()
    if DISTS is None:
        raise SystemExit(f"DISTS unavailable ({_ERR}); refusing to report without it")
    dists = DISTS().to(device).eval()
    lp = (None if _lpips_pkg is None
          else _lpips_pkg.LPIPS(net="alex", verbose=False).to(device).eval())
    boxes = dict(RegionLoss.DEFAULT_BOXES)

    scorers = {b: Scorer(vgg, device, dists, lp) for b in range(len(BANDS))}
    n = 0
    # High-frequency placement, the metric this project's section 4e is about.
    # DISTS and LPIPS both mix "how much detail" with "where the detail is";
    # these two separate them, which is what made the real defect visible.
    def _hf(x):
        g = x.mean(dim=1, keepdim=True)
        lo = F.interpolate(
            F.interpolate(g, scale_factor=0.5, mode="bilinear",
                          align_corners=False, antialias=True),
            size=g.shape[-2:], mode="bilinear", align_corners=False)
        return g - lo

    def _hf_stats(pred, tgt):
        """Per-image (correlation, energy ratio) of the high-frequency maps."""
        hp, ht = _hf(pred), _hf(tgt)
        a = hp.flatten(1); b = ht.flatten(1)
        a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
        corr = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-9)
        ep = hp.abs().mean(dim=(1, 2, 3)) / pred.mean(1).std(dim=(1, 2)).clamp_min(1e-6)
        et = ht.abs().mean(dim=(1, 2, 3)) / tgt.mean(1).std(dim=(1, 2)).clamp_min(1e-6)
        return corr, ep / et.clamp_min(1e-9)

    extra = {b: {"hfcorr": [], "hfratio": []} for b in range(len(BANDS))}

    with torch.no_grad():
        for s in dl:
            if n >= args.max_frames:
                break
            ref = s["ref"].to(device)
            tgt = s["target"].to(device)
            x_s = (s["x_s"].to(device) - mu) / sd
            x_d = (s["x_d"].to(device) - mu) / sd
            R_s, R_d = s["R_s"].to(device), s["R_d"].to(device)
            one = torch.ones(ref.shape[0], 1, device=device)
            call = model.prepare_call(ref, x_s)
            pred = model(call["pyramid"], x_s, x_d, R_s, R_d, one, one, ref=call,
                         **conditioning(s, device))
            hc, hr = _hf_stats(pred.float().clamp(0, 1), tgt.float())
            for j, y in enumerate(s["yaw"].tolist()):
                b = next((i for i, (lo, hi) in enumerate(BANDS) if lo <= y < hi), None)
                if b is None:
                    continue
                p = (pred[j].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                     * 255).astype(np.uint8)
                t = (tgt[j].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                scorers[b].add(p, t, boxes)
                extra[b]["hfcorr"].append(float(hc[j]))
                extra[b]["hfratio"].append(float(hr[j]))
                n += 1
            print(f"  {n}", end="\r", flush=True)

    keys = ["dists", "lpips", "eyes:dists", "mouth:dists", "psnr", "ssim"]
    keys = [k for k in keys if any(k in sc.acc for sc in scorers.values())]
    keys += ["hfcorr", "hfratio"]
    hdr = f"{'|yaw-ref|':>12} {'n':>5}  " + "".join(f"{k:>12}" for k in keys)
    print("\n" + hdr)
    print("-" * len(hdr))
    rows = []
    for b, (lo, hi) in enumerate(BANDS):
        sc = scorers[b]
        if not sc.acc.get("dists"):
            continue
        m = {k: float(np.mean(sc.acc[k])) for k in keys if k in sc.acc}
        m.update({k: float(np.mean(v)) for k, v in extra[b].items() if v})
        tag = f"{lo}-{hi} deg" if hi < 90 else f"{lo}+ deg"
        print(f"{tag:>12} {len(sc.acc['dists']):5d}  " +
              "".join(f"{m[k]:12.4f}" for k in keys) +
              ("   <- HDTF ends" if hi == 17 else ""))
        rows.append({"lo": lo, "hi": hi, "n": len(sc.acc["dists"]), **m})

    ins = [r for r in rows if r["hi"] <= 17]
    out = [r for r in rows if r["lo"] >= 17]
    if ins and out:
        print("\nInside HDTF's yaw range vs outside -- the v1 comparison:")
        for k in keys:
            a = sum(r[k] * r["n"] for r in ins) / sum(r["n"] for r in ins)
            c = sum(r[k] * r["n"] for r in out) / sum(r["n"] for r in out)
            print(f"  {k:<12} {a:8.4f} -> {c:8.4f}   {100*(c-a)/a:+7.1f}%")
        print("\n  v1 (LiteRenderer, real video, same split point): "
              "DISTS +173.9%, LPIPS +219.7%  [RESULTS.md 4c]")
        print("  NOTE: v1's figure is against PHOTOGRAPHS; this one is against the"
              "\n  teacher's renders. The percentages measure the same thing -- how"
              "\n  much worse the model gets outside HDTF's poses -- but the targets"
              "\n  differ, so they are indicative rather than strictly comparable.")

    if args.json_out:
        json.dump({"checkpoint": args.checkpoint, "bands": rows},
                  open(args.json_out, "w"), indent=1)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
