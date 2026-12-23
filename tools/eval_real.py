"""Score checkpoints against REAL frames of unseen speakers (tools/real_data.py).

Same samples for every checkpoint. Prediction and target are both blacked out
outside the head mask, so shoulders and background (the teacher's job) do not
count. DISTS + LPIPS(alex) for the frame, DISTS for RegionLoss's mouth and eye
boxes, per yaw band. Interleaves checkpoints batch by batch.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "tools"))
from lite.expression import architecture_options          # noqa: E402
from lite.losses import RegionLoss                          # noqa: E402
from lite.model3d import LiteRenderer3D                     # noqa: E402
from lite.third_party.dists import DISTS                   # noqa: E402
from train3d import attach_blendshapes, GagaSet, conditioning, normalise       # noqa: E402
import lpips                                                # noqa: E402

BANDS = [(0, 10), (10, 17), (17, 90)]


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    arch = architecture_options(a)
    model = LiteRenderer3D(preset=ck["preset"], num_kp=a["num_kp"],
                           upscale=a["size"] // a["ref_size"],
                           flow_refine=a.get("flow_refine", "none"),
                           max_shift_px=a.get("max_shift_px", 2.0), **arch).to(device).eval()
    model.load_state_dict(ck["model"])
    stats = (torch.tensor(ck["kp_mean"], device=device), torch.tensor(ck["kp_std"], device=device))
    return model, stats, arch, a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/home/pasindu/real_data/built")
    ap.add_argument("--drives", help="Source drives for direct expression models")
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path, repeatable")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    models = {}
    for item in args.checkpoint:
        label, path = item.split("=", 1)
        models[label] = load(path, device)
    first = next(iter(models.values()))
    for label, (_, _, arch, a) in models.items():
        required = ("native_reference_detail", "expression_film", "anatomical_heatmaps")
        if (any(arch[k] != first[2][k] for k in required)
                or (a["size"], a["ref_size"]) != (first[3]["size"], first[3]["ref_size"])):
            raise SystemExit(f"{label}: different inputs from the first checkpoint")
    arch, a = first[2], first[3]
    ds = GagaSet(args.data, args.split, a["size"],
                 512 if arch["native_reference_detail"] else a["ref_size"], real=True,
                 expression_film=arch["expression_film"],
                 anatomical_heatmaps=arch["anatomical_heatmaps"])
    if any(v[2]["direct_expression"] or v[2]["personal_basis"] for v in models.values()):
        attach_blendshapes(ds, args.drives or os.path.join(os.path.dirname(os.path.abspath(args.data)), "drives"))
    if any(v[3].get("eyelid_kp") for v in models.values()):
        from lite.eyelids import extend_sample
        for meta in ds.meta:
            extend_sample(meta)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4)
    print(f"{len(ds)} real frames over {len(ds.dirs)} unseen speakers")
    dists = DISTS().to(device).eval()
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    boxes = {k: v for k, v in RegionLoss.DEFAULT_BOXES.items()}
    rows = {label: [] for label in models}
    with torch.no_grad():
        for s in dl:
            ref, tgt = s["ref"].to(device), s["target"].to(device)
            m = s["loss_mask"].to(device)
            one = torch.ones(ref.shape[0], 1, device=device)
            for label, (model, stats, _, config) in models.items():
                count = config["num_kp"]
                x_s, x_d = normalise(s["x_s"][:, :count].to(device), s["x_d"][:, :count].to(device), stats)
                call = model.prepare_call(ref, x_s)
                pred = model(call["pyramid"], x_s, x_d, s["R_s"].to(device), s["R_d"].to(device),
                             one, one, ref=call, **conditioning(s, device)).float().clamp(0, 1)
                p, t = pred * m, tgt * m
                d = dists(p, t, batch_average=False).reshape(-1)
                l = lp(p * 2 - 1, t * 2 - 1).flatten()
                region = {}
                for name, (y0, y1, x0, x1) in boxes.items():
                    H, W = p.shape[-2:]
                    sl = (..., slice(int(y0 * H), int(y1 * H)), slice(int(x0 * W), int(x1 * W)))
                    region[name] = dists(p[sl], t[sl], batch_average=False).reshape(-1)
                for j in range(len(d)):
                    rows[label].append({"yaw": float(s["yaw"][j]), "dists": float(d[j]),
                                        "lpips": float(l[j]),
                                        **{n: float(v[j]) for n, v in region.items()}})
    metrics = ["dists", "lpips", "mouth", "eyes"]
    report = {}
    print(f"{'band':>8} {'n':>5} " + " ".join(f"{lab[:14] + ' ' + k:>22}" for lab in models for k in metrics))
    for lo, hi in BANDS + [(0, 90)]:
        line, n = [], 0
        for label in models:
            sel = [r for r in rows[label] if lo <= r["yaw"] < hi]
            n = len(sel)
            report.setdefault(f"{lo}-{hi}", {})[label] = {
                k: float(np.mean([r[k] for r in sel])) if sel else float("nan") for k in metrics}
            line += [report[f"{lo}-{hi}"][label][k] for k in metrics]
        report[f"{lo}-{hi}"]["n"] = n
        print(f"{lo:>3}-{hi:<4} {n:>5} " + " ".join(f"{x:>22.4f}" for x in line))
    if args.json_out:
        json.dump({"report": report, "rows": rows}, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
