# coding: utf-8
"""PROBE (validation people only): does tuning the refiner on the person's ONE enrolment photo help?

For each validation person: build the 50k splat from ref.png (as at test time), render it at the photo's own
camera (GAGAvatar's tracked transform, the photo's own expression), and fine-tune a copy of the refiner so that
render matches the tracked, matted photo (LPIPS-VGG + L1). Then score the person's real validation frames
exactly as train_realft.py's validation does (head-crop DISTS/LPIPS vs the real frame, next to GAGAvatar;
whole-frame LPIPS above the chin for HDTF), after 0, 25, 50, 100, 200 tuning steps.

No test person is touched: --people is checked against the same exclusion lists as train_realft.py.
"""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_realft as T  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import lpips  # noqa: E402
from semface.render.gagavatar import N_FLAME_VERTS  # noqa: E402


def source_features(r, sp, tr, dev):
    """the splat's 32-channel features at the enrolment photo's own camera and expression"""
    st = sp.state
    with torch.no_grad():
        exp = torch.as_tensor(tr["expcode"], dtype=torch.float32)[None].to(dev)
        jaw = torch.as_tensor(tr["posecode"][3:6], dtype=torch.float32)[None].to(dev)
        eye = torch.as_tensor(tr["eyecode"], dtype=torch.float32)[None].to(dev)
        pose = torch.cat([torch.zeros_like(jaw), jaw], -1)
        pts = r.flame(shape_params=st["shape"], pose_params=pose, expression_params=exp, eye_pose_params=eye).float()
        gs = dict(st["gs"])
        xyz = gs["xyz"].clone()
        xyz[:, :N_FLAME_VERTS] = pts
        gs["xyz"] = xyz
        return r._render_gaussian(gs_params=gs, cam_matrix=st["base_transform"].clone(),
                                  cam_params=r.model.cam_params)["images"].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--people", required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", default="0,25,50,100,200")
    ap.add_argument("--w-l1", type=float, default=1.0)
    ap.add_argument("--track-cache", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    test = set(json.loads((T.ROOT / "files/hdtf-bench/split.json").read_text())["test"])
    test |= {l.strip() for l in (T.MV / "spent_ava_ids.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
    dev = torch.device("cuda:0")
    r = T.GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=args.track_cache)
    r.load()
    mapping = T.ArkitToFlame.load(T.mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    base = T.FastRefiner(T.FastRefinerConfig(**ck["config"]))
    base.load_state_dict(ck.get("ema") or ck["model"])
    vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    alex = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dists = T.DISTS().to(dev).eval()
    for m in (vgg, alex, dists):
        for q in m.parameters():
            q.requires_grad_(False)
    see = T.lowpass
    stops = [int(x) for x in args.steps.split(",")]
    out = {}
    for name in args.people.split(","):
        if name in test:
            raise SystemExit(f"{name} is a TEST person; refusing")
        p = T.Person(args.data / name, r, mapping)
        tr, _, _ = r.track(T.cv2.cvtColor(T.cv2.imread(str(p.d / "ref.png")), T.cv2.COLOR_BGR2RGB))
        target = torch.as_tensor(np.asarray(tr["image"]), dtype=torch.float32)[None].to(dev)
        target = target / 255 if target.max() > 1.5 else target
        x0 = source_features(r, p.sparse, tr, dev)
        sil = (x0[:, :3].amax(1) > 12 / 255).float(); tsil = (target.amax(1) > 12 / 255).float()
        iou = float((sil * tsil).sum() / ((sil + tsil) > 0).float().sum())
        vs = [s for s in p.samples if not s.get("teacher_only") and s.get("ecc") is not None]
        feats = [torch.cat([r.render_features(p.sparse, p.params(s)) for s in vs[k:k + 8]]) for k in range(0, len(vs), 8)]
        tg = [p.targets(s) for s in vs]
        model = deepcopy(base).to(dev).train()
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        res = {"enrol_iou": iou}
        step = 0
        for stop in stops:
            while step < stop:
                with torch.autocast("cuda", dtype=torch.float16):
                    pred = model(x0).float()
                ps, ts = F.interpolate(see(pred), size=256, mode="area"), F.interpolate(target, size=256, mode="area")
                loss = vgg(ps * 2 - 1, ts * 2 - 1).mean() + args.w_l1 * (see(pred) - target).abs().mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            model.eval()
            rows, fulls = [], []
            with torch.no_grad():
                epred = model(x0).float().clamp(0, 1)
                enrol = float(alex(F.interpolate(epred, size=256, mode="area") * 2 - 1, F.interpolate(target, size=256, mode="area") * 2 - 1))
                for k, fb in enumerate(feats):
                    pred = model(fb).float().clamp(0, 1)
                    b = vs[k * 8:k * 8 + 8]; t = tg[k * 8:k * 8 + 8]
                    real = torch.stack([q[0] for q in t]).to(dev); mask = torch.stack([q[1] for q in t]).to(dev)
                    gaga = torch.stack([q[2] for q in t]).to(dev); boxes = [s["box"] for s in b]
                    pc, gc = T.crop(see(pred), boxes, mask), T.crop(see(gaga), boxes, mask)
                    realc = T.match_colour(real, gc, mask)
                    for i in range(len(b)):
                        rows.append((float(dists(pc[i:i + 1], realc[i:i + 1])), float(alex(pc[i:i + 1] * 2 - 1, realc[i:i + 1] * 2 - 1)),
                                     float(dists(gc[i:i + 1], realc[i:i + 1])), float(alex(gc[i:i + 1] * 2 - 1, realc[i:i + 1] * 2 - 1))))
                        if t[i][4]:
                            cc = [t[i][4]]
                            fr = T.above(t[i][3][None, :3].to(dev) * T.colour_gain(real[i:i + 1], gc[i:i + 1], mask[i:i + 1]), cc).clamp(0, 1)
                            fulls.append((float(alex(T.above(see(pred[i:i + 1]), cc) * 2 - 1, fr * 2 - 1)),
                                          float(alex(T.above(see(gaga[i:i + 1]), cc) * 2 - 1, fr * 2 - 1))))
            model.train()
            m = np.mean(rows, 0)
            row = {"enrol_lpips": enrol, "dists_vs_gaga": 100 * (m[0] / m[2] - 1), "lpips_vs_gaga": 100 * (m[1] / m[3] - 1), "n": len(rows)}
            if fulls:
                f = np.mean(fulls, 0); row["full_vs_gaga"] = 100 * (f[0] / f[1] - 1)
            res[stop] = row
            print(name, stop, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        out[name] = res
        del p, feats, model, opt
        torch.cuda.empty_cache()
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
