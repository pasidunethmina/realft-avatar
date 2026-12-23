"""Score every receiver against the real Ava-256 camera frames, per yaw band.

Alignment. Renders share GAGAvatar's 512 px camera; the real frames are 667x1024
camera images. Each real frame is mapped into the render frame by a scale +
translation fitted on head SILHOUETTES above the chin line, which works at any
yaw (landmark detectors fail on profiles):

  * render silhouette: GAGAvatar's render (non-black), above the chin line;
  * real silhouette:  the dataset's head mask (hair, skin, lips, teeth, tongue);
  * the chin line comes from the projected FLAME landmarks in the drive
    (mouth + 0.8 x eye-to-mouth distance), so shoulders and torso never count;
  * scale is searched; translation matches the top of the head and the
    horizontal centre of the band below it.

The same mapping is applied for every model, so all models face the same target.
It is fitted to GAGAvatar's silhouette, a small advantage to GAGAvatar that only
makes a student win harder. Scores: DISTS and LPIPS (alex) on the head region
(warped real mask above the chin line), both images black outside it, cropped to
the region's box and resized to 256.

    ~/lite-venv/bin/python -I files/multiview-bench/score.py ~/ava256/bench/ADL311 ~/ava256/bench/AAN112
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lite.third_party.dists import DISTS   # noqa: E402
import lpips                                # noqa: E402

BANDS = [(0, 10), (10, 25), (25, 40), (40, 55), (55, 70), (70, 95)]
EYES, MOUTH = slice(0, 8), slice(8, 16)     # lite.expression.FACE_LANDMARKS order


def frames(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def chin_line(lm):
    """Pixel row of the chin line; landmarks are normalised to [-1, 1], y down."""
    y = (lm[:, 1] + 1) * 256
    eye, mouth = y[EYES].mean(), y[MOUTH].mean()
    return float(min(y[MOUTH].max() + 0.8 * (mouth - eye), 511))


def fit(render_mask, real_mask, cut):
    """Scale + translation mapping real -> render, by silhouette IoU above `cut`."""
    R = render_mask.copy(); R[int(cut):] = 0
    ys, xs = np.nonzero(R)
    my, mx = np.nonzero(real_mask)
    if len(ys) < 500 or len(my) < 500:
        return None
    top_r = ys.min()
    band_r = xs[ys < top_r + 0.4 * (cut - top_r)].mean()
    top_m = my.min()
    best = None
    for s in np.linspace(0.25, 1.6, 55):
        # map real (x, y) -> (s x + tx, s y + ty): top of head and band centre agree
        band_m = mx[my < top_m + 0.4 * (cut - top_r) / s].mean()
        tx, ty = band_r - s * band_m, top_r - s * top_m
        A = np.float32([[s, 0, tx], [0, s, ty]])
        W = cv2.warpAffine(real_mask, A, (512, 512), flags=cv2.INTER_NEAREST)
        W[int(cut):] = 0
        iou = np.logical_and(W, R).sum() / max(np.logical_or(W, R).sum(), 1)
        if best is None or iou > best[0]:
            best = (iou, A)
    return best


def refine_ecc(real, g, A, cut, max_scale=0.25, max_shift=50.0):
    """Optional (--ecc): refine the silhouette fit A photometrically, as tools/prep_realft.py does
    for the training targets. Affine ECC between the real frame (warped by A) and GAGAvatar's
    render, inside the render's head above the chin line. Returns (A, cc or None if rejected)."""
    gray = lambda a: cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (0, 0), 2)
    tmpl = gray(g)
    w = gray(cv2.warpAffine(real, A, (512, 512), flags=cv2.INTER_AREA))
    m = (g.max(axis=2) > 12).astype(np.uint8)
    m[int(cut):] = 0
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(tmpl, w, W, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), m, 5)
    except cv2.error:
        return A, None
    sv = np.linalg.svd(W[:, :2], compute_uv=False)
    if abs(sv[0] - 1) > max_scale or abs(sv[1] - 1) > max_scale or sv[0] / sv[1] > 1.15 \
            or np.abs(W[:, 2]).max() > max_shift:
        return A, None
    H = lambda M: np.vstack([M, [0, 0, 1]])
    return (np.linalg.inv(H(W.astype(np.float64))) @ H(A.astype(np.float64)))[:2].astype(np.float32), float(cc)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", type=Path, nargs="+")
    ap.add_argument("--min-iou", type=float, default=0.6)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--size", type=int, default=256,
                    help="head-crop size scored. 256 averages out patterns near the 512 px Nyquist "
                         "frequency; 512 keeps them (render resolution)")
    ap.add_argument("--align", choices=("silhouette", "geo"), default="silhouette",
                    help="geo: realign.py's landmark alignment (<bench>/align.npz); --min-iou then only drops "
                         "frames with no alignment, never by silhouette overlap")
    ap.add_argument("--ecc", action="store_true",
                    help="refine each frame's alignment photometrically (rows get 'ecc': cc or None)")
    ap.add_argument("--arms", default="", help="comma list of render names to score (gagavatar always)")
    ap.add_argument("--sheet", type=Path, default=None, help="write a visual check image")
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    dists, lp = DISTS().to(dev).eval(), lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1).float().div(255)[None].to(dev)
    rows, sheet = [], []
    for bench in args.benches:
        meta = json.loads((bench / "meta.json").read_text())
        geo = dict(np.load(bench / "align.npz")) if args.align == "geo" else None
        for cam, c in meta["cameras"].items():
            d = bench / "renders" / cam
            if not (d / "gagavatar.avi").is_file():
                continue
            lm = np.load(d / "drive.npz")["face_landmarks"]
            keep = set(args.arms.split(",")) | {"gagavatar"} if args.arms else None
            renders = {p.stem: frames(p) for p in sorted(d.glob("*.avi")) if keep is None or p.stem in keep}
            # refresh_* renders (refresh_oracle.py) come from an avatar built on a side-view
            # photo, framed differently: they get their own alignment, from their own
            # silhouette and landmarks, exactly as GAGAvatar gets its own.
            own = {k: renders.pop(k) for k in [k for k in renders if k.startswith("refresh_")]}
            own_lm = np.load(d / "refresh_lm.npy") if own and (d / "refresh_lm.npy").is_file() else None
            for i, ref_render in enumerate(renders["gagavatar"]):
                real = cv2.cvtColor(cv2.imread(str(bench / f"targets/{cam}/{i:04d}.png")), cv2.COLOR_BGR2RGB)
                mask = cv2.imread(str(bench / f"targets/{cam}/{i:04d}_mask.png"), cv2.IMREAD_GRAYSCALE)
                cut = chin_line(lm[i])
                rmask = (ref_render.max(axis=2) > 12).astype(np.uint8)
                if geo is not None:
                    G = geo[cam][i]
                    if np.isfinite(G).all():
                        W = cv2.warpAffine((mask > 127).astype(np.uint8), G, (512, 512), flags=cv2.INTER_NEAREST)
                        R = rmask.copy(); W[int(cut):] = 0; R[int(cut):] = 0
                        got = (np.logical_and(W, R).sum() / max(np.logical_or(W, R).sum(), 1), G) if W.sum() > 500 else None
                    else:
                        got = None
                else:
                    got = fit(rmask, (mask > 127).astype(np.uint8), cut)
                if got is None or (geo is None and got[0] < args.min_iou):
                    rows.append({"capture": meta["capture"], "cam": cam, "yaw": c["yaw"], "frame": i,
                                 "iou": None if got is None else float(got[0])})
                    continue
                iou, A = got
                cc = None
                if args.ecc:
                    A, cc = refine_ecc(real, ref_render, A, cut)
                tgt = cv2.warpAffine(real, A, (512, 512), flags=cv2.INTER_AREA)
                m = cv2.warpAffine(mask, A, (512, 512), flags=cv2.INTER_LINEAR) > 127
                m[int(cut):] = False
                ys, xs = np.nonzero(m)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                crop = lambda a: cv2.resize(np.where(m[..., None], a, 0)[y0:y1, x0:x1], (args.size, args.size),
                                            interpolation=cv2.INTER_AREA)
                t = to_t(crop(tgt))
                row = {"capture": meta["capture"], "cam": cam, "yaw": c["yaw"], "frame": i, "iou": float(iou)}
                if args.ecc:
                    row["ecc"] = cc
                for name, seq in renders.items():
                    p = to_t(crop(seq[i]))
                    row[name] = {"dists": float(dists(p, t)), "lpips": float(lp(p * 2 - 1, t * 2 - 1))}
                if own_lm is not None and "refresh_gaga" in own and i < len(own["refresh_gaga"]):
                    cut2 = chin_line(own_lm[i])
                    got2 = fit((own["refresh_gaga"][i].max(axis=2) > 12).astype(np.uint8),
                               (mask > 127).astype(np.uint8), cut2)
                    if got2 is not None and got2[0] >= args.min_iou:
                        A2 = got2[1]
                        tgt2 = cv2.warpAffine(real, A2, (512, 512), flags=cv2.INTER_AREA)
                        m2 = cv2.warpAffine(mask, A2, (512, 512), flags=cv2.INTER_LINEAR) > 127
                        m2[int(cut2):] = False
                        ys2, xs2 = np.nonzero(m2)
                        b2 = ys2.min(), ys2.max() + 1, xs2.min(), xs2.max() + 1
                        crop2 = lambda a: cv2.resize(np.where(m2[..., None], a, 0)[b2[0]:b2[1], b2[2]:b2[3]],
                                                     (args.size, args.size), interpolation=cv2.INTER_AREA)
                        t2 = to_t(crop2(tgt2))
                        for name, seq in own.items():
                            if i < len(seq):
                                p2 = to_t(crop2(seq[i]))
                                row[name] = {"dists": float(dists(p2, t2)), "lpips": float(lp(p2 * 2 - 1, t2 * 2 - 1))}
                        row["refresh_iou"] = float(got2[0])
                rows.append(row)
                if args.sheet is not None and i == 0:
                    sheet.append(np.hstack([crop(tgt)] + [crop(renders[k][i]) for k in sorted(renders)]))
    scored = [r for r in rows if "gagavatar" in r]
    models = sorted({k for r in scored for k in r if isinstance(r[k], dict)})
    print(f"scored {len(scored)} of {len(rows)} frames (rest: silhouette IoU below {args.min_iou})")
    print(f"{'|yaw|':>8} {'n':>4}  " + "".join(f"{m:>22}" for m in models))
    table = {}
    for lo, hi in BANDS:
        sel = [r for r in scored if lo <= abs(r["yaw"]) < hi]
        if not sel:
            continue
        cell = {m: {k: float(np.mean([r[m][k] for r in sel if m in r])) for k in ("dists", "lpips")}
                for m in models}
        table[f"{lo}-{hi}"] = {"n": len(sel), **cell}
        print(f"{lo:>3}-{hi:<4} {len(sel):>4}  " + "".join(
            f"{cell[m]['dists']:>11.4f}/{cell[m]['lpips']:.4f}" for m in models))
    print("(each cell: DISTS / LPIPS, lower is better)")
    # Uncertainty across PEOPLE: resample captures (not frames, which are correlated
    # within a person), paired against GAGAvatar on the same frames.
    caps = sorted({r["capture"] for r in scored})
    if len(caps) >= 3:
        rng = np.random.default_rng(0)
        print(f"\nvs GAGAvatar, DISTS % change [95% CI over {len(caps)} people, bootstrap]; negative = better")
        print(f"{'|yaw|':>8}  " + "".join(f"{m:>22}" for m in models if m != "gagavatar"))
        for lo, hi in BANDS:
            sel = [r for r in scored if lo <= abs(r["yaw"]) < hi]
            if not sel:
                continue
            per = {c: [r for r in sel if r["capture"] == c] for c in caps}
            per = {c: v for c, v in per.items() if v}
            names = list(per)
            draws = [rng.choice(len(names), len(names)) for _ in range(2000)]
            cells = []
            for m in models:
                if m == "gagavatar":
                    continue
                # paired frames, so mean(m)/mean(gaga) = sum(m)/sum(gaga) per resample
                sm = np.array([sum(r[m]["dists"] for r in per[c] if m in r) for c in names])
                sg = np.array([sum(r["gagavatar"]["dists"] for r in per[c] if m in r) for c in names])
                rel = lambda idx: 100 * (sm[idx].sum() / sg[idx].sum() - 1)
                point = rel(np.arange(len(names)))
                ci = np.percentile([rel(d) for d in draws], [2.5, 97.5])
                table[f"{lo}-{hi}"].setdefault("vs_gagavatar_dists_pct", {})[m] = [point, *map(float, ci)]
                cells.append(f"{point:+6.1f} [{ci[0]:+5.1f},{ci[1]:+5.1f}]")
            print(f"{lo:>3}-{hi:<4}  " + "".join(f"{c:>22}" for c in cells))
    if args.json:
        args.json.write_text(json.dumps({"bands": table, "frames": rows}, indent=1))
    if args.sheet is not None and sheet:
        w = max(s.shape[1] for s in sheet)
        cv2.imwrite(str(args.sheet), cv2.cvtColor(np.vstack([np.pad(s, ((0, 0), (0, w - s.shape[1]), (0, 0)))
                                                              for s in sheet]), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
