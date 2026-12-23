"""Score cross-reenactment benches (make_cross.py): CSIM, AED, APD per arm, as the standard tables.

    CSIM  ArcFace cosine, render vs SOURCE photo (A)             higher = keeps A's identity
    AED   EMICA expression |diff|, render vs DRIVER's real frame (B)  lower = copies B's expression
    APD   EMICA head pose |diff|, render vs DRIVER's real frame        lower = copies B's head pose
No image metric: no real frame of A making B's motion exists. AED/APD are EMICA-based, not the papers' scale.
Mean per pair, then over the 20 pairs; % vs --base with a 4000-bootstrap 95% CI over pairs.
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import std_score as S

MET = ["csim", "aed", "apd"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="gagavatar")
    ap.add_argument("--hdtf", type=Path, default=Path.home() / "hdtf_bench")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    arms = a.arms.split(","); M = S.Models("cuda:0")
    per, names = {}, []
    for b in sorted(a.benches):
        c = json.loads((b / "cross.json").read_text()); fr = c["driver_frames"]
        cache = b / "cross_frames.json"
        have = json.loads(cache.read_text()) if cache.is_file() else {}
        todo = [x for x in arms if x not in have]
        if todo:
            real = S.read_frames(a.hdtf / c["driver"] / "clip.mp4", set(fr))
            rf = {i: M.flame(x) for i, x in real.items()}
            src_id = M.identity(cv2.cvtColor(cv2.imread(str(b / "ref.png")), cv2.COLOR_BGR2RGB))
            for arm in todo:
                rend = S.read_frames(b / f"renders/v/{arm}.avi", set(range(len(fr))))
                vals = {}
                for j, y in rend.items():
                    v = {}
                    e = M.identity(y); v["csim"] = float(e @ src_id) if e is not None else None
                    f, g = M.flame(y), rf.get(fr[j])
                    if f is not None and g is not None:
                        v["aed"] = float(np.abs(f[0] - g[0]).mean()); v["apd"] = float(np.abs(f[1] - g[1]).mean())
                    vals[str(j)] = v
                have[arm] = vals
                print(f"  {b.name} {arm}: {len(vals)} frames", flush=True)
            cache.write_text(json.dumps(have))
        names.append(b.name)
        for arm in arms:
            for m in MET:
                xs = [v.get(m) for v in have[arm].values()]; xs = [x for x in xs if x is not None]
                per.setdefault(arm, {}).setdefault(m, []).append(float(np.mean(xs)) if xs else np.nan)
    rng = np.random.default_rng(0)
    print(f"\n{len(names)} pairs; mean over pairs. AED/APD EMICA-based, not the papers' scale.")
    print(f"{'arm':14s}" + "".join(f"{m.upper()+('↑' if m == 'csim' else '↓'):>10s}" for m in MET))
    for arm in arms:
        print(f"{arm:14s}" + "".join(f"{np.nanmean(per[arm][m]):10.4f}" for m in MET))
    out = {"pairs": names, "per_pair": per, "vs_base": {}}
    print(f"\n% vs {a.base}, [95% CI over pairs]")
    for arm in arms:
        if arm == a.base:
            continue
        row = []
        for m in MET:
            X, Y = np.array(per[arm][m]), np.array(per[a.base][m]); ok = ~(np.isnan(X) | np.isnan(Y)); X, Y = X[ok], Y[ok]
            boot = [100 * (X[s].mean() / Y[s].mean() - 1) for s in (rng.choice(len(X), len(X)) for _ in range(4000))]
            v, (lo, hi) = 100 * (X.mean() / Y.mean() - 1), np.percentile(boot, [2.5, 97.5])
            good = lo > 0 if m == "csim" else hi < 0; bad = hi < 0 if m == "csim" else lo > 0
            row.append(f"{m} {v:+.1f}[{lo:+.1f},{hi:+.1f}]{' better' if good else (' worse' if bad else ' ns')}")
            out["vs_base"].setdefault(arm, {})[m] = [v, lo, hi]
        print(f"{arm:14s} " + "  ".join(row))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
