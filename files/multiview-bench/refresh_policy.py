"""Rate-quality of a view-refresh policy, from frames already scored (no rendering).

A call sends k refresh photos, taken at fixed angles (nearest available camera to each target
angle). For every viewing camera the receiver uses the avatar whose photo is nearest in angle:
the frontal photo, or a refresh. Quality is then the light receiver's (50k sparse splat +
SemFace's refiner) DISTS / LPIPS on that view, from:

    frontal photo    scores_refresh.json  arm "sparse"
    refresh at C     scores_refresh.json  arm "refresh_sparse"      (refresh_oracle.py)
    refresh R -> C   refresh_fade.jsonl   "fade_sparse"             (refresh_fade.py)

Frames are the even ones (refresh_fade.py scored every 2nd); a view whose chosen avatar has no
scored frame is dropped for every policy, so all rows are paired. Reported vs GAGAvatar (frontal
photo) on the same frames, 95% CI over people.

    ~/lite-venv/bin/python -I files/multiview-bench/refresh_policy.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BANDS = [(10, 40), (40, 55), (55, 70), (70, 95), (40, 95)]
POLICIES = {"0 (frontal only)": [], "1 (+55)": [55], "2 (+-55)": [-55, 55],
            "4 (+-45, +-75)": [-75, -45, 45, 75], "6 (+-40,+-60,+-80)": [-80, -60, -40, 40, 60, 80]}


def vdir(y, p):
    y, p = np.radians(y), np.radians(p)
    return np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(vdir(*a) @ vdir(*b), -1, 1))))


def main():
    bench = Path.home() / "ava256/bench"
    base = json.loads((HERE / "scores_refresh.json").read_text())["frames"]
    S = {}                                   # (capture, src, view, frame) -> (dists, lpips)
    G = {}                                   # GAGAvatar, frontal photo
    for r in base:
        if "gagavatar" not in r or r["frame"] % 2:
            continue
        k = (r["capture"], r["cam"], r["frame"])
        G[k] = (r["gagavatar"]["dists"], r["gagavatar"]["lpips"])
        if "sparse" in r:
            S[(r["capture"], "front", r["cam"], r["frame"])] = (r["sparse"]["dists"], r["sparse"]["lpips"])
        if "refresh_sparse" in r:
            S[(r["capture"], r["cam"], r["cam"], r["frame"])] = (r["refresh_sparse"]["dists"], r["refresh_sparse"]["lpips"])
    for line in (HERE / "refresh_fade.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "fade_sparse" in r:
            S[(r["capture"], r["ref_cam"], r["cam"], r["frame"])] = (r["fade_sparse"]["dists"], r["fade_sparse"]["lpips"])
    refreshed = {(k[0], k[1]) for k in S if k[1] != "front"}
    metas = {json.loads((d / "meta.json").read_text())["capture"]: json.loads((d / "meta.json").read_text())
             for d in bench.iterdir() if (d / "meta.json").is_file()}
    # choose each policy's refresh cameras, then each view's source
    choice = {}
    for cap, m in metas.items():
        cams = m["cameras"]
        cand = [c for c in cams if (cap, c) in refreshed]
        for name, targets in POLICIES.items():
            picks = []
            for t in targets:
                c = min(cand, key=lambda c: abs(cams[c]["yaw"] - t), default=None)
                if c is not None and abs(cams[c]["yaw"] - t) < 15 and c not in picks:
                    picks.append(c)
            for v, vc in cams.items():
                src = [("front", abs(ang((vc["yaw"], vc["pitch"]), (0.0, 0.0))))]
                src += [(c, ang((vc["yaw"], vc["pitch"]), (cams[c]["yaw"], cams[c]["pitch"]))) for c in picks]
                choice[(cap, name, v)] = min(src, key=lambda x: x[1])[0]
            choice[(cap, name, "_picks")] = [round(cams[c]["yaw"]) for c in picks]
    rows = []                                 # per (cap, view, frame) with every policy present
    for (cap, v, f), g in G.items():
        if cap not in metas or v not in metas[cap]["cameras"]:
            continue
        got = {name: S.get((cap, choice[(cap, name, v)], v, f)) for name in POLICIES}
        if any(x is None for x in got.values()):
            continue
        rows.append({"cap": cap, "yaw": abs(metas[cap]["cameras"][v]["yaw"]), "g": g, **got})
    print("refresh cameras chosen (yaw):")
    for cap in sorted(metas):
        print(f"  {cap.split('--')[-1]}: " + "; ".join(f"{n.split(' ')[0]}: {choice[(cap, n, '_picks')]}" for n in POLICIES))
    rng = np.random.default_rng(0)
    out = {}
    print(f"\nlight receiver, DISTS % vs GAGAvatar (frontal photo) [95% CI over people]; LPIPS %; negative = better")
    print(f"{'refreshes':>20}" + "".join(f"{f'{lo}-{hi}':>28}" for lo, hi in BANDS))
    for name in POLICIES:
        cells = []
        for lo, hi in BANDS:
            sel = [r for r in rows if lo <= r["yaw"] < hi]
            caps = sorted({r["cap"] for r in sel})
            res = []
            for j in (0, 1):
                sm = np.array([sum(r[name][j] for r in sel if r["cap"] == c) for c in caps])
                sg = np.array([sum(r["g"][j] for r in sel if r["cap"] == c) for c in caps])
                rel = lambda i: 100 * (sm[i].sum() / sg[i].sum() - 1)
                ci = np.percentile([rel(rng.choice(len(caps), len(caps))) for _ in range(2000)], [2.5, 97.5])
                res.append([rel(np.arange(len(caps))), *ci])
            out.setdefault(name, {})[f"{lo}-{hi}"] = {"n": len(sel), "people": len(caps),
                                                      "dists_pct": res[0], "lpips_pct": res[1]}
            cells.append(f"{res[0][0]:+5.1f} [{res[0][1]:+5.1f},{res[0][2]:+5.1f}] {res[1][0]:+5.1f}")
        print(f"{name:>20}" + "".join(f"{c:>28}" for c in cells))
    print(f"\n({len(rows)} paired frames; cell = DISTS % [CI] then LPIPS %)")
    (HERE / "refresh_policy.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
