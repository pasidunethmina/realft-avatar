"""Report refresh_fade.jsonl: gain of a view refresh vs GAGAvatar (frontal photo), by the angle
between the refresh camera and the viewing camera. Angle 0 is refresh_oracle (scores_refresh.json).

Paired per frame with GAGAvatar's score on the same camera and frame; 95% CI by resampling
people. "closer" keeps only pairs where the refresh camera is nearer the viewing angle than
the frontal camera is -- the only case where a receiver would use the refresh.

    ~/lite-venv/bin/python -I files/multiview-bench/refresh_fade_report.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BINS = [(0, 0.5), (5, 15), (15, 25), (25, 35), (35, 50)]


def main():
    base = json.loads((HERE / "scores_refresh.json").read_text())["frames"]
    gaga = {(r["capture"], r["cam"], r["frame"]): r["gagavatar"] for r in base if "gagavatar" in r}
    rows = []
    for r in base:                                   # angle 0: the oracle
        if "refresh_gaga" in r and "gagavatar" in r:
            rows.append(dict(capture=r["capture"], angle=0.0, yaw=r["yaw"], closer=True,
                             g=r["gagavatar"], a=r["refresh_gaga"], b=r.get("refresh_sparse")))
    for line in (HERE / "refresh_fade.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = (r["capture"], r["cam"], r["frame"])
        if "fade_gaga" not in r or k not in gaga:
            continue
        rows.append(dict(capture=r["capture"], angle=r["angle"], yaw=r["yaw"],
                         closer=r["angle"] < abs(r["yaw"]) and np.sign(r["ref_yaw"]) == np.sign(r["yaw"]),
                         g=gaga[k], a=r["fade_gaga"], b=r["fade_sparse"]))
    rng = np.random.default_rng(0)
    out = {}
    for sub, keep in (("all pairs", lambda r: True), ("refresh nearer than the front camera", lambda r: r["closer"])):
        for ylo, yhi in ((10, 40), (40, 95)):
            print(f"\n{sub}; viewing |yaw| {ylo}-{yhi}: % vs GAGAvatar (frontal photo) [95% CI over people]; negative = better")
            print(f"{'angle':>8} {'n':>5} {'ppl':>4}   {'GAGA+refresh DISTS':>24} {'light+refresh DISTS':>24} "
                  f"{'GAGA+refr LPIPS':>16} {'light+refr LPIPS':>17}")
            for lo, hi in BINS:
                sel = [r for r in rows if lo <= r["angle"] < hi and ylo <= abs(r["yaw"]) < yhi and keep(r)
                       and r["b"] is not None]
                caps = sorted({r["capture"] for r in sel})
                if len(caps) < 3:
                    continue
                cells = []
                for arm in ("a", "b"):
                    for met in ("dists", "lpips"):
                        sm = np.array([sum(r[arm][met] for r in sel if r["capture"] == c) for c in caps])
                        sg = np.array([sum(r["g"][met] for r in sel if r["capture"] == c) for c in caps])
                        rel = lambda i: 100 * (sm[i].sum() / sg[i].sum() - 1)
                        ci = np.percentile([rel(rng.choice(len(caps), len(caps))) for _ in range(2000)], [2.5, 97.5])
                        cells.append((rel(np.arange(len(caps))), *ci))
                        out.setdefault(sub, {}).setdefault(f"{ylo}-{yhi}", {}).setdefault(f"{lo}-{hi}", {})[
                            f"{'gaga' if arm == 'a' else 'light'}_{met}"] = [float(x) for x in cells[-1]]
                fmt = lambda c: f"{c[0]:+6.1f} [{c[1]:+5.1f},{c[2]:+5.1f}]"
                print(f"{lo:>3}-{hi:<4} {len(sel):>5} {len(caps):>4}   {fmt(cells[0]):>24} {fmt(cells[2]):>24} "
                      f"{cells[1][0]:>+16.1f} {cells[3][0]:>+17.1f}")
    (HERE / "refresh_fade_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
