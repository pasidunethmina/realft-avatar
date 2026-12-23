"""Report the view-refresh fusion grid on the TUNING people (training people refiner r1 never saw).

Selection rule, fixed in blend_tune.sh before any result: lowest mean DISTS % vs ours_realft (no
refresh, same refiner) over the bands 10-25 .. 70-95, equal weight per band. LPIPS is reported
alongside and not used to pick. CIs are over the 6 tuning people (bootstrap), so they are wide.

    ~/lite-venv/bin/python -I files/multiview-bench/blend_tune_report.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BANDS = [(0, 10), (10, 25), (25, 40), (40, 55), (55, 70), (70, 95)]
PICK = BANDS[1:]


def rel(rows, arm, base, met, caps, rng):
    per = {c: [r for r in rows if r["capture"] == c and arm in r] for c in caps}
    per = {c: v for c, v in per.items() if v}
    n = list(per)
    a = np.array([sum(r[arm][met] for r in per[c]) for c in n])
    b = np.array([sum(r[base][met] for r in per[c]) for c in n])
    f = lambda i: 100 * (a[i].sum() / b[i].sum() - 1)
    ci = np.percentile([f(rng.choice(len(n), len(n))) for _ in range(2000)], [2.5, 97.5])
    return f(np.arange(len(n))), ci


def main():
    d = json.loads((HERE / "scores_blend_tune.json").read_text())["frames"]
    rows = [r for r in d if "gagavatar" in r and "ours_realft" in r]
    caps = sorted({r["capture"] for r in rows})
    arms = sorted({k for r in rows for k in r if k.startswith("fz_")})
    rng = np.random.default_rng(0)
    out, score = {}, {}
    print(f"{len(rows)} frames, {len(caps)} tuning people")
    print("% vs ours_realft (same refiner, no refresh), DISTS / LPIPS; [95% CI over people] for DISTS")
    for arm in arms:
        cells, picks = [], []
        for lo, hi in BANDS:
            sel = [r for r in rows if lo <= abs(r["yaw"]) < hi]
            dd, ci = rel(sel, arm, "ours_realft", "dists", caps, rng)
            ll, _ = rel(sel, arm, "ours_realft", "lpips", caps, rng)
            out.setdefault(arm, {})[f"{lo}-{hi}"] = {"dists": [dd, *map(float, ci)], "lpips": ll}
            cells.append(f"{dd:+5.1f} [{ci[0]:+5.1f},{ci[1]:+5.1f}] / {ll:+5.1f}")
            if (lo, hi) in PICK:
                picks.append(dd)
        score[arm] = float(np.mean(picks))
        print(f"{arm:<12} mean(10-95) {score[arm]:+5.1f} | " + " | ".join(cells))
    best = min(score, key=score.get)
    print(f"\nPICKED by the fixed rule: {best} (mean DISTS {score[best]:+.1f}% vs no refresh, 10-95)")
    (HERE / "blend_tune_report.json").write_text(json.dumps({"bands": out, "score": score, "picked": best}, indent=1))


if __name__ == "__main__":
    main()
