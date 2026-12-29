"""Scoreboard: every model against GAGAvatar on the REALISTIC test sets, one verdict per score.

The project's target (CLAUDE.md, 25-26 Dec 2026): beat GAGAvatar on realistic video (phone / webcam / interview
footage), on appearance AND motion, single-frame AND video scores, while staying at least 2.7x faster (P95, RTX 4050). This script reads
the score files the benchmark scripts already write and judges each score:

    WIN   the 95% CI of the % difference vs GAGAvatar lies wholly on the better side
    LOSS  it lies wholly on the worse side
    ~     the CI crosses 0 (not shown either way)

It never re-scores anything and never picks a model: it only reads. Test sets are already-used data, so a WIN here is a
development result; a clean claim needs new clips.

    python3 tools/scoreboard.py                 # all models found
    python3 tools/scoreboard.py --models ours_r10,ours_r11 --md files/SCOREBOARD.md
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "files"
HIGHER = {"psnr", "ssim", "csim", "x-csim"}          # higher is better; every other score: lower is better
ORDER = ["face DISTS", "face LPIPS", "psnr", "ssim", "lpips", "csim", "aed", "apd", "akd",
         "x-csim", "x-aed", "x-apd", "FID", "FVD"]
SETS = {
    "HDTF (20 speakers)": dict(face="hdtf-bench/scores_hdtf_test*.json", std="hdtf-bench/std_hdtf_test*.json",
                               cross="hdtf-bench/cross_hdtf_test*.json", video="hdtf-bench/fvd*_hdtf_test*.json"),
    "VFHQ (49 clips)": dict(face="vfhq-bench/scores_vfhq*.json", std="vfhq-bench/std_vfhq*.json",
                            cross="vfhq-bench/cross_vfhq*.json", video="vfhq-bench/fvd*_vfhq*.json"),
    "phone clip test1": dict(facetxt="realvid/test1_videocheck*.txt", std="realvid/std_test1*.json",
                             video="realvid/fvd*_test1*.json"),
}


def files(pat):
    return sorted(ROOT.glob(pat), key=lambda p: p.stat().st_mtime)          # newest last: newest wins


def collect(spec):
    """{arm: {score: [pct, lo, hi]}} for one test set."""
    out = {}
    put = lambda arm, k, c: out.setdefault(arm, {}).__setitem__(k, [float(x) for x in c])   # noqa: E731
    for f in files(spec.get("face", "-")):
        band = json.loads(f.read_text())["bands"].get("0-90", {})
        for arm, r in band.items():
            if isinstance(r, dict):
                put(arm, "face DISTS", r["dists"])
                put(arm, "face LPIPS", r["lpips"])
    for f in files(spec.get("facetxt", "-")):
        txt = f.read_text()
        m = re.search(r"\|yaw\|\s+0-90.*?\n((?:\s+\S+\s+[-+].*\n?)+)", txt)
        if not m:
            continue
        for line in m.group(1).splitlines():
            g = re.match(r"\s+(\S+)\s+([-+\d.]+)\s*\[\s*([-+\d.]+),\s*([-+\d.]+)\]\s*/\s*([-+\d.]+)\s*\[\s*([-+\d.]+),\s*([-+\d.]+)\]", line)
            if g:
                v = [float(x) for x in g.groups()[1:]]
                put(g.group(1), "face DISTS", v[:3])
                put(g.group(1), "face LPIPS", v[3:])
    for key, pre in (("std", ""), ("cross", "x-")):
        for f in files(spec.get(key, "-")):
            for arm, ms in json.loads(f.read_text()).get("vs_base", {}).items():
                for m, c in ms.items():
                    put(arm, pre + m, c)
    for f in files(spec.get("video", "-")):
        d = json.loads(f.read_text())
        secs = {"FVD": d["fvd"], "FID": d.get("fid")} if "fvd" in d and isinstance(d["fvd"], dict) else {"FVD": d}
        for name, sec in secs.items():
            for arm, r in ((sec or {}).get("arms") or {}).items():
                if "pct_vs_base" in r:
                    put(arm, name, [r["pct_vs_base"], *r["pct_ci"]])
    return out


def verdict(score, c):
    pct, lo, hi = c
    if lo <= 0 <= hi:
        return "~"
    better = (lo > 0) if score in HIGHER else (hi < 0)
    return "WIN" if better else "LOSS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="comma list (default: every ours_* found)")
    ap.add_argument("--md", type=Path, help="also write the board as markdown here")
    a = ap.parse_args()
    data = {s: collect(spec) for s, spec in SETS.items()}
    found = sorted({arm for d in data.values() for arm in d})
    models = a.models.split(",") if a.models else [m for m in found if m.startswith("ours")] + \
        [m for m in found if not m.startswith("ours")]
    lines = ["# Scoreboard vs GAGAvatar on realistic video", "",
             "% difference vs GAGAvatar (negative = lower score). WIN/LOSS = 95% CI wholly better/worse; ~ = not shown.",
             "Higher is better for PSNR, SSIM, CSIM; lower for everything else. x- = cross-reenactment. "
             "All sets are already used: development results, not a clean test.", ""]
    for m in models:
        tally = {"WIN": 0, "LOSS": 0, "~": 0}
        rows = []
        for score in ORDER:
            cells = []
            for s in SETS:
                c = data[s].get(m, {}).get(score)
                if c is None:
                    cells.append("")
                    continue
                v = verdict(score, c)
                tally[v] += 1
                cells.append(f"{c[0]:+.1f} {v}")
            if any(cells):
                rows.append(f"| {score} | " + " | ".join(cells) + " |")
        if not rows:
            continue
        losses = tally["LOSS"]
        n = sum(tally.values())
        full = n >= 30                     # a model scored on only part of the sets cannot meet the target
        goal = ("TARGET MET (no losses)" if losses == 0 and tally["WIN"] and full else
                f"not yet: {losses} loss(es)" + ("" if full else ", too few scores to judge"))
        lines += [f"## {m}: {tally['WIN']} wins, {losses} losses, {tally['~']} level, {n} scores  ->  {goal}", "",
                  "| score | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)] + rows + [""]
    lines += ["Speed (RTX 4050 laptop, P95 per frame): GAGAvatar 37.5 ms, r10 10.3 ms (3.65x), r15 = r20a = r23a (final, same network) 13.1 ms (2.87x; 28 Dec, 300 frames interleaved). "
              "Rule: at least 2.7x GAGAvatar, i.e. P95 at most ~13.9 ms.", ""]
    text = "\n".join(lines)
    print(text)
    if a.md:
        a.md.write_text(text)


if __name__ == "__main__":
    main()
