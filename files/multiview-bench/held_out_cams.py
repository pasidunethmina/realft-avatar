"""Stricter check: drop every scored frame whose camera also supplied a refresh photo.
python held_out_cams.py <scores.json> <out.json> <fused log.json> [more logs]"""
import json, sys
used = {}
for p in sys.argv[3:]:
    for k, v in json.load(open(p))["people"].items():
        used[k] = {r["cam"] for r in v["refreshes"]}
s = json.load(open(sys.argv[1])); n = len(s["frames"])
missing = {f["capture"].split("--")[-1] for f in s["frames"]} - set(used)
if missing: sys.exit(f"no fused log for {missing}")
s["frames"] = [f for f in s["frames"] if f["cam"] not in used[f["capture"].split("--")[-1]]]
s.pop("bands", None)   # stale: computed over all frames
json.dump(s, open(sys.argv[2], "w")); print(f"kept {len(s['frames'])} of {n}")
