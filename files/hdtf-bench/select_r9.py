"""Addendum (d) checkpoint rule for r8 and r9 (addendum (e)): read log.jsonl, print the chosen step."""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
base = rows[0]["val"]
ok = [r for r in rows if all(r["val"][g]["dists_vs_gaga_pct"] <= base[g]["dists_vs_gaga_pct"] + 1.0 for g in ("group0", "group1"))]
for r in rows:
    v = r["val"]
    print(r["step"], "studio %+.1f" % v["group0"]["dists_vs_gaga_pct"], "hdtf %+.1f" % v["group1"]["dists_vs_gaga_pct"],
          "full %.4f (%+.1f%%)" % (v["full"]["lpips"], v["full"]["lpips_vs_gaga_pct"]), "ok" if r in ok else "")
best = min(ok, key=lambda r: r["val"]["full"]["lpips"])
print("CHOSEN", best["step"])
if best["step"] == 0:          # step 0 is r7f itself: nothing new to render or test, so the chain stops here
    sys.exit(3)
