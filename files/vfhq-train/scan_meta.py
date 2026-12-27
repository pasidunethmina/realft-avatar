"""Summarise VFHQ's meta_info: one row per clip (video id, person, clip, frames, resolution, face size)."""
import json, re, sys
from pathlib import Path
import numpy as np
meta, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(meta.glob("*.txt")):
    m = re.match(r"Clip\+(.+)\+P(\d+)\+C(\d+)\+F(\d+)-(\d+)\.txt$", f.name)
    if not m:
        continue
    vid, P, C, a, b = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
    lines = f.read_text().splitlines()
    hdr = {}
    for ln in lines[:4]:
        k, _, v = ln.partition(":")
        hdr[k.strip()] = v.strip()
    fr = [ln.split() for ln in lines if re.match(r"^\d{8} ", ln)]
    keep = [x for x in fr if x[1] != "DELETE"]
    if not keep:
        continue
    box = np.array([[float(v) for v in x[2:6]] for x in keep])
    rows.append(dict(clip=f.stem, vid=vid, P=P, C=C, f0=a, f1=b, H=int(float(hdr.get("H", 0))), W=int(float(hdr.get("W", 0))),
                     fps=float(hdr.get("FPS", 0)), n=len(fr), n_keep=len(keep), face_h=float(np.median(box[:, 3])),
                     cx=float(np.median(box[:, 0] + box[:, 2] / 2)), cy=float(np.median(box[:, 1] + box[:, 3] / 2)),
                     move=float(np.ptp(box[:, 0] + box[:, 2] / 2) / max(np.median(box[:, 3]), 1))))
out.write_text(json.dumps(rows))
H = np.array([r["H"] for r in rows]); n = np.array([r["n"] for r in rows]); fh = np.array([r["face_h"] for r in rows])
print(f"{len(rows)} clips from {len({r['vid'] for r in rows})} videos")
print("height:", {h: int((H == h).sum()) for h in sorted(set(H)) if (H == h).sum() > 50})
print(f"frames per clip: median {np.median(n):.0f}, p10 {np.percentile(n, 10):.0f}, p90 {np.percentile(n, 90):.0f}")
print(f"face height px: median {np.median(fh):.0f}, p10 {np.percentile(fh, 10):.0f}, p90 {np.percentile(fh, 90):.0f}")
