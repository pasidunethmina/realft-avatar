"""Cross-reenactment benches (23 Dec 2026): speaker A's enrolment photo driven by speaker B's video.

Pairs: the 20 HDTF test speakers sorted by name, A = speaker k, B = speaker k+1 (cyclic), so every speaker
is a source once and a driver once. 100 driving frames spread evenly over B's clip (as std_score.py).
No real frame of A exists for B's motion, so only CSIM (vs A's photo) and AED/APD (vs B's real frame) are scored
(cross_score.py), as in the GAGAvatar / GPAvatar / Portrait4D-v2 tables.

    <out>/<A>__<B>/ref.png, track.pt, meta.json   copied from A's bench
    <out>/<A>__<B>/drive.npz                      B's driving signal, the 100 frames only
    <out>/<A>__<B>/cross.json                     {"source": A, "driver": B, "driver_frames": [...]}
"""
import json, shutil, sys
from pathlib import Path
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
spk = sorted(p.name for p in src.iterdir() if (p / "drive.npz").is_file())
for k, a in enumerate(spk):
    b = spk[(k + 1) % len(spk)]
    d = out / f"{a}__{b}"; d.mkdir(parents=True, exist_ok=True)
    for f in ("ref.png", "track.pt", "meta.json"):
        shutil.copy(src / a / f, d / f)
    z = dict(np.load(src / b / "drive.npz"))
    n = len(z["pose"])
    idx = sorted({int(round(x)) for x in np.linspace(1, n - 1, 100)})
    sub = {k2: (v[idx] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v) for k2, v in z.items()}
    np.savez_compressed(d / "drive.npz", **sub)
    (d / "cross.json").write_text(json.dumps({"source": a, "driver": b, "driver_frames": idx}))
    print(d.name, len(idx))
