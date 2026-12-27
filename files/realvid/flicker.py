"""Frame-to-frame change split by spatial frequency, on the face-aligned crops of tools/fvd_score.py (26 Dec 2026).
  lf  = mean |LP(x_t) - LP(x_t-1)|          coarse change (head and mouth motion)
  hf  = mean |HP(x_t) - HP(x_t-1)|          fine-detail change (texture that moves with the face, or flicker)
  acc = mean |x_t+1 - 2 x_t + x_t-1|        acceleration: high for jitter that reverses every frame
LP = Gaussian blur sigma 2 px, HP = x - LP. A refiner that re-invents texture differently each frame has hf/lf above real.
    python -I files/realvid/flicker.py <bench> gagavatar,ours_r10,...
"""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools")]
import fvd_score as F  # noqa: E402
B, arms = Path(sys.argv[1]), sys.argv[2].split(",")
n = int(cv2.VideoCapture(str(B / "clip.mp4")).get(7)); want = set(range(1, n))
v = {"real": F.crops(B / "clip.mp4", want), **{a: F.crops(B / "renders/v" / f"{a}.avi", want) for a in arms}}
ok = [i for i in range(2, n - 1) if all(all(j in x for j in (i - 1, i, i + 1)) for x in v.values())]
print(f"{B.name}: {len(ok)} frame triples")
for k, x in v.items():
    f = {i: x[i].astype(np.float32) for i in set(ok) | {i - 1 for i in ok} | {i + 1 for i in ok}}
    lp = {i: cv2.GaussianBlur(a, (0, 0), 2) for i, a in f.items()}
    lf = np.mean([np.abs(lp[i] - lp[i - 1]).mean() for i in ok])
    hf = np.mean([np.abs((f[i] - lp[i]) - (f[i - 1] - lp[i - 1])).mean() for i in ok])
    acc = np.mean([np.abs(f[i + 1] - 2 * f[i] + f[i - 1]).mean() for i in ok])
    hfe = np.mean([np.abs(f[i] - lp[i]).mean() for i in ok])
    print(f"  {k:<13} lf {lf:.3f}  hf {hf:.3f}  hf/lf {hf / lf:.2f}  acc {acc:.3f}  detail level {hfe:.2f}  hf change / detail {hf / hfe:.3f}")
