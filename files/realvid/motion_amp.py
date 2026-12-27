"""Mouth / face motion amplitude: mean |crop_t - crop_(t-1)| on the face-aligned crops of tools/fvd_score.py, per arm and
for the real video. A refiner that flattens expression detail between frames scores below GAGAvatar here.
    python -I files/realvid/motion_amp.py <bench> gagavatar,ours_r10,...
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
ok = [i for i in range(2, n) if all(i in x and i - 1 in x for x in v.values())]
print(f"{B.name}: {len(ok)} frame pairs")
for k, x in v.items():
    d = np.array([np.abs(x[i].astype(np.float32) - x[i - 1].astype(np.float32)) for i in ok])
    print(f"  {k:<12} motion whole {d.mean():.3f}  mouth {d[:, 118:150, 66:126].mean():.3f}")
