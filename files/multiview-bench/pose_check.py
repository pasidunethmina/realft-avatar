"""Head tilt and turn left over after alignment, real frame vs each render, by MediaPipe on both (diagnosis only).
Pose per image: solvePnP of 12 rigid landmarks (mean over all images of the canonical ratio cancels in the difference)."""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.tracker.mediapipe_tracker import MediaPipeTracker
arms = sys.argv[1].split(","); benches = [Path(p) for p in sys.argv[2:]]
tr = MediaPipeTracker(mode="image", smoothing=False); t = 0
RIGID = [33,133,362,263,168,6,197,1,2,98,327,10]
def lm(im):
    global t; t += 40
    g = np.ascontiguousarray(np.uint8(255*(im/255.)**.5)); r = tr.process(g, t)
    return None if r.landmarks is None else r.landmarks[:, :3]*512
def ang(L):                              # pitch from nose vs eyes in depth: axis through forehead(10)-nose base(2), MediaPipe 3D
    up = L[10]-L[2]; pitch = np.degrees(np.arctan2(up[2], -up[1]))
    e = L[263]-L[33]; yaw = np.degrees(np.arctan2(e[2], e[0]))
    gap = np.linalg.norm(L[13]-L[14])/np.linalg.norm(L[263]-L[33])
    return pitch, yaw, gap
out = {a: [] for a in arms}
for b in benches:
    meta = json.loads((b/"meta.json").read_text()); geo = np.load(b/"align.npz"); per = {a: [] for a in arms}
    for c, m in meta["cameras"].items():
        if abs(m["yaw"]) > 30: continue
        caps = {}
        for a in arms:
            v = cv2.VideoCapture(str(b/"renders"/c/f"{a}.avi")); caps[a] = [v.read()[1] for _ in range(len(meta["frames"]))]
        for i in range(0, len(meta["frames"]), 4):
            G = geo[c][i]
            if not np.isfinite(G).all(): continue
            R = lm(cv2.cvtColor(cv2.warpAffine(cv2.imread(str(b/f"targets/{c}/{i:04d}.png")), G, (512,512), flags=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            if R is None: continue
            r = ang(R)
            for a in arms:
                L = lm(cv2.cvtColor(caps[a][i], cv2.COLOR_BGR2RGB))
                if L is not None: per[a].append(np.subtract(ang(L), r))
    for a in arms: out[a].append(np.array(per[a]))
    print(b.name, {a: [round(float(x),2) for x in np.mean(per[a],0)]+[len(per[a])] for a in arms}, flush=True)
for a in arms:
    M = np.array([x.mean(0) for x in out[a]]); A = np.array([np.abs(x).mean(0) for x in out[a]])
    print(f"{a}: signed pitch {M[:,0].mean():+.1f} yaw {M[:,1].mean():+.1f} gap {M[:,2].mean():+.3f} | abs pitch {A[:,0].mean():.1f} yaw {A[:,1].mean():.1f} gap {A[:,2].mean():.3f}")
