"""Visual check: real (aligned), GAGAvatar, ours one photo, LAM. Usage: lam_sheet.py <bench> <lam arm> <out.jpg> [frame]"""
import sys, json, cv2, numpy as np
from pathlib import Path
b, arm, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; i = int(sys.argv[4]) if len(sys.argv) > 4 else 10
meta = json.loads((b/"meta.json").read_text()); geo = np.load(b/"align.npz")
def fr(p):
    c = cv2.VideoCapture(str(p)); c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = c.read(); return f if ok else np.zeros((512,512,3),np.uint8)
cams = sorted(meta["cameras"], key=lambda c: meta["cameras"][c]["yaw"])
want = [-80, -50, -20, 0, 30, 60, 85]
pick = [min(cams, key=lambda c: abs(meta["cameras"][c]["yaw"]-w)) for w in want]
rows = []
for c in pick:
    d = b/"renders"/c
    real = cv2.warpAffine(cv2.imread(str(b/f"targets/{c}/{i:04d}.png")), geo[c][i], (512,512), flags=cv2.INTER_AREA)
    ims = [real] + [fr(d/f"{a}.avi") for a in ("gagavatar","ours_realft3",arm)]
    L = (np.load(d/"drive.npz")["face_landmarks"][i,[0,2,4,6,8,12]]+1)*256
    for im in ims:
        for x,y in L: cv2.drawMarker(im,(int(x),int(y)),(0,255,0),cv2.MARKER_CROSS,8,1)
    rows.append(np.vstack(ims))
cv2.imwrite(out, cv2.resize(np.hstack(rows), None, fx=.55, fy=.55, interpolation=cv2.INTER_AREA))
print([round(meta["cameras"][c]["yaw"]) for c in pick])
