"""Colour shift of each arm against GAGAvatar's render of the same frames (inner head, constant RGB gain per clip); writes gain-corrected copies to <dst>. tint.py <bench> <dst>"""
import sys,cv2,shutil,numpy as np
from pathlib import Path
src,dst=map(Path,sys.argv[1:3]); d=src/"renders/v"; (dst/"renders/v").mkdir(parents=True,exist_ok=True); shutil.copy(src/"drive.npz",dst)
def rd(p):
    c=cv2.VideoCapture(str(p)); o=[]
    while True:
        ok,x=c.read()
        if not ok: return np.stack(o)
        o.append(x)
G=rd(d/"gagavatar.avi"); I=range(0,len(G),20); K=[cv2.erode((G[i].max(2)>12).astype(np.uint8),np.ones((25,25)))>0 for i in I]
for k in K: k[330:]=False
halo=[cv2.dilate((G[i].max(2)>12).astype(np.uint8),np.ones((9,9)))==0 for i in I]
mean=lambda X:np.mean([X[i][k].mean(0) for i,k in zip(I,K)],0)
g=mean(G)
for p in sorted(d.glob("*.avi")):
    X=rd(p); m=mean(X); gain=g/m; h=np.mean([X[i][k].mean(0) for i,k in zip(I,halo)],0)
    print(f"{p.stem:13s} R,G,B vs GAGAvatar {(100*(m/g-1))[::-1].round(1)} %   glow outside the head (grey levels) {h[::-1].round(2)}")
    o=cv2.VideoWriter(str(dst/"renders/v"/p.name),cv2.VideoWriter_fourcc(*"FFV1"),25.0,(512,512))
    for x in X: o.write((x*gain).round().clip(0,255).astype(np.uint8))
    o.release()
