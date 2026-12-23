"""Detail energy (Laplacian-band std) in the head of each render over the real frame's, and real training supervision per yaw band. Diagnosis only."""
import json, cv2, numpy as np
from pathlib import Path
A=Path.home()/"ava256"; arms=("gagavatar","ours_r3h","ours_r4h"); B=((0,25),(25,55),(55,95)); out={b:{a:[] for a in arms} for b in B}; G={b:{a:[] for a in arms} for b in B}
hp=lambda g:g-cv2.GaussianBlur(g,(0,0),1.5)
def grid(h,m):                      # share of detail energy in the top eighth of frequencies (the old r1/r2 grid defect)
    P=np.abs(np.fft.fftshift(np.fft.fft2(h*m)))**2; y,x=np.indices(P.shape)-256; return P[np.maximum(abs(x),abs(y))>224].sum()/P.sum()
for b in sorted((A/"bench_calib/p0").iterdir()):
    meta=json.loads((b/"meta.json").read_text()); geo=np.load(b/"align.npz"); n=len(meta["frames"])
    for c,m in meta["cameras"].items():
        band=next((k for k in B if k[0]<=abs(m["yaw"])<k[1]),None)
        if band is None: continue
        cap={a:cv2.VideoCapture(str(b/"renders"/c/f"{a}.avi")) for a in arms}; fr={a:[cap[a].read()[1] for _ in range(n)] for a in arms}
        for i in range(0,n,8):
            M=geo[c][i]
            if not np.isfinite(M).all(): continue
            w=lambda p,f:cv2.warpAffine(cv2.imread(str(b/f"targets/{c}/{p}"),f),M,(512,512),flags=cv2.INTER_AREA)
            k=cv2.erode((w(f"{i:04d}_mask.png",0)>127).astype(np.uint8),np.ones((15,15)))
            if k.sum()<2000: continue
            R=hp(w(f"{i:04d}.png",0).astype(np.float32)); k&=cv2.erode((fr["gagavatar"][i].max(2)>12).astype(np.uint8),np.ones((15,15)))
            for a in arms:
                H=hp(cv2.cvtColor(fr[a][i],cv2.COLOR_BGR2GRAY).astype(np.float32)); out[band][a].append(H[k>0].std()/R[k>0].std()); G[band][a].append(grid(H,k))
for b in B: print(b,{a:(round(float(np.mean(out[b][a])),3),f"{np.mean(G[b][a]):.2e}") for a in arms},len(out[b]["gagavatar"]))
H={"BPM833","BUS250","CMZ386","CVR434","CYQ521","DAT749","AJR151","BLY735"}
for d in ("realft","realft_calib"):
    t={b:[0,0,[]] for b in B}
    for p in (A/d).glob("*/samples.json"):
        if p.parent.name in H: continue
        for s in json.loads(p.read_text())["samples"]:
            b=next(k for k in B if abs(s["yaw"])<k[1]); t[b][0]+=1
            if s["ecc"] is not None: t[b][1]+=1; t[b][2].append(s["ecc"])
    print(d,{b:(v[0],v[1],round(float(np.mean(v[2])),3)) for b,v in t.items()})
