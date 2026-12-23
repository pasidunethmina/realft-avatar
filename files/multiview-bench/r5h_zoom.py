import json,cv2,numpy as np,sys
from pathlib import Path
S=sys.argv[1]; A=Path.home()/"ava256"; arms=("gagavatar","semface","ours_r3h","ours_r5h")
y,x=np.indices((512,512)); pat={"checker":(-1.)**(x+y),"vert":(-1.)**x,"horiz":(-1.)**y}
amp={a:{p:[] for p in pat} for a in arms}; skin={a:[] for a in arms}; edge={a:[] for a in arms}
lp=lambda g:cv2.GaussianBlur(g,(0,0),1.5)
f=np.abs(np.fft.fftfreq(512)); hi=(np.maximum(f[:,None],f[None])>.42)
rows=[]
for b in sorted((A/"bench_calib/p0").iterdir()):
    cams=json.loads((b/"meta.json").read_text())["cameras"]
    for j,(c,m) in enumerate(sorted(cams.items(),key=lambda t:abs(t[1]["yaw"]))):
        if j%2: continue
        fr={}
        for a in arms: v=cv2.VideoCapture(str(b/"renders"/c/f"{a}.avi")); v.set(1,10); fr[a]=v.read()[1]
        if any(q is None for q in fr.values()): continue
        g0=cv2.cvtColor(fr["gagavatar"],cv2.COLOR_BGR2GRAY).astype(np.float32)
        k=cv2.erode((g0>12).astype(np.uint8),np.ones((21,21)))>0
        t=np.sqrt(lp((g0-lp(g0))**2)); med=np.median(t[k]); flat=k&(t<med); busy=k&(t>=med)
        for a in arms:
            g=cv2.cvtColor(fr[a],cv2.COLOR_BGR2GRAY).astype(np.float32); h=np.fft.ifft2(np.fft.fft2(g)*hi).real
            skin[a].append(h[flat].std()); edge[a].append(h[busy].std())
            for p in pat: amp[a][p].append(np.abs(lp((h*pat[p]).astype(np.float32)))[flat].mean())
        if j==0 and len(rows)<4:
            cy,cx=[int(v.mean()) for v in np.where(k)]; cy-=60
            rows.append(np.hstack([cv2.resize(np.clip((fr[a][cy:cy+80,cx-100:cx-20].astype(float)-128)*1.4+128,0,255).astype(np.uint8),(400,400),interpolation=cv2.INTER_NEAREST) for a in arms]))
for a in arms: print(f"{a:10s} finest detail, smooth skin {np.mean(skin[a]):.2f}  textured {np.mean(edge[a]):.2f} grey levels | coherent pattern on skin",{p:round(float(np.mean(v)),3) for p,v in amp[a].items()})
cv2.imwrite(f"{S}/zoom_r5h.png",np.vstack(rows))
