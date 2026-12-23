"""Alternating-pixel (checkerboard) amplitude on smooth skin, grey levels, per render arm. pattern.py <arm,arm> <bench dir>...  First arm = reference."""
import sys,json,cv2,numpy as np
from pathlib import Path
arms=sys.argv[1].split(','); y,x=np.indices((512,512)); pat=(-1.)**(x+y); lp=lambda g:cv2.GaussianBlur(g,(0,0),1.5)
f=np.abs(np.fft.fftfreq(512)); hi=np.maximum(f[:,None],f[None])>.42; out={a:[] for a in arms}; fine={a:[] for a in arms}
for b in map(Path,sys.argv[2:]):
    for c in sorted(json.loads((b/'meta.json').read_text())['cameras']):
        caps={a:cv2.VideoCapture(str(b/'renders'/c/f'{a}.avi')) for a in arms}; n=int(caps[arms[0]].get(7)); want=set(range(10,n,max(30,n//6))); i=0
        while i<=max(want):
            fr={a:v.read()[1] for a,v in caps.items()}
            if any(q is None for q in fr.values()): sys.exit(f'missing render: {b} {c} {i} {[a for a in arms if fr[a] is None]}')
            if i in want:
                G={a:cv2.cvtColor(q,cv2.COLOR_BGR2GRAY).astype(np.float32) for a,q in fr.items()}; g=G[arms[0]]
                k=cv2.erode((g>12).astype(np.uint8),np.ones((21,21)))>0; t=np.sqrt(lp((g-lp(g))**2))
                if k.sum()>2000:
                    s=k&(t<np.median(t[k]))
                    for a in arms: h=np.fft.ifft2(np.fft.fft2(G[a])*hi).real; out[a].append(np.abs(lp((h*pat).astype(np.float32)))[s].mean()); fine[a].append(h[s].std())
            i+=1
r=np.mean(out[arms[0]])
for a in arms: m=np.mean(out[a]); print(f'{a:13s} pattern {m:.3f} = {m/r:.2f}x {arms[0]} | all finest detail {np.mean(fine[a])/np.mean(fine[arms[0]]):.2f}x | n={len(out[a])}')
