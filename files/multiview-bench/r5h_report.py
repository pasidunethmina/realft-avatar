"""r5h (checkerboard blocked in training) against the rule in FINAL_PROTOCOL.md, 20 Dec 2026 addendum. 6 held-out tuning people."""
import json, cv2, numpy as np
from pathlib import Path
L=lambda p:{(r['capture'],r['cam'],r['frame']):r for r in json.load(open(p))['frames']}
B=((0,10),(10,25),(25,40),(40,55),(55,70),(70,95)); rng=np.random.default_rng(0)
def cmp(t,F,a,G,b):
    keys=[k for k in F if a in F[k] and k in G and b in G[k]]; caps=sorted({k[0] for k in keys}); print(f'== {t}  ({len(keys)} frames, {len(caps)} people)'); tot={}
    for m in ('dists','lpips'):
        row=[]
        for lo,hi in B+((0,95),):
            S=lambda D,x:np.array([np.sum([D[k][x][m] for k in keys if k[0]==c and lo<=abs(D[k]['yaw'])<hi]) for c in caps]); X,Y=S(F,a),S(G,b); X,Y=X[Y>0],Y[Y>0]
            d=[100*(X[i].sum()/Y[i].sum()-1) for i in (rng.choice(len(X),len(X)) for _ in range(3000))]; l,h=np.percentile(d,[2.5,97.5])
            row.append(f"{100*(X.sum()/Y.sum()-1):+.1f}[{l:+.1f},{h:+.1f}]{'' if l*h>0 else 'ns'}")
        tot[m]=100*(X.sum()/Y.sum()-1); print(m,'  '.join(row),f'better {int((X<Y).sum())}/{len(X)}')
    return tot
raw,fil,old,oldf=L('scores_r5h.json'),L('scores_r5h_nogrid.json'),L('scores_r4h_photo.json'),L('scores_nogrid_tune.json'); g='gagavatar'; n='ours_r5h'
assert len(raw)==len(old)==len(fil)==len(oldf),(len(raw),len(old),len(fil),len(oldf))
s=cmp('r5h: filtered vs as rendered',fil,n,raw,n); q=cmp('r5h as rendered vs r3h filtered  (RULE b)',raw,n,oldf,'ours_r3h')
cmp('r5h vs r3h, both filtered',fil,n,oldf,'ours_r3h'); cmp('r5h vs gagavatar, both as rendered',raw,n,old,g); cmp('r3h filtered vs gagavatar filtered',oldf,'ours_r3h',oldf,g); cmp('r5h vs semface, both as rendered',raw,n,old,'semface')
f=np.abs(np.fft.fftfreq(512)); fm=np.maximum(f[:,None],f[None]); E=[.2,.3,.38,.42,.47,.5001]; arms=(g,'semface','ours_r3h',n); acc={a:np.zeros(len(E)-1) for a in arms}
for b in sorted((Path.home()/'ava256/bench_calib/p0').iterdir()):
    for c in list(json.loads((b/'meta.json').read_text())['cameras'])[::2]:
        fr={}
        for a in arms: v=cv2.VideoCapture(str(b/'renders'/c/f'{a}.avi')); v.set(1,10); fr[a]=v.read()[1]
        if any(x is None for x in fr.values()): continue
        k=cv2.GaussianBlur(cv2.erode((fr[g].max(2)>12).astype(np.uint8),np.ones((21,21))).astype(np.float32),(0,0),4)
        for a in arms: y=cv2.cvtColor(fr[a],cv2.COLOR_BGR2GRAY).astype(np.float32); P=np.abs(np.fft.fft2((y-y[k>.5].mean())*k))**2; acc[a]+=[P[(fm>=l)&(fm<h)].sum() for l,h in zip(E,E[1:])]
R={a:np.sqrt(acc[a]/acc[g]) for a in arms}; print('amplitude / GAGAvatar, bands',E); [print(f'  {a:10s}',R[a].round(2)) for a in arms]
A=abs(s['dists'])<=0.3 and R[n][-1]<=1.2; Q=q['dists']<=1 and q['lpips']<=1
print(f"\nRULE a (pattern gone): {'PASS' if A else 'FAIL'}  filter changes DISTS {s['dists']:+.2f}%, finest amplitude {R[n][-1]:.2f}x\nRULE b (no real cost): {'PASS' if Q else 'FAIL'}  {q['dists']:+.2f}% / {q['lpips']:+.2f}%")
