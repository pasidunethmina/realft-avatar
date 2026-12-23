"""r4h (calibrated training drives) vs r3h (old drives), both without the 6 tuning people; rule in FINAL_PROTOCOL.md. 512 px, paired over people."""
import json, numpy as np
P=json.load(open('scores_r4h_photo.json'))['frames']; T=json.load(open('scores_r4h_tilt0.json'))['frames']; O=json.load(open('scores_calib_p0.json'))['frames']
B=((0,10),(10,25),(25,40),(40,55),(55,70),(70,95)); rng=np.random.default_rng(0); caps=sorted({r['capture'] for r in P})
print('frames',len(P),len(T),len(O),'people',len(caps),'same baseline:',max(abs(a['gagavatar']['dists']-b['gagavatar']['dists']) for a,b in zip(P,O)))
def s(F,a,m,lo,hi): return np.array([np.sum([r[a][m] for r in F if r['capture']==c and lo<=abs(r['yaw'])<hi]) for c in caps])
def cmp(t,F,a,G,b):
    print('==',t)
    for m in ('dists','lpips'):
        row=[]
        for lo,hi in B+((0,95),):
            X,Y=s(F,a,m,lo,hi),s(G,b,m,lo,hi); d=[100*(X[i].sum()/Y[i].sum()-1) for i in (rng.choice(len(X),len(X)) for _ in range(4000))]; l,h=np.percentile(d,[2.5,97.5])
            row.append(f"{100*(X.sum()/Y.sum()-1):+.1f}[{l:+.1f},{h:+.1f}]{'' if l*h>0 else 'ns'}")
        print(m,'  '.join(row),f'better {int((X<Y).sum())}/{len(X)}  per person {(100*(X/Y-1)).round(1)}')
def bm(F,a,m): return np.mean([np.mean([r[a][m] for r in F if lo<=abs(r['yaw'])<hi]) for lo,hi in B])
for n,F,a in (('r3h photo',P,'ours_r3h'),('r4h photo',P,'ours_r4h'),('r3h uncorrected',T,'ours_r3h'),('gagavatar photo',P,'gagavatar'),('gagavatar uncorrected',T,'gagavatar'),('semface photo',P,'semface'),('r3 photo (TRAINED on these)',O,'ours_realft3')): print(f"{n:30s} six-band mean {bm(F,a,'dists'):.4f} / {bm(F,a,'lpips'):.4f}")
cmp('RULE: r4h vs r3h, photo',P,'ours_r4h',P,'ours_r3h'); cmp('r4h photo vs r3h uncorrected (own conditions)',P,'ours_r4h',T,'ours_r3h')
cmp('r3h photo vs r3h uncorrected',P,'ours_r3h',T,'ours_r3h')
for a in ('ours_r4h','ours_r3h'): cmp(f'{a} vs gagavatar, photo',P,a,P,'gagavatar'); cmp(f'{a} vs semface, photo',P,a,P,'semface')
cmp('r3h vs gagavatar, uncorrected',T,'ours_r3h',T,'gagavatar')
