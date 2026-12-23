"""Tuning people only: per-person photo calibration (p0, p2) vs the constant corrections, same frames, paired over people."""
import json, numpy as np
F={f'+{o}':json.load(open(f'scores_tilt_{o}.json'))['frames'] for o in (0,3,6,9)}
F.update({f'photo+{o}':json.load(open(f'scores_calib_p{o}.json'))['frames'] for o in (0,2)})
B=((0,10),(10,25),(25,40),(40,55),(55,70),(70,95)); rng=np.random.default_rng(0)
caps=sorted({r['capture'] for r in F['+0']}); print({k:len(v) for k,v in F.items()})
def s(o,a,met,lo,hi): return np.array([np.sum([r[a][met] for r in F[o] if r['capture']==c and lo<=abs(r['yaw'])<hi]) for c in caps])
def cmp(a,oa,b,ob):
    print(f'== {a} {oa} vs {b} {ob}')
    for met in ('dists','lpips'):
        row=[]
        for lo,hi in B+((0,95),):
            X,Y=s(oa,a,met,lo,hi),s(ob,b,met,lo,hi)
            d=[100*(X[i].sum()/Y[i].sum()-1) for i in (rng.choice(len(X),len(X)) for _ in range(2000))]; l,h=np.percentile(d,[2.5,97.5])
            row.append(f"{100*(X.sum()/Y.sum()-1):+.1f}[{l:+.1f},{h:+.1f}]{'' if l*h>0 else 'ns'}")
        print(met,'  '.join(row),f' better {int((X<Y).sum())}/{len(X)}')
print('band-mean DISTS/LPIPS')
for a in ('gagavatar','semface','ours_realft3'):
    print(a,{o:'/'.join(f"{np.mean([np.mean([r[a][m] for r in F[o] if lo<=abs(r['yaw'])<hi]) for lo,hi in B]):.4f}" for m in ('dists','lpips')) for o in F})
for a in ('gagavatar','semface','ours_realft3'):
    for o in ('+0','+3','+6','+9'): cmp(a,'photo+0',a,o)
for o in ('photo+0','+3'): cmp('ours_realft3',o,'gagavatar','photo+0')
cmp('ours_realft3','photo+0','semface','photo+0'); cmp('gagavatar','photo+2','gagavatar','photo+0')
