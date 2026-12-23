"""Paired over people: arm X at its tilt vs arm Y at its tilt (different scores files, same frames)."""
import json, numpy as np
F={o:json.load(open(f'scores_tiltfinal_{o}.json' if o else 'scores_final_512.json'))['frames'] for o in (0,3,6,9)}
T={o:json.load(open(f'scores_tilt_{o}.json'))['frames'] for o in (0,3,6,9)}
B=((0,10),(10,25),(25,40),(40,55),(55,70),(70,95)); rng=np.random.default_rng(0)
sem=min(T,key=lambda o:np.mean([np.mean([r['semface']['dists'] for r in T[o] if lo<=abs(r['yaw'])<hi]) for lo,hi in B])); print('semface pick',sem,{o:len(f) for o,f in F.items()})
def cmp(a,oa,b,ob):
    print(f'== {a}+{oa} vs {b}+{ob}')
    for met in ('dists','lpips'):
        row=[]
        for lo,hi in B+((0,95),):
            g=lambda o,k:{c:np.sum([r[k][met] for r in F[o] if k in r and r['capture']==c and lo<=abs(r['yaw'])<hi]) for c in caps}
            x,y=g(oa,a),g(ob,b); n=[c for c in caps if y[c]>0]; X=np.array([x[c] for c in n]);Y=np.array([y[c] for c in n])
            d=[100*(X[i].sum()/Y[i].sum()-1) for i in (rng.choice(len(n),len(n)) for _ in range(2000))]; l,h=np.percentile(d,[2.5,97.5])
            row.append(f"{100*(X.sum()/Y.sum()-1):+.1f}[{l:+.1f},{h:+.1f}]{'' if l*h>0 else 'ns'}"+(f" better {int((X<Y).sum())}/{len(n)}" if hi-lo>90 else ''))
        print(met,'  '.join(row))
caps=sorted({r['capture'] for r in F[0]})
cmp('gagavatar',6,'gagavatar',0);cmp('gagavatar',9,'gagavatar',0)
for oa in (0,3):
    for ob in (6,9): cmp('ours_realft3',oa,'gagavatar',ob)
cmp('ours_realft3',3,'semface',sem)
L={ (r['capture'],r['cam'],r['frame']):r['lam'] for r in json.load(open('scores_lam_512.json'))['frames']}
for o in F:
    for r in F[o]: r['lam']=L[(r['capture'],r['cam'],r['frame'])]
cmp('lam',0,'gagavatar',6);cmp('lam',0,'ours_realft3',3)
