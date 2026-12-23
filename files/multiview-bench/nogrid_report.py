import json, numpy as np
L=lambda p:{(r['capture'],r['cam'],r['frame']):r for r in json.load(open(p))['frames']}
B=((0,10),(10,25),(25,40),(40,55),(55,70),(70,95)); rng=np.random.default_rng(0)
def cmp(t,F,a,G,b):
    keys=[k for k in F if a in F[k] and k in G and b in G[k]]; caps=sorted({k[0] for k in keys}); print(f'== {t}  ({len(keys)} frames, {len(caps)} people)')
    for m in ('dists','lpips'):
        row=[]
        for lo,hi in B+((0,95),):
            S=lambda D,x:np.array([np.sum([D[k][x][m] for k in keys if k[0]==c and lo<=abs(D[k]['yaw'])<hi]) for c in caps]); X,Y=S(F,a),S(G,b); X,Y=X[Y>0],Y[Y>0]
            d=[100*(X[i].sum()/Y[i].sum()-1) for i in (rng.choice(len(X),len(X)) for _ in range(3000))]; l,h=np.percentile(d,[2.5,97.5])
            row.append(f"{100*(X.sum()/Y.sum()-1):+.1f}[{l:+.1f},{h:+.1f}]{'' if l*h>0 else 'ns'}")
        print(m,'  '.join(row),f'better {int((X<Y).sum())}/{len(X)}')
R,N=L('scores_r4h_photo.json'),L('scores_nogrid_tune.json'); g='gagavatar'
print('### 6 held-out people, photo calibration')
for a in (g,'ours_r3h','ours_r4h'): cmp(f'{a}: filtered vs raw',N,a,R,a)
for a in ('ours_r3h','ours_r4h'): cmp(f'{a} vs gagavatar, both filtered',N,a,N,g); cmp(f'{a} filtered vs gagavatar raw',N,a,R,g)
cmp('r4h vs r3h, both filtered',N,'ours_r4h',N,'ours_r3h')
print('### 12 final people, constants: ours +3, gagavatar +6')
R3,R6,N3,N6=L('scores_tiltfinal_3.json'),L('scores_tiltfinal_6.json'),L('scores_nogrid_final3.json'),L('scores_nogrid_final6.json'); o='ours_realft3'
cmp('raw, as reported',R3,o,R6,g); cmp('both filtered',N3,o,N6,g); cmp('ours filtered vs gagavatar raw',N3,o,R6,g)
