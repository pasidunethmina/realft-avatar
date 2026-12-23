"""Second final set (FINAL_PROTOCOL.md, 21 Dec 2026): both candidates vs GAGAvatar, as rendered (headline), filtered, filtered + GAGAvatar colour; vs SemFace; ablations."""
import json, numpy as np
L=lambda p:{(r['capture'],r['cam'],r['frame']):r for r in json.load(open(p))['frames']}
B=((0,10),(10,25),(25,40),(40,55),(55,70),(70,95)); rng=np.random.default_rng(0)
def cmp(t,F,a,G,b):
    keys=[k for k in F if a in F[k] and k in G and b in G[k]]; caps=sorted({k[0] for k in keys}); print(f'== {t}  ({len(keys)} frames, {len(caps)} people)'); res={}
    for m in ('dists','lpips'):
        row=[]
        for lo,hi in B+((0,95),):
            S=lambda D,x:np.array([np.sum([D[k][x][m] for k in keys if k[0]==c and lo<=abs(D[k]['yaw'])<hi]) for c in caps]); X,Y=S(F,a),S(G,b); X,Y=X[Y>0],Y[Y>0]
            d=[100*(X[i].sum()/Y[i].sum()-1) for i in (rng.choice(len(X),len(X)) for _ in range(5000))]; l,h=np.percentile(d,[2.5,97.5])
            v=100*(X.sum()/Y.sum()-1); res[(lo,hi,m)]=(v,l,h); row.append(f"{v:+.1f}[{l:+.1f},{h:+.1f}]{'' if l*h>0 else 'ns'}")
        print(f'{m:5s}','  '.join(row),f'better {int((X<Y).sum())}/{len(X)}')
    win=[f'{lo}-{hi}' for lo,hi in B if all(res[(lo,hi,m)][2]<0 for m in ('dists','lpips'))]; print('   bands won on both metrics:',win or 'none'); return res
raw,ng,nt=L('scores_final2.json'),L('scores_final2_nogrid.json'),L('scores_final2_notint.json'); g='gagavatar'
print('bands',B,'+ all; % vs second arm, [95% CI over people], ns = CI includes 0\n')
for a in ('ours_r6a','ours_realft3'):
    print(f'######## {a}'); cmp(f'{a} vs GAGAvatar, AS RENDERED (HEADLINE)',raw,a,raw,g); cmp(f'{a} vs GAGAvatar, both filtered',ng,a,ng,g)
    cmp(f'{a} vs GAGAvatar, filtered + GAGAvatar colour',nt,a,ng,g); cmp(f'{a} vs SemFace, as rendered',raw,a,raw,'semface'); print()
print('######## comparisons between ours (not the claim)'); cmp('r6a vs r3, as rendered',raw,'ours_r6a',raw,'ours_realft3'); cmp('r6a vs r3, both filtered',ng,'ours_r6a',ng,'ours_realft3')
cmp('anchor ablation: r6a vs r6, as rendered',raw,'ours_r6a',raw,'ours_r6'); cmp('SemFace vs GAGAvatar, as rendered',raw,'semface',raw,g)
