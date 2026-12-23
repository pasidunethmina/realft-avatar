import json,sys,numpy as np
d=json.load(open(sys.argv[1]));import os
BASE=os.environ.get("BASE","gagavatar")   # the arm every % is against
rows=[r for r in d['frames'] if BASE in r]
if len(sys.argv)>2 and sys.argv[2]=='accepted': rows=[r for r in rows if r.get('ecc') is not None]
print('frames',len(rows))
B=[(0,10),(10,25),(25,40),(40,55),(55,70),(70,95)]
import os
arms=os.environ.get("ARMS","sparse,ours_realft,fused_sparse,fused_realft").split(",")
caps=sorted({r['capture'] for r in rows})
for met in ("dists","lpips"):
  print(met.upper(),f"% vs {BASE} [95% CI over people]")
  for lo,hi in B:
    sel=[r for r in rows if lo<=abs(r['yaw'])<hi]
    per={c:[r for r in sel if r['capture']==c] for c in caps}; per={c:v for c,v in per.items() if v}; names=list(per)
    rng=np.random.default_rng(0); draws=[rng.choice(len(names),len(names)) for _ in range(2000)]
    out=[]
    for m in arms:
      sm=np.array([sum(r[m][met] for r in per[c] if m in r) for c in names]); sg=np.array([sum(r[BASE][met] for r in per[c] if m in r) for c in names])
      if sg.sum()==0: out.append(f"{m}: n/a");continue
      rel=lambda i:100*(sm[i].sum()/max(sg[i].sum(),1e-9)-1); ci=np.percentile([rel(x) for x in draws],[2.5,97.5])
      out.append(f"{m} {rel(np.arange(len(names))):+5.1f} [{ci[0]:+5.1f},{ci[1]:+5.1f}]")
    print(f"{lo:>2}-{hi:<3}","  ".join(out))
