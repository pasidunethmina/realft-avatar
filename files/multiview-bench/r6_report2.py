"""r6h against the rule in FINAL_PROTOCOL.md (20 Dec 2026, studio colour). r6_report.py r6h | r6  (r6: gates a, b, c only)"""
import sys,re,json
N=sys.argv[1]; V=('my_video','matric_comparison'); exec(open('r5h_report.py').read().split("raw,fil,old")[0])
_c=cmp
def ci(F,a,G,b,lo,hi,m):
    keys=[k for k in F if a in F[k] and k in G and b in G[k] and lo<=abs(F[k]['yaw'])<hi]; caps=sorted({k[0] for k in keys})
    X,Y=[np.array([sum(D[k][x][m] for k in keys if k[0]==c) for c in caps]) for D,x in ((F,a),(G,b))]; r=np.random.default_rng(0)
    d=[100*(X[i].sum()/Y[i].sum()-1) for i in (r.choice(len(X),len(X)) for _ in range(3000))]; return 100*(X.sum()/Y.sum()-1),*np.percentile(d,[2.5,97.5])
ok={}
r3={'my_video':(-2.4,6.0),'matric_comparison':(0.8,1.3)}; fa=fb=fc=True
for v in V:
    l=next(x for x in open(f'{N}_tint_{v}.txt') if x.startswith(f'ours_{N} ')); nums=[float(x) for x in re.findall(r'-?\d+\.\d*',l.split('GAGAvatar',1)[1])]; t,g=nums[:3],nums[3:6]
    fa&=max(map(abs,t))<=2 and max(g)<=.5; txt=open(f'{N}_videocheck_{v}.txt').read().split('|yaw|  0-90')[1]; l=next(x for x in txt.splitlines() if x.strip().startswith(f'ours_{N} ')); d,p=[float(re.search(r'[+-]?\s*\d+\.\d+',q).group().replace(' ','')) for q in l.split(f'ours_{N}')[1].split('/')]
    fb&=d<=r3[v][0]+1 and p<=r3[v][1]+1; print(f'{v}: tint RGB {t} %, glow {g}; vs GAGAvatar {d:+.1f} / {p:+.1f} (r3 {r3[v]})'); print('  ',l.strip())
for l in open(f'{N}_pattern.txt'):
    if l.startswith(f'ours_{N} '): x=float(re.search(r'= ([\d.]+)x',l).group(1)); fc&=x<=2; print('pattern',x)
print("a tint/glow",fa,"| b clips",fb,"| c pattern",fc)
if N in ('r6h','r6ha'):
    n=L('scores_notint_'+N+'.json'); o=L('scores_notint_r5h.json'); base=L('scores_nogrid_tune.json'); raw=L('scores_'+N+'.json'); r5=L('scores_r5h.json'); R=L('scores_r4h_photo.json'); g='gagavatar'; a='ours_'+N
    assert len(n)==len(o)==len(base)==len(raw)
    cmp('r6h vs gagavatar, filtered + GAGAvatar colour (RULE d)',n,a,base,g); q=cmp('r6h vs r5h, same measure (RULE d)',n,a,o,'ours_r5h'); cmp('r6h vs gagavatar, as rendered',raw,a,R,g); cmp('r6h vs semface, as rendered',raw,a,R,'semface')
    D=all(ci(n,a,base,g,lo,hi,m)[2]<0 for lo,hi in ((10,25),(25,40),(40,55)) for m in ('dists','lpips')) and q['dists']<=1 and q['lpips']<=1
    print("d studio",D); fa&=D
print('VERDICT','PASS' if fa and fb and fc else 'FAIL')
