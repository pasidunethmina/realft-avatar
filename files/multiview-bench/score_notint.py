"""score_nogrid.py, plus one constant RGB gain per person that gives each arm GAGAvatar's mean head colour (all cameras pooled).
Asks how much of a lead over GAGAvatar is learned studio colour. Same arguments as score.py; the real frame is untouched."""
import importlib.util, functools, cv2, numpy as np
from pathlib import Path
sp=importlib.util.spec_from_file_location("ng",Path(__file__).with_name("score_nogrid.py")); ng=importlib.util.module_from_spec(sp); sp.loader.exec_module(ng)
filt=ng.sc.frames; raw=ng.raw
@functools.lru_cache(None)
def gain(root,name):
    a=np.zeros(3); g=np.zeros(3)
    for c in sorted(Path(root).iterdir()):
        if not (c/name).is_file(): continue
        G=raw(c/"gagavatar.avi"); X=raw(c/name)
        for i in range(0,len(G),20):
            k=cv2.erode((G[i].max(2)>12).astype(np.uint8),np.ones((25,25)))>0; k[330:]=False
            a+=X[i][k].sum(0); g+=G[i][k].sum(0)
    r=g/a; print("gain RGB",Path(root).parent.name,name,r.round(3),flush=True); return r
def frames(p):
    p=Path(p); r=gain(str(p.parent.parent),p.name); return [(x*r).round().clip(0,255).astype(np.uint8) for x in filt(p)]
ng.sc.frames=frames
if __name__=="__main__": ng.sc.main()
