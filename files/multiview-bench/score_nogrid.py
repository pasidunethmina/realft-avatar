"""score.py with every render low-passed first: frequencies above 0.47 cycles/px on either axis removed (full pass below 0.42).
Tests whether a score depends on the pixel-level checkerboard our refiners paint. Same arguments as score.py; the real frame is untouched."""
import importlib.util, numpy as np, torch
from pathlib import Path
sp=importlib.util.spec_from_file_location("sc",Path(__file__).with_name("score.py")); sc=importlib.util.module_from_spec(sp); sp.loader.exec_module(sc)
f=torch.fft.fftfreq(512,device="cuda").abs(); w=((0.47-f)/0.05).clamp(0,1); w=0.5-0.5*torch.cos(torch.pi*w); K=(w[:,None]*w[None])
raw=sc.frames
@torch.inference_mode()
def frames(p):
    return [torch.fft.ifft2(torch.fft.fft2(torch.from_numpy(x).cuda().permute(2,0,1).float())*K).real.round().clamp(0,255).byte().permute(1,2,0).cpu().numpy() for x in raw(p)]
sc.frames=frames
if __name__=="__main__": sc.main()
