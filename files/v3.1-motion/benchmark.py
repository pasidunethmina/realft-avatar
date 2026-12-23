import argparse
import sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,"/home/pasindu/Lightweight model")
from lite.expression import architecture_options
from lite.model3d import LiteRenderer3D

parser = argparse.ArgumentParser(description="Interleave 512 px student and GAGAvatar rendering")
parser.add_argument("--drive", default="/home/pasindu/real_data/testclips/drives/matric_comparison.npz")
parser.add_argument("checkpoints", nargs="+")
args = parser.parse_args()
z = np.load(args.drive)
paths = args.checkpoints
print(torch.cuda.get_device_name(0))
sys.path.insert(0,'/mnt/pasindu_drive/semface')
sys.path.insert(0,'/mnt/pasindu_drive/semface/third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311')
from semface.render.gagavatar import GAGAvatarRenderer
from semface.code.arkit_to_flame import ArkitToFlame
import cv2
cap=cv2.VideoCapture("matric_comparison.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES,21)
ok,bgr=cap.read()
assert ok
cap.release()
teacher=GAGAvatarRenderer(device="cuda:0",fp16=True,
    track_cache=Path.home()/".cache/lightweight-model/gagavatar_track.pt")
teacher.load()
tracked,_,cached=teacher.track(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
avatar=teacher.build_from_tracked(tracked)
mapping=ArkitToFlame.load(Path('/mnt/pasindu_drive/semface/weights/arkit_to_flame/gagavatar_synth_v3d.npz'))
flame=mapping(z['blend'],z['pose'])
expression = z["expression_code"]
flame["expression"], flame["jaw_pose"], flame["eye_pose"] = (
    expression[:, :100], expression[:, 100:103], expression[:, 103:109]
)
with torch.inference_mode(),torch.autocast('cuda',cache_enabled=False):
    runners=[]
    graph_inputs=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=False)
        w=ck['model']
        arch=architecture_options(ck['args'])
        model=LiteRenderer3D(preset=ck['preset'],num_kp=ck['args']['num_kp'],upscale=2,**arch).cuda().eval()
        if ck['args']['size']==256:
            for suffix in ('weight','bias'):
                key='generator.conv_img.'+suffix
                w['generator.conv_img.0.'+suffix]=w.pop(key).repeat_interleave(4,dim=0)
        model.load_state_dict(w)
        ref=F.interpolate(torch.tensor(z['ref_rgb'],device='cuda').permute(2,0,1)[None].float()/255, size=(512,512) if arch['native_reference_detail'] else (256,256),mode='area')
        mu=torch.as_tensor(ck['kp_mean'],device='cuda')
        sd=torch.as_tensor(ck['kp_std'],device='cuda')
        drive = z
        if ck['args'].get('eyelid_kp'):
            from lite.eyelids import extend_sample
            drive = dict(kp_source=z['kp_source'],keypoints=z['keypoints'],rot_source=z['rot_source'],
                         rotation=z['rotation'],expression=z['expression_code'])
            extend_sample(drive)
        xs=(torch.tensor(drive['kp_source'],device='cuda')-mu)/sd
        xd=(torch.tensor(drive['keypoints'],device='cuda')-mu)/sd
        rs=torch.tensor(z['rot_source'],device='cuda')
        rd=torch.tensor(z['rotation'],device='cuda')
        one=torch.ones(1,1,device='cuda')
        call=model.prepare_call(ref,xs)
        e=torch.tensor(z['expression_code'],device='cuda')
        l=torch.tensor(z['face_landmarks'],device='cuda')
        sx, sr, se, sl=[t[:1].clone() for t in (xd,rd,e,l)]
        kwargs={'expression':se,'landmarks':sl} if arch['expression_film'] else {}
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(8):
                out=model(call['pyramid'],xs,sx,rs,sr,one,one,ref=call,return_aux=True,**kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            out=model(call['pyramid'],xs,sx,rs,sr,one,one,ref=call,return_aux=True,**kwargs)
        assert out[0].shape[-2:]==(512,512)
        graph_inputs.append((call,ref,xs,rs,one,kwargs))
        runners.append((model, out, graph, [(sx,xd),(sr,rd),(se,e),(sl,l)]))
        print(path,model.num_params())
    assert runners

    teacher_index = len(runners)
    arms = teacher_index + 1
    samples = [[] for _ in range(arms)]
    for i in range(140):
        for j in np.roll(np.arange(arms),i%arms):
            if j==teacher_index:
                with torch.autocast('cuda',enabled=False):
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    out=teacher.render_flame_tensor(avatar,{k:v[i] for k,v in flame.items()})
                    torch.cuda.synchronize()
                    if i>=20: samples[j].append((time.perf_counter()-start)*1000)
                continue
            m, out, graph, pairs=runners[j]
            for static, values in pairs:
                static.copy_(values[i:i+1])

            torch.cuda.synchronize()
            start=time.perf_counter()
            graph.replay()

            torch.cuda.synchronize()
            if i>=20: samples[j].append((time.perf_counter()-start)*1000)
    for path,v in zip(paths+["GAGAvatar"],samples):
        print(path, "median/p95 ms", np.percentile(v,[50,95]).round(3), "speedup",np.median(samples[-1])/np.median(v))
