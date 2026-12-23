import sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,"/home/pasindu/Lightweight model")
from lite.expression import architecture_options
from lite.model3d import LiteRenderer3D
from lite.reference_detail import transfer_detail, warped_reference

d=Path('/tmp/lite-v21')
z=np.load('/home/pasindu/real_data/testclips/drives/matric_comparison.npz')
paths=sys.argv[1:]
print(torch.cuda.get_device_name(0))
sys.path.insert(0,'/mnt/pasindu_drive/semface')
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
flame['jaw_pose'] = z['expression_code'][:,100:103]
with torch.inference_mode(),torch.autocast('cuda',cache_enabled=False):
    runners=[]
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
        xs=(torch.tensor(z['kp_source'],device='cuda')-mu)/sd
        xd=(torch.tensor(z['keypoints'],device='cuda')-mu)/sd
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
        runners.append((model, out, graph, [(sx,xd),(sr,rd),(se,e),(sl,l)]))
        print(path,model.num_params())
    assert len(runners) == 1

    native = torch.as_tensor(z['ref_rgb'], device='cuda').permute(2,0,1)[None].float()/255
    pose = z['pose'][:,0]
    gate = torch.as_tensor(np.clip((17-np.abs(pose-pose[21]))/12,0,1), device='cuda').reshape(-1,1)
    gate = gate.square() * (3-2*gate)
    static_gate = gate[:1].clone()
    def detail():
        frame,motion = runners[0][1]
        with torch.autocast('cuda', enabled=False):
            return transfer_detail(frame.float(), warped_reference(native,motion),
                                   motion['occlusion'][0],sl,static_gate)
    for _ in range(5):
        detail()
    torch.cuda.synchronize()
    detail_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(detail_graph):
        detail_output = detail()
    teacher_index = len(runners) + 1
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
            m, out, graph, pairs=runners[0 if j==1 else j]
            for static, values in pairs:
                static.copy_(values[i:i+1])
            static_gate.copy_(gate[i:i+1])
            torch.cuda.synchronize()
            start=time.perf_counter()
            graph.replay()
            if j==1:
                detail_graph.replay()
            torch.cuda.synchronize()
            if i>=20: samples[j].append((time.perf_counter()-start)*1000)
    for path,v in zip(["student", "student + reference detail","GAGAvatar"],samples):
        print(path,'median/p95 ms',np.percentile(v,[50,95]).round(3))
    print("median speedup including reference detail", np.median(samples[-1])/np.median(samples[1]))
