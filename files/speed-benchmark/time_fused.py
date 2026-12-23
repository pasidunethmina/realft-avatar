"""Speed of the three-photo (view refresh) receiver, interleaved per frame against one-photo GAGAvatar.

The head sweeps -80..80 degrees, so the fusion weights really change. "refuse" arms rebuild the fused splat every
frame (worst case: in a call it is only needed while the view is in the changeover zone near +-37 degrees); "fixed" arms reuse one
already-fused splat. Receiver only, as time_arms.py. Run on an idle GPU.
"""
import importlib.util, io, json, sys, time, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location("fr", ROOT / "files/multiview-bench/fused_render.py")
fr = importlib.util.module_from_spec(s); s.loader.exec_module(fr)
import cv2, torch
from PIL import Image
mv = fr.mv
R3 = "/home/pasindu/lite_runs/realft/r3/best.pt"
bench, log, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N, WARM = 300, 40

@torch.no_grad()
def main():
    r = fr.GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=Path.home() / ".cache/lightweight-model/gagavatar_track.pt")
    r.load()
    meta = json.loads((bench / "meta.json").read_text()); dec = fr.capture_dir(meta["capture"])
    photos, dirs = [cv2.cvtColor(cv2.imread(str(bench / "ref.png")), cv2.COLOR_BGR2RGB)], [(0.0, 0.0)]
    for u in json.loads(log.read_text())["people"][bench.name]["refreshes"]:
        with zipfile.ZipFile(dec / f"image/cam{u['cam']}.zip") as z:
            photos.append(np.array(Image.open(io.BytesIO(z.read(f"cam{u['cam']}/{meta['ref_frame']}.avif"))).convert("RGB")))
        c = meta["cameras"][u["cam"]]; dirs.append((c["yaw"], c["pitch"]))
    av = []
    for p in photos:
        tr, _, cached = r.track(p); assert cached; av.append(r.build_from_tracked(tr))
    sparse, _ = mv.sparse_avatar(av[0], 50000)
    with np.load(bench / "drive.npz") as z: d = dict(z)
    m = fr.ArkitToFlame.load(mv.SEM / "weights/arkit_to_flame/gagavatar_synth_v3d.npz")(d["blend"], d["pose"]); exp = d["expression_code"]
    sem = fr.load_student(mv.REFINER, "cuda:0", half=True); ours = fr.load_student(Path(R3), "cuda:0", half=True)
    w = lambda y: fr.source_weights((y, 0.0), dirs, 2.0, 20.0)
    BIG = 10**8
    fix_o, fix_g = fr.fuse(av, w(60.), 50000), fr.fuse(av, w(60.), BIG)
    arms = {"GAGAvatar, 1 photo": (av[0], None, 0), "GAGAvatar, 3 photos, fixed": (fix_g, None, 0), "GAGAvatar, 3 photos, refuse": (None, None, BIG),
            "SemFace": (av[0], sem, 0), "ours r3, 1 photo": (sparse, ours, 0), "ours r3, 3 photos, fixed": (fix_o, ours, 0),
            "ours r3, 3 photos, refuse": (None, ours, 50000)}
    names = list(arms); t = {a: [] for a in names}; sync = torch.cuda.synchronize
    for i in range(WARM + N):
        y = 80 * np.sin(2 * np.pi * i / 100); j = i % len(exp)
        gp = mv.view_poses(m["global_pose"][j:j+1], y, 0.0, -1.0, 1.0)[0]
        p = dict(expression=exp[j, :100], jaw_pose=exp[j, 100:103], eye_pose=exp[j, 103:109], global_pose=gp)
        k = i % len(names)
        for a in names[k:] + names[:k]:
            A, st, budget = arms[a]; r.student = st; sync(); t0 = time.perf_counter()
            r.render_flame_tensor(A if A is not None else fr.fuse(av, w(y), budget), p); sync()
            if i >= WARM: t[a].append(1e3 * (time.perf_counter() - t0))
    gpu = torch.cuda.get_device_name(0); b = np.array(t[names[0]]); res = {}
    print(gpu, N, "frames per arm, interleaved, head sweep")
    for a in names:
        x = np.array(t[a]); res[a] = dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)))
        print(f"{a:30s} median {np.median(x):6.2f} ms  P95 {np.percentile(x,95):6.2f}  speed-up median {np.median(b)/np.median(x):4.2f}x  P95 {np.percentile(b,95)/np.percentile(x,95):4.2f}x")
    out.write_text(json.dumps(dict(gpu=gpu, frames=N, arms=res), indent=1))
main()
