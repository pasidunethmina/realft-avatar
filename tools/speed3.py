"""Receiver speed of GAGAvatar, ours (r23a) and LivePortrait, interleaved in one process on one GPU (29 Dec 2026).

Per frame, what a call receiver runs once the person is enrolled:
    gagavatar     GAGAvatar splat + its StyleUNet refiner (render_flame_tensor, fp16)
    ours_r23a     the same splat + our r23a refiner, 9 px anchor and colour gain (as the call app)
    liveportrait  stitching + warping network + SPADE decoder, 256 px in, 512 px out (fp16, LivePortrait's default
                  half precision); the photo's appearance features are computed once, at enrolment, as in a call
Also timed, on the sender: LivePortrait's motion extractor on a 256 px frame (our sender runs MediaPipe in the
browser, not on this GPU). Arms run in turn frame by frame (interleaved), each followed by a device synchronise;
median and P95 over --frames frames after a warm-up.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/speed3.py ~/hdtf_bench_val/<speaker>
"""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "/mnt/pasindu_drive/semface", "/home/pasindu/Lightweight model/callapp"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    a = ap.parse_args()
    import server                                       # the call app's Engine: same models and anchoring
    import lp_render as LPR
    eng = server.Engine(512, 90, lipfix=False)
    ref = cv2.cvtColor(cv2.imread(str(a.bench / "ref.png")), cv2.COLOR_BGR2RGB)
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="image", smoothing=False); res = tr.process(np.ascontiguousarray(ref), 0); tr.close()
    p = eng.enroll(ref, None, "r23a")
    eng.view(p, "gagavatar")
    z = np.load(a.bench / "drive.npz"); ex = z["expression_code"].astype(np.float32)
    motion = eng.map(z["blend"].astype(np.float32), z["pose"].astype(np.float32))
    gp = eng.mv.apply_calibration(motion["global_pose"], p.C)
    n = len(ex)
    params = [dict(expression=ex[i % n, :100], jaw_pose=ex[i % n, 100:103], eye_pose=ex[i % n, 103:109], global_pose=gp[i % n])
              for i in range(a.frames + a.warmup)]
    dev = "cuda"
    nets = LPR.load(dev)
    cap = cv2.VideoCapture(str(a.bench / "clip.mp4")); frames = []
    while len(frames) < 64:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        xs_img = LPR.t256([cv2.imread(str(a.bench / "ref.png"))], dev)
        f_s = nets["appearance_feature_extractor"](xs_img)
        ks = LPR.kp_info(nets, xs_img)
        xs = LPR.posed(ks, LPR.get_rotation_matrix(ks["pitch"], ks["yaw"], ks["roll"]))
        drv = [LPR.t256([f], dev) for f in frames]
        kds = [LPR.kp_info(nets, x) for x in drv]
    def lp_recv(i):
        kd = kds[i % len(kds)]
        k = dict(kp=ks["kp"], exp=kd["exp"], scale=kd["scale"], t=kd["t"].clone()); k["t"][:, 2] = 0
        xd = LPR.posed(k, LPR.get_rotation_matrix(kd["pitch"], kd["yaw"], kd["roll"]))
        xd = LPR.stitch(nets, xs, xd)
        feat = nets["warping_module"](f_s, kp_driving=xd, kp_source=xs)["out"]
        return nets["spade_generator"](feature=feat)
    def lp_send(i):
        return LPR.kp_info(nets, drv[i % len(drv)])
    gv, ov = eng.view(p, "gagavatar"), eng.view(p, "r23a")
    arms = {"gagavatar": lambda i: eng.r.render_flame_tensor(gv, params[i]),
            "ours_r23a": lambda i: eng.r.render_flame_tensor(ov, params[i]),
            "liveportrait": lp_recv,
            "liveportrait sender (motion extractor)": lp_send}
    t = {k: [] for k in arms}
    for i in range(a.frames + a.warmup):
        for k, f in arms.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                if k.startswith("liveportrait"):
                    with torch.autocast("cuda", dtype=torch.float16):
                        f(i)
                else:
                    f(i)
            torch.cuda.synchronize()
            if i >= a.warmup:
                t[k].append(1000 * (time.perf_counter() - t0))
    g = np.percentile(t["gagavatar"], 95)
    print(f"{torch.cuda.get_device_name()}: {a.frames} frames per arm, interleaved, after {a.warmup} warm-up")
    print(f"{'arm':40s} {'median ms':>10s} {'P95 ms':>8s} {'fps (med)':>10s} {'x GAGA (P95)':>13s}")
    for k, v in t.items():
        print(f"{k:40s} {np.median(v):10.2f} {np.percentile(v, 95):8.2f} {1000 / np.median(v):10.1f} {g / np.percentile(v, 95):13.2f}")


if __name__ == "__main__":
    main()
