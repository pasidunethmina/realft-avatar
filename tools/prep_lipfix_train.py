# coding: utf-8
"""Lip retargeting for TRAINING data, so the receiver is trained on the jaw the final sender sends (28 Dec 2026).

tools/lip_retarget.py corrects the sender's jaw per frame at inference. A receiver trained on the uncorrected codes saw
real frames whose mouth is open wider than its splat's (the codes carry ~76% of the real opening), and learned to blur
the mismatch. This applies the same correction to every training person, so geometry and target agree:

    per person dir (samples.json + drive.npz + t/):
      real ratio  = MediaPipe 3D inner-lip opening / width on the frame's real crop (t/<i>_v_f.jpg or t/<i>_v.jpg; studio:
                    the front camera's t/<i>_<front>.jpg)
      FLAME ratio = the same ratio on the FLAME mesh (68-point embedding, points 62/66 over 60/64) for each jaw on GRID
      neutral     = the 10th percentile of the person's frames (all frames are known offline)
      -> lipfix.npz (jaw_delta per drive row, as lip_retarget.py), and mouth.json: the real mouth corners (MediaPipe 61,
         291) in the 512 whole-frame target t/<key>_f.jpg, for train_realft.py --w-mouth

    python -I tools/prep_lipfix_train.py DATA_DIR [DATA_DIR ...] --track-cache FILE [--procs 8]

Run in the .venv-train env with LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl.
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), "/mnt/pasindu_drive/semface", str(ROOT / "files/multiview-bench")]
GRID = np.round(np.arange(-0.08, 0.4001, 0.01), 3)


def frame_files(d):
    info = json.loads((d / "samples.json").read_text())
    with np.load(d / "drive.npz") as z:
        n = len(z["expression_code"])
    cam = info.get("front", "v")
    out = []
    for i in range(n):
        k = f"{i:03d}_{cam}"
        f = d / "t" / f"{k}_f.jpg"
        out.append((k, f if f.is_file() else d / "t" / f"{k}.jpg", f.is_file()))
    return out


def mp_person(d):
    import cv2
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="image", smoothing=False)
    ratios, corners = [], {}
    for k, f, full in frame_files(d):
        bgr = cv2.imread(str(f))
        if bgr is None:
            ratios.append(np.nan)
            continue
        res = tr.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 0)
        if res.landmarks is None or res.code.no_face:
            ratios.append(np.nan)
            continue
        h, w = bgr.shape[:2]
        p = res.landmarks[:, :3] * (w, h, w)
        ratios.append(float(np.linalg.norm(p[13] - p[14]) / max(np.linalg.norm(p[78] - p[308]), 1e-6)))
        if full:
            corners[k] = [float(p[61, 0]), float(p[61, 1]), float(p[291, 0]), float(p[291, 1])]
    tr.close()
    return str(d), np.asarray(ratios, np.float64), corners


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="+", type=Path)
    ap.add_argument("--track-cache", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    people = [d for root in a.data for d in sorted(root.iterdir()) if (d / "samples.json").is_file()]
    t0 = time.time()
    with Pool(a.procs) as pool:
        mp = {d: (r, c) for d, r, c in pool.imap_unordered(mp_person, people, chunksize=4)}
    print(f"MediaPipe on {len(people)} people in {time.time() - t0:.0f} s", flush=True)

    import cv2, torch
    from copy import deepcopy
    from semface.render.gagavatar import GAGAvatarRenderer
    r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=a.track_cache)
    r.load()
    cache = r._read_cache()
    r._read_cache = lambda: cache
    r._write_cache = lambda c: None
    from gagavatar.libs.flame_model.FLAME import reselect_eyes
    fl = r.flame
    tri = fl.faces_tensor[fl.full_lmk_faces_idx.reshape(-1)].long()
    bw = fl.full_lmk_bary_coords.reshape(-1, 3).float()
    stats = []
    for d in people:
        real, corners = mp[str(d)]
        with np.load(d / "drive.npz") as z:
            exp = z["expression_code"].astype(np.float32)
        ref = cv2.cvtColor(cv2.imread(str(d / "ref.png")), cv2.COLOR_BGR2RGB)
        tracked, _, cached = r.track(ref)
        with torch.inference_mode():
            shape = r.build_from_tracked(deepcopy(tracked)).state["shape"].float()
            E = torch.from_numpy(exp).to(r.device)
            table = []
            for dj in GRID:
                jaw = E[:, 100:103].clone()
                jaw[:, 0] = torch.maximum(jaw[:, 0] + float(dj), torch.minimum(jaw[:, 0], torch.zeros_like(jaw[:, 0])))
                pts = fl(shape_params=shape.expand(len(E), -1), pose_params=torch.cat([torch.zeros_like(jaw), jaw], -1),
                         expression_params=E[:, :100], eye_pose_params=E[:, 103:109]).float()
                lm = reselect_eyes(pts, (pts[:, tri] * bw[None, :, :, None]).sum(2))
                table.append(((lm[:, 62] - lm[:, 66]).norm(dim=-1) / (lm[:, 60] - lm[:, 64]).norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
            table = np.stack(table, 1).astype(np.float64)
        i0 = int(np.argmin(np.abs(GRID)))
        flame = table[:, i0]
        ok = np.isfinite(real)
        if ok.sum() < 5:
            print(f"{d.name}: only {ok.sum()} frames with a face; no lipfix", flush=True)
            continue
        target = np.nanpercentile(flame, 10) + (real - np.nanpercentile(real, 10))
        pick = np.where(ok, np.argmin(np.abs(table - np.where(ok, target, 0)[:, None]), 1), i0)
        delta = GRID[pick].astype(np.float32)
        after = table[np.arange(len(exp)), pick]
        np.savez_compressed(d / "lipfix.npz", jaw_delta=delta, real=real, flame=flame, after=after, grid=GRID)
        if corners:
            (d / "mouth.json").write_text(json.dumps(corners))
        k = ok
        c0 = np.corrcoef(flame[k], real[k])[0, 1]; c1 = np.corrcoef(after[k], real[k])[0, 1]
        m0 = flame[k].std() / max(real[k].std(), 1e-9); m1 = after[k].std() / max(real[k].std(), 1e-9)
        stats.append((c0, m0, c1, m1, np.median(delta), ok.mean(), len(corners), cached))
    s = np.array(stats, np.float64)
    print(f"lipfix for {len(s)} of {len(people)} people; FLAME mouth vs real, median over people: corr {np.median(s[:, 0]):+.2f} "
          f"amp {np.median(s[:, 1]):.2f} -> corr {np.median(s[:, 2]):+.2f} amp {np.median(s[:, 3]):.2f}; median jaw delta "
          f"{np.median(s[:, 4]):+.3f} rad; frames with a face {s[:, 5].mean():.0%}; mouth corners for {int(s[:, 6].sum())} "
          f"whole-frame targets; references not in the track cache: {int((s[:, 7] == 0).sum())}", flush=True)


if __name__ == "__main__":
    main()
