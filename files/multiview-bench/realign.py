"""Geometric alignment of the real Ava-256 frames to the render frame (replaces the silhouette fit).

The silhouette fit (score.fit) fails on dark hair/beards (PSV686: real face at ~60% of its size).
Here, per frame:
  1. MediaPipe finds eye corners and inner mouth corners in the real cameras with |yaw| <= 50;
  2. each point is triangulated with the dataset's camera calibration (RANSAC over camera pairs);
  3. the 3D points are projected into EVERY camera, profiles included;
  4. a scale + translation maps them onto the same six FLAME landmarks of the render (drive.npz).
The scale is one constant per person times the known perspective ratio (real px/mm against render
px/unit), the median over cameras within 50 degrees, so no single view can shrink or stretch the face.
The eye/mouth geometry is FLAME's, shared by every GAGAvatar-derived arm; no arm's pixels are used.

Writes <bench>/align.npz: one 2x3 matrix per "<cam>" key, (frames, 2, 3), NaN where no points were found.

    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl <venv-train python> -I realign.py <bench> ...
"""
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/mnt/pasindu_drive/semface")
from semface.tracker.mediapipe_tracker import MediaPipeTracker  # noqa: E402

AVA = Path.home() / "ava256"
MP = [33, 133, 362, 263, 78, 308]        # MediaPipe: eye corners, inner mouth corners
FL = [0, 2, 4, 6, 8, 12]                 # the same points in lite.expression.FACE_LANDMARKS order


def calib(cap, width):
    d = next(p for p in (AVA / "data" / cap / "decoder", AVA / "data_test" / cap / "decoder") if p.is_dir())
    out = {}
    for k in json.loads((d / "camera_calibration.json").read_text())["KRT"]:
        K, T = np.array(k["K"]).T, np.array(k["T"]).T
        s = width / 2668.0                # calibration is for the 2668 x 4096 sensor image
        K = np.diag([s, s, 1.0]) @ K
        out[k["cameraId"]] = (K, T[:3, :3], T[:3, 3], np.array(k["distortion"], float))
    return out


def project(X, c):
    K, R, t, dist = c
    return cv2.projectPoints(X.reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t, K, dist)[0].reshape(-1, 2)


def triangulate(obs, cal):
    """obs {cam: (x, y)} -> 3D point with the most cameras agreeing within 6 px, refined on those."""
    cams = list(obs)
    if len(cams) < 3:
        return None, 0
    P, u = {}, {}
    for c in cams:
        K, R, t, dist = cal[c]
        P[c] = np.hstack([R, t[:, None]])
        u[c] = cv2.undistortPoints(np.float64(obs[c]).reshape(1, 1, 2), K, dist).ravel()

    def solve(cs):
        A = np.vstack([np.vstack([u[c][0] * P[c][2] - P[c][0], u[c][1] * P[c][2] - P[c][1]]) for c in cs])
        v = np.linalg.svd(A)[2][-1]
        return v[:3] / v[3]
    best = []
    for pair in itertools.combinations(cams, 2):
        X = solve(pair)
        inl = [c for c in cams if np.linalg.norm(project(X, cal[c])[0] - obs[c]) < 6]
        if len(inl) > len(best):
            best = inl
    return (solve(best), len(best)) if len(best) >= 3 else (None, len(best))


def main():
    for b in map(Path, sys.argv[1:]):
        meta = json.loads((b / "meta.json").read_text())
        cams, n = meta["cameras"], len(meta["frames"])
        cal = calib(meta["capture"], cv2.imread(str(b / f"targets/{meta['front']}/0000.png")).shape[1])
        near = [c for c in cams if abs(cams[c]["yaw"]) <= 50]
        tr = MediaPipeTracker(mode="image", smoothing=False)
        pts = np.full((n, 6, 3), np.nan)
        ninl = []
        for i in range(n):
            obs = [{} for _ in MP]
            for c in near:
                im = cv2.cvtColor(cv2.imread(str(b / f"targets/{c}/{i:04d}.png")), cv2.COLOR_BGR2RGB)
                g = np.uint8(255 * (im / 255.0) ** 0.5)      # studio frames are dark: brighten for detection only
                r = tr.process(g, i * 40)
                if r.landmarks is None:
                    continue
                lm = r.landmarks[:, :2] * (im.shape[1], im.shape[0])
                for k, m in enumerate(MP):
                    obs[k][c] = lm[m]
            for k in range(6):
                X, m = triangulate(obs[k], cal)
                ninl.append(m)
                if X is not None:
                    pts[i, k] = X
        tr.close()
        # per camera and frame: 2D points in both images, and the perspective ratio
        rec, ks = {}, []
        for c in cams:
            z = np.load(b / "renders" / c / "drive.npz")
            L = (z["face_landmarks"][:, FL] + 1) * 256
            depth = np.abs(z["keypoints"][..., 2]).mean(1)
            rows = []
            for i in range(n):
                ok = np.isfinite(pts[i, :, 0])
                if ok.sum() < 4 or not ok[4:].any():
                    rows.append(None); continue
                p = project(pts[i, ok], cal[c]); q = L[i, ok]
                K, R, t, _ = cal[c]
                zr = (pts[i, ok] @ R.T + t)[:, 2].mean()
                ratio = (1 / depth[i]) / (K[0, 0] / zr)       # render px/unit over real px/mm, up to a constant
                pc, qc = p - p.mean(0), q - q.mean(0)
                if abs(cams[c]["yaw"]) <= 50:
                    ks.append((pc * qc).sum() / (pc ** 2).sum() / ratio)
                rows.append((p.mean(0), q.mean(0), ratio))
            rec[c] = rows
        k = np.median(ks)
        out = {}
        for c, rows in rec.items():
            A = np.full((n, 2, 3), np.nan, np.float32)
            for i, r in enumerate(rows):
                if r is not None:
                    s = k * r[2]
                    A[i] = [[s, 0, r[1][0] - s * r[0][0]], [0, s, r[1][1] - s * r[0][1]]]
            out[c] = A
        np.savez_compressed(b / "align.npz", **out)
        bad = sum(int(np.isnan(a[:, 0, 0]).sum()) for a in out.values())
        print(f"{b.name}: scale spread (IQR/median) {np.subtract(*np.percentile(ks, [75, 25])) / k:.3f}, "
              f"median cameras agreeing {np.median(ninl):.0f}/{len(near)}, frames without alignment {bad}/{n * len(cams)}", flush=True)


if __name__ == "__main__":
    main()
