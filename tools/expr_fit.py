# coding: utf-8
"""Expression fit: FLAME expression + jaw from the sender's MediaPipe landmarks, one frame at a time (29 Dec 2026).

Why: the receiver gets FLAME codes made from MediaPipe's 52 blendshapes (ArkitToFlame map v3d). Lip shape (width,
pucker, corners, upper vs lower lip) and much of the rest of the expression are lost on the way, so lips are hard to
read in a call. The lip fix (tools/lip_retarget.py, callapp/lipfix_live.py) restored one number, the mouth opening,
and that already helped. This generalises it: the face model is fitted to the landmarks themselves.

Rule, per frame t, with the enrolment photo as the anchor (LivePortrait's relative motion, done on landmarks):
    1. 68 MediaPipe points (MP68, the iBUG-68 layout) of frame t are aligned to the photo's by a 3D similarity on rigid
       points (eye corners, nose bridge and base), which removes head pose and distance;
    2. their displacement from the photo, D = aligned(t) - photo, is carried into FLAME's head frame by the similarity
       between the photo's MediaPipe points and the photo's own tracked FLAME landmarks (same photo);
    3. targets: mouth, brows, nose base and chin = photo FLAME landmarks + D; eyes = the landmarks of the prior codes
       (the eyes stay exactly as they are drawn now: the user is happy with them);
    4. FLAME expression (100) and jaw pitch minimise  sum_i w_i |L_i(e, jaw) - T_i|^2 (mm)  +  lam |e - e_prior|^2.
       For a fixed jaw angle the landmarks are AFFINE in e (blend shapes and the jaw's skinning are linear in them),
       so each jaw angle on a grid is one small least-squares solve, precomputed per person; the best angle wins.
Jaw yaw and roll stay at the photo's. Eye pose is not touched. e_prior = the codes the receiver has now (map + eye fix).

Offline (writes <bench>/exprfit.npz, read by render.py --exprfit):
    LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
      /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/expr_fit.py BENCH [BENCH ...] [--eyefix]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,     # jaw line 0-16
        71, 63, 105, 66, 107, 336, 296, 334, 293, 301,                                          # brows 17-26
        168, 197, 5, 4, 75, 97, 2, 326, 305,                                                    # nose 27-35
        33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,                              # eyes 36-47
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,                                    # outer lips 48-59
        78, 82, 13, 312, 308, 317, 14, 87]                                                      # inner lips 60-67
RIGID = [27, 28, 29, 30, 31, 33, 35, 36, 39, 42, 45]
MOUTH, BROW, NOSE, CHIN, EYES = list(range(48, 68)), list(range(17, 27)), [31, 32, 33, 34, 35], [7, 8, 9], list(range(36, 48))
JAWS = np.round(np.arange(-0.05, 0.4501, 0.01), 3)     # absolute jaw pitch tried, radians


def umeyama(src, dst):
    """s, R, t with dst ~ s R src + t (least squares, proper rotation)"""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def _rodrigues(v):
    v = np.asarray(v, np.float64).reshape(-1, 3)
    ang = np.linalg.norm(v + 1e-8, axis=1, keepdims=True)
    d = v / ang
    c, s = np.cos(ang)[:, :, None], np.sin(ang)[:, :, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -d[:, 2], d[:, 1], d[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -d[:, 0], -d[:, 1], d[:, 0]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class ExprFit:
    """One per person (photo). __call__(mp_points_px, e_prior) -> (expression 100, jaw 3) or None."""

    W = dict(mouth=1.0, brow=0.5, nose=0.3, chin=0.5, eyes=1.0)

    @torch.inference_mode()
    def __init__(self, flame, shape, photo_mp_px, photo_exp, photo_jaw, lam=1.0, w_eyes=None, w_brow=None):
        f = lambda t: t.detach().double().cpu()                                                  # noqa: E731
        tri = f(flame.faces_tensor[flame.full_lmk_faces_idx.reshape(-1)]).long()[:68]           # 68 x 3
        self.bw = f(flame.full_lmk_bary_coords.reshape(-1, 3))[:68].numpy()
        vid, local = torch.unique(tri.reshape(-1), return_inverse=True)
        self.tri, m = local.reshape(68, 3).numpy(), len(vid)
        vt, sd, jr = f(flame.v_template), f(flame.shapedirs), f(flame.J_regressor)
        nj, ns = jr.shape[0], sd.shape[2] - 100
        vt_sub = torch.cat([vt[vid], jr @ vt])
        sd_sub = torch.cat([sd[vid], torch.einsum("jv,vcn->jcn", jr, sd)])
        beta = f(shape).reshape(-1)[:ns]
        self.vt = (vt_sub + sd_sub[:, :, :ns] @ beta).numpy()                                  # (m+5) x 3, shape folded in
        self.sd = sd_sub[:, :, ns:].numpy()                                                     # (m+5) x 3 x 100
        pd = f(flame.posedirs).reshape(f(flame.posedirs).shape[0], -1, 3)
        self.pd_jaw = pd[9:18, vid].reshape(9, -1).numpy()                                      # jaw pose correctives
        self.w = f(flame.lbs_weights)[vid].numpy()
        assert [int(x) for x in flame.parents] == [-1, 0, 1, 1, 1]
        assert float(flame.neck_pose.abs().max()) == 0.0, "the reduced model assumes FLAME's neck pose is zero"
        self.m = m
        self.lam = lam
        if w_eyes is not None:                                                                  # (z9): hold the eyes firmer
            self.W = dict(ExprFit.W, eyes=float(w_eyes))
        if w_brow is not None:                                                                  # (z10): brows left to the prior
            self.W = dict(self.W, brow=float(w_brow))
        pj = np.asarray(photo_jaw, np.float64).reshape(3)
        self.yr = pj[1:]                                                                         # jaw yaw, roll kept
        # per jaw angle: landmarks = L0[k] + D[k] @ e  (exact: affine in e for a fixed jaw)
        E = np.vstack([np.zeros(100), np.eye(100)])
        L = np.stack([self.landmarks(E, np.repeat([[j, *self.yr]], 101, 0)) for j in JAWS])   # K x 101 x 68 x 3
        self.L0 = L[:, 0] * 1000.0                                                              # mm
        self.D = (L[:, 1:] - L[:, :1]).transpose(0, 2, 3, 1).reshape(len(JAWS), 68 * 3, 100) * 1000.0
        self.F0 = self.landmarks(np.asarray(photo_exp, np.float64).reshape(1, 100), pj[None])[0] * 1000.0
        w = np.zeros(68)
        for idx, key in ((MOUTH, "mouth"), (BROW, "brow"), (NOSE, "nose"), (CHIN, "chin"), (EYES, "eyes")):
            w[idx] = self.W[key]
        self.wv = np.repeat(w, 3)
        DW = self.D * self.wv[None, :, None]                                                     # K x 204 x 100
        H = np.einsum("kin,kim->knm", DW, self.D) + lam * np.eye(100)[None]
        self.Hinv = np.linalg.inv(H)
        self.G = np.einsum("knm,kim->kni", self.Hinv, DW)                                        # K x 100 x 204
        self.photo = np.asarray(photo_mp_px, np.float64)[MP68]
        s, R, _ = umeyama(self.photo[RIGID], self.F0[RIGID])                                    # MediaPipe px -> FLAME mm
        self.sR = s * R
        self.last = None

    def landmarks(self, E, jaws):
        """FLAME's 68 landmarks (metres, head frame: global and neck pose zero, eyes straight) for B codes"""
        E, jaws = np.asarray(E, np.float64), np.asarray(jaws, np.float64)
        m = self.m
        vs = self.vt[None] + np.einsum("vcn,bn->bvc", self.sd, E)
        J2 = vs[:, m + 2]                                                                        # the jaw joint
        Rj = _rodrigues(jaws)
        vp = vs[:, :m] + ((Rj - np.eye(3)).reshape(-1, 9) @ self.pd_jaw).reshape(-1, m, 3)
        w = self.w
        v = (w[:, 0] + w[:, 1] + w[:, 3] + w[:, 4])[None, :, None] * vp
        v += w[:, 2][None, :, None] * (np.einsum("bvc,bdc->bvd", vp - J2[:, None], Rj) + J2[:, None])
        return (v[:, self.tri] * self.bw[None, :, :, None]).sum(2)

    def prepare_fast(self, dtype=np.float32):
        """Lean tables for live use (same maths): drop zero-weight rows, stack the jaw candidates, float32 GEMVs.
        The per-frame cost is reading these tables, so this cuts memory traffic ~3x. Check: tools/expr_fit.py --check-fast."""
        keep = np.flatnonzero(self.wv > 0)
        Gk = self.G[:, :, keep]                                                                  # K x 100 x k
        DWk = (self.D * self.wv[None, :, None])[:, keep, :]                                      # K x k x 100
        K = len(JAWS)
        L0k, wk = self.L0.reshape(K, -1)[:, keep], self.wv[keep]
        self._f = dict(keep=keep, eye=np.flatnonzero(np.isin(np.arange(204) // 3, EYES)),
                       Gs=Gk.reshape(K * 100, -1).astype(dtype), cG=-np.einsum("kni,ki->kn", Gk, L0k),
                       Hs=self.Hinv.reshape(K * 100, 100).astype(dtype),
                       DWt=DWk.transpose(0, 2, 1).reshape(K * 100, -1).astype(dtype), cB=-np.einsum("kin,ki->kn", DWk, L0k),
                       WL0=L0k * wk, cR=(L0k * L0k * wk).sum(1), wk=wk, dtype=dtype)
        return self

    def fast(self, mp_px, e_prior, ref_px=None):
        """Same result as __call__ (to float32 precision) from the prepare_fast() tables."""
        f, K = self._f, len(JAWS)
        P = np.asarray(mp_px, np.float64)[MP68]
        s, R, t = umeyama(P[RIGID], self.photo[RIGID])
        Dp = (s * P @ R.T + t) - self.photo
        if ref_px is not None:
            Q = np.asarray(ref_px, np.float64)[MP68]
            s2, R2, t2 = umeyama(Q[RIGID], self.photo[RIGID])
            Dp = Dp - ((s2 * Q @ R2.T + t2) - self.photo)
        ep = np.asarray(e_prior, np.float64).reshape(100)
        T = (self.F0 + Dp @ self.sR.T).reshape(-1)
        T[f["eye"]] = self.L0[0].reshape(-1)[f["eye"]] + self.D[0][f["eye"]] @ ep                             # eyes as the prior draws them
        Tk = T[f["keep"]]
        Td, ed = Tk.astype(f["dtype"]), ep.astype(f["dtype"])
        e = (f["Gs"] @ Td).reshape(K, 100) + f["cG"] + self.lam * (f["Hs"] @ ed).reshape(K, 100)
        b = (f["DWt"] @ Td).reshape(K, 100) + f["cB"] + self.lam * ep
        res = (Tk * f["wk"]) @ Tk - 2 * (f["WL0"] @ Tk) + f["cR"] + self.lam * (ep @ ep) - (b * e).sum(1)
        k = int(np.argmin(res))
        rk = T - self.L0[k].reshape(-1)
        self.last = dict(k=k, res=float(res[k]), mouth_err_mm=float(np.sqrt(((self.D[k] @ e[k] - rk)
                                                                             .reshape(68, 3)[MOUTH] ** 2).sum(1).mean())))
        return e[k].astype(np.float32), np.array([JAWS[k], *self.yr], np.float32)

    def __call__(self, mp_px, e_prior, ref_px=None):
        """ref_px (cross-reenactment): the DRIVER's own photo; the motion is the driver's frame minus the driver's photo,
        both aligned to this photo, so the driver's face shape is not copied onto this person"""
        P = np.asarray(mp_px, np.float64)[MP68]
        s, R, t = umeyama(P[RIGID], self.photo[RIGID])
        Dp = (s * P @ R.T + t) - self.photo                                                      # displacement, photo px
        if ref_px is not None:
            Q = np.asarray(ref_px, np.float64)[MP68]
            s2, R2, t2 = umeyama(Q[RIGID], self.photo[RIGID])
            Dp = Dp - ((s2 * Q @ R2.T + t2) - self.photo)
        T = self.F0 + Dp @ self.sR.T                                                             # mm, FLAME head frame
        ep = np.asarray(e_prior, np.float64).reshape(100)
        T[EYES] = (self.L0[0] + (self.D[0] @ ep).reshape(68, 3))[EYES]                          # eyes as the prior draws them
        r = T.reshape(-1)[None] - self.L0.reshape(len(JAWS), -1)                                 # K x 204
        e = np.einsum("kni,ki->kn", self.G, r) + self.lam * np.einsum("knm,m->kn", self.Hinv, ep)
        res = ((np.einsum("kin,kn->ki", self.D, e) - r) ** 2 * self.wv).sum(1) + self.lam * ((e - ep) ** 2).sum(1)
        k = int(np.argmin(res))
        self.last = dict(k=k, res=float(res[k]), mouth_err_mm=float(np.sqrt(((np.einsum("in,n->i", self.D[k], e[k]) - r[k])
                                                                               .reshape(68, 3)[MOUTH] ** 2).sum(1).mean())))
        return e[k].astype(np.float32), np.array([JAWS[k], *self.yr], np.float32)


@torch.inference_mode()
def check_against_full(flame, shape, E, jaws, fit):
    """max abs difference (mm) between the reduced landmarks and the full FLAME forward"""
    dev = flame.faces_tensor.device
    E_t = torch.as_tensor(E, dtype=torch.float32, device=dev)
    j = torch.as_tensor(jaws, dtype=torch.float32, device=dev)
    pts = flame(shape_params=shape.reshape(1, -1).float().to(dev).expand(len(E), -1), pose_params=torch.cat([torch.zeros_like(j), j], -1),
                expression_params=E_t, eye_pose_params=torch.zeros(len(E), 6, device=dev))
    pts = (pts[0] if isinstance(pts, tuple) else pts).double().cpu().numpy() / float(flame.scale)   # GAGAvatar scales FLAME
    tri = flame.faces_tensor[flame.full_lmk_faces_idx.reshape(-1)].long()[:68].cpu().numpy()
    bw = flame.full_lmk_bary_coords.reshape(-1, 3)[:68].double().cpu().numpy()
    full = (pts[:, tri] * bw[None, :, :, None]).sum(2)
    return float(np.abs(fit.landmarks(E, jaws) - full).max() * 1000.0)


def main():
    import cv2
    import mediapipe as mp
    sys.path[:0] = ["/mnt/pasindu_drive/semface"]
    from semface.render.gagavatar import GAGAvatarRenderer
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benches", nargs="+", type=Path)
    ap.add_argument("--eyefix", action="store_true", help="prior = map codes + the bench's eye fix (the final system's eyes)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", default="exprfit.npz")
    ap.add_argument("--check-fast", action="store_true", help="compare prepare_fast()/fast() with the exact fit and time both; saves nothing")
    ap.add_argument("--driver-root", type=Path, default=Path("/home/pasindu/hdtf_bench"),
                    help="cross-reenactment benches (cross.json) read the driver's clip from here")
    ap.add_argument("--w-eyes", type=float, default=None, help="weight of the 12 eyelid landmarks held at the prior (default 1.0; z9 uses 10)")
    ap.add_argument("--w-brow", type=float, default=None, help="weight of the 10 brow landmarks (default 0.5; z10 uses 0 = brows stay as the prior codes put them)")
    a = ap.parse_args()
    model = "/mnt/pasindu_drive/semface/weights/mediapipe/face_landmarker.task"
    for b in a.benches:
        t0 = time.time()
        r = GAGAvatarRenderer(device="cuda:0", fp16=True, track_cache=b / "track.pt"); r.load()
        tracked, _, cached = r.track(cv2.cvtColor(cv2.imread(str(b / "ref.png")), cv2.COLOR_BGR2RGB))
        shape = r.build_from_tracked(tracked).state["shape"].float()
        pose = np.asarray(torch.as_tensor(tracked["posecode"]).float().cpu()).reshape(-1)
        photo_exp = np.asarray(torch.as_tensor(tracked["expcode"]).float().cpu()).reshape(-1)[:100]
        lmk = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model), running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1))
        cj = json.loads((b / "cross.json").read_text()) if (b / "cross.json").is_file() else None
        clip = a.driver_root / cj["driver"] / "clip.mp4" if cj else b / "clip.mp4"
        cap = cv2.VideoCapture(str(clip)); pts = []
        i = 0
        while True:
            ok, f = cap.read()
            if not ok or (cj and i > max(cj["driver_frames"])):
                break
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 40))
            h, w = f.shape[:2]
            pts.append(np.array([(q.x * w, q.y * h, q.z * w) for q in res.face_landmarks[0]]) if res.face_landmarks else None)
            i += 1
        lmk.close()

        def image_pts(png):                               # IMAGE-mode landmarks of one still (ref.png = clip frame 0)
            img = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model), num_faces=1))
            rgb = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
            res = img.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)); img.close()
            h, w = rgb.shape[:2]
            return np.array([(q.x * w, q.y * h, q.z * w) for q in res.face_landmarks[0]]) if res.face_landmarks else None

        # (29 Dec) VIDEO mode can miss frame 0 (one VFHQ clip); ref.png is that same frame, so fall back to it in IMAGE mode
        if pts and pts[0] is None:
            pts[0] = image_pts(clip.parent / "ref.png")
            print(f"{clip.parent.name}: frame 0 missed in video mode, IMAGE-mode ref.png used "
                  f"({'found' if pts[0] is not None else 'still none'})", flush=True)
        ref = None
        if cj:                                            # cross: this person's photo; motion = driver frame - driver photo (frame 0)
            ref = pts[0]
            pts = [pts[k] if k < len(pts) else None for k in cj["driver_frames"]]
            photo_pts = image_pts(b / "ref.png")
        else:
            photo_pts = pts[0]
        z = np.load(b / "drive.npz"); ex = z["expression_code"].astype(np.float64)
        prior = ex[:, :100].copy()
        if a.eyefix:
            prior += np.load(b / "eyefix.npz")["exp_delta"][:len(prior)]
        if photo_pts is None or (cj and ref is None):
            print(f"{b.name}: no face on frame 0, skipped", flush=True)
            continue
        fit = ExprFit(r.flame, shape, photo_pts, photo_exp, pose[3:6], lam=a.lam, w_eyes=a.w_eyes, w_brow=a.w_brow)
        err = check_against_full(r.flame, shape, np.vstack([photo_exp, prior[:3]]), np.vstack([pose[3:6], ex[:3, 100:103]]), fit)
        n = min(len(pts), len(prior))
        if a.check_fast:
            fit.prepare_fast(); te, tf, de, dj, same = [], [], [], [], []
            for i in range(n):
                if pts[i] is None:
                    continue
                t1 = time.perf_counter(); e1, j1 = fit(pts[i], prior[i], ref); te.append(time.perf_counter() - t1)
                t1 = time.perf_counter(); e2, j2 = fit.fast(pts[i], prior[i], ref); tf.append(time.perf_counter() - t1)
                de.append(np.abs(e1 - e2).max()); dj.append(abs(j1[0] - j2[0])); same.append(j1[0] == j2[0])
            print(f"{b.name}: fast vs exact over {len(de)} frames: same jaw {100 * np.mean(same):.1f}%, max |jaw diff| "
                  f"{max(dj):.3f} rad, max |expr diff| {max(de):.2e} (median {np.median(de):.1e}); exact "
                  f"{1000 * np.median(te):.2f} ms, fast {1000 * np.median(tf):.2f} ms (P95 {1000 * np.percentile(tf, 95):.2f})", flush=True)
            del r; torch.cuda.empty_cache()
            continue
        E, Jw, ok, merr, ts = prior[:n].astype(np.float32).copy(), ex[:n, 100:103].astype(np.float32).copy(), np.zeros(n, bool), [], []
        for i in range(n):
            if pts[i] is None:
                continue
            t1 = time.perf_counter()
            E[i], Jw[i] = fit(pts[i], prior[i], ref)
            ts.append(time.perf_counter() - t1)
            ok[i] = True; merr.append(fit.last["mouth_err_mm"])
        np.savez_compressed(b / a.out, expression=E, jaw=Jw, fitted=ok, lam=np.float32(a.lam), eyefix=a.eyefix,
                            w_eyes=np.float32(fit.W["eyes"]), w_brow=np.float32(fit.W["brow"]))
        print(f"{b.name}: {ok.sum()}/{n} frames fitted, reduced vs full FLAME max {err:.1e} mm, mouth residual "
              f"{np.mean(merr):.2f} mm, {1000 * np.median(ts):.2f} ms/frame, {time.time() - t0:.0f} s", flush=True)
        del r; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
