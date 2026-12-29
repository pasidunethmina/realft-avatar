# coding: utf-8
"""Live lip retargeting for RealFT Call: tools/lip_retarget.py, one frame at a time (29 Dec 2026).

The sender's FLAME codes carry only about three quarters of the real mouth opening, so the drawn mouth opens too
little to lip-read. Offline, tools/lip_retarget.py fixes that per frame (the final system's sender lip fix); this is
the same rule for a live call, where each frame is corrected as it arrives:

    target(t) = p10(A_flame_seen) + (A_real(t) - p10(A_real_seen))

A = inner-lip opening / inner-lip width in 3D, measured on the sender's MediaPipe landmarks (13, 14, 78, 308; the
browser sends it as 2 extra bytes per motion packet) and on the FLAME mesh's landmarks (62, 66, 60, 64).
p10 = the 10th percentile over the frames seen so far (here: the last WINDOW seconds). Only the jaw angle changes,
and the jaw never closes past shut. Same jaw grid and the same pick (closest aperture) as the offline tool; the only
difference is the start: the first seconds use what has been seen so far (offline, the first 2 s used the first 2 s).

Speed: FLAME is evaluated only at the 12 lip vertices the 4 landmarks need, on the CPU: GAGAvatar's lbs() on a
reduced model: those vertices plus 5 virtual vertices placed at the joints (J = J_regressor . v_shaped is linear in
the blend shapes, so the joints become vertices with their own template and blend shapes). The person's shape is
folded into the template once, and apertures() writes lbs() out in numpy so the 49 jaw angles share
everything that does not depend on the jaw. Checked against the full FLAME in check_against_full().
"""
import bisect
from collections import deque

import numpy as np
import torch

GRID = np.round(np.arange(-0.08, 0.4001, 0.01), 3)      # jaw-angle changes tried, radians (as tools/lip_retarget.py)
I0 = int(np.argmin(np.abs(GRID)))
LIPS = [62, 66, 60, 64]                  # FLAME landmarks: upper and lower inner lip, inner corners
NO_APERTURE = 0xFFFF                     # the motion packet's u16 when the sender saw no face


def aperture_u16(ap):
    """sender side (for tests): A -> the packet's u16"""
    return NO_APERTURE if not np.isfinite(ap) else int(np.clip(round(ap * 10000.0), 0, NO_APERTURE - 1))


def aperture_from_u16(v):
    return float("nan") if v == NO_APERTURE else v / 10000.0


def aperture_mp(landmarks, w, h):
    """A from MediaPipe face landmarks (N x 3, normalised x, y, z), as tools/lip_retarget.py measures it"""
    p = np.asarray(landmarks, np.float64)[:, :3] * (w, h, w)
    return float(np.linalg.norm(p[13] - p[14]) / max(np.linalg.norm(p[78] - p[308]), 1e-6))


class RunningP10:
    """the 10th percentile (numpy's default linear interpolation) of the last n values, kept sorted: ~10 us a frame
    instead of ~300 us for np.percentile over a 3600-long history"""

    def __init__(self, n):
        self.q, self.s = deque(), []
        self.n = n

    def add(self, x):
        self.q.append(x)
        bisect.insort(self.s, x)
        if len(self.q) > self.n:
            del self.s[bisect.bisect_left(self.s, self.q.popleft())]

    def __len__(self):
        return len(self.s)

    def value(self):
        i = 0.1 * (len(self.s) - 1)
        lo = int(i)
        hi = min(lo + 1, len(self.s) - 1)
        return self.s[lo] + (i - lo) * (self.s[hi] - self.s[lo])


def _rodrigues(v):
    """batch_rodrigues of GAGAvatar's lbs.py, in numpy (n x 3 axis-angle -> n x 3 x 3)"""
    v = np.asarray(v, np.float64)
    ang = np.linalg.norm(v + 1e-8, axis=1, keepdims=True)
    d = v / ang
    c, s = np.cos(ang)[:, :, None], np.sin(ang)[:, :, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -d[:, 2], d[:, 1], d[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -d[:, 0], -d[:, 1], d[:, 0]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class LiveLipFix:
    """One per person. __call__(expression, jaw_pose, eye_pose, real_aperture) -> the corrected jaw_pose."""

    WINDOW = 120.0        # seconds of history for the neutral levels

    @torch.inference_mode()
    def __init__(self, flame, shape, fps=30.0):
        from gagavatar.libs.flame_model.lbs import lbs
        self.lbs = lbs
        f = lambda t: t.detach().float().cpu()                                    # noqa: E731
        tri = f(flame.faces_tensor[flame.full_lmk_faces_idx.reshape(-1)]).long()[LIPS]           # 4 x 3
        self.bw = f(flame.full_lmk_bary_coords.reshape(-1, 3))[LIPS]                             # 4 x 3
        vid, local = torch.unique(tri.reshape(-1), return_inverse=True)
        self.tri, m = local.reshape(4, 3), len(vid)
        vt, sd, jr = f(flame.v_template), f(flame.shapedirs), f(flame.J_regressor)               # V x 3, V x 3 x NB, J x V
        nj, ns = jr.shape[0], sd.shape[2] - 100                                                    # 5 joints; 300 shape + 100 expression
        vt_sub = torch.cat([vt[vid], jr @ vt])                                                     # lip vertices, then joints
        sd_sub = torch.cat([sd[vid], torch.einsum("jv,vcn->jcn", jr, sd)])
        beta = f(shape).reshape(-1)[:ns]
        self.vt = (vt_sub + sd_sub[:, :, :ns] @ beta)[None]                                        # the person's shape folded in
        self.sd = sd_sub[:, :, ns:].contiguous()                                                   # expression blend shapes
        pd = f(flame.posedirs).reshape(f(flame.posedirs).shape[0], -1, 3)                          # P x V x 3
        self.pd = torch.cat([pd[:, vid], torch.zeros(pd.shape[0], nj, 3)], 1).reshape(pd.shape[0], -1)
        self.jr = torch.cat([torch.zeros(nj, m), torch.eye(nj)], 1)
        self.w = torch.cat([f(flame.lbs_weights)[vid], torch.eye(nj)])
        self.parents = flame.parents.detach().cpu()
        self.grid = torch.tensor(GRID, dtype=torch.float32)
        # numpy copies for the fast path (apertures): float64, the jaw grid done in one vectorised pass
        self.m = m
        self.vt_np = self.vt[0].double().numpy()
        self.sd_np = self.sd.double().numpy()
        self.pd_np = self.pd.double().numpy()
        self.w_np = self.w[:m].double().numpy()
        self.tri_np, self.bw_np = self.tri.numpy(), self.bw.double().numpy()
        self.par = [int(x) for x in self.parents]
        assert self.par == [-1, 0, 1, 1, 1] and self.pd_np.shape[0] == 36, (self.par, self.pd_np.shape)   # FLAME: global, neck, jaw, eyes
        self.pd_lip = np.ascontiguousarray(self.pd_np[:, :m * 3])
        n = int(self.WINDOW * fps)
        self.real, self.flame = RunningP10(n), RunningP10(n)
        self.last = None                  # (target, A_flame at no change, A_flame after, jaw delta) for logging

    def apertures(self, expression, jaw, eye):
        """A_flame for every jaw change in GRID: GAGAvatar's lbs() written out in numpy for the 12 lip vertices.
        With the global and neck rotations at zero (as offline), every joint's transform is [R_k | J_k - R_k J_k], so
        a vertex goes to  sum_k w_k (R_k (v_posed - J_k) + J_k);  only the jaw's R and pose correctives vary over the
        grid. Same result as apertures_lbs() and the full FLAME (check_against_full)."""
        k, m, I = len(GRID), self.m, np.eye(3)
        e = np.asarray(expression, np.float64).reshape(-1)[:self.sd_np.shape[2]]
        vs = self.vt_np + self.sd_np @ e                                     # shaped vertices; the last 5 are the joints
        J = vs[m:]
        jaw = np.asarray(jaw, np.float64).reshape(3)
        jaws = np.repeat(jaw[None], k, 0)
        jaws[:, 0] = np.maximum(jaw[0] + GRID, min(jaw[0], 0.0))             # never past shut
        R = _rodrigues(np.concatenate([jaws, np.asarray(eye, np.float64).reshape(2, 3)]))
        Rj, Rl, Rr = R[:k], R[k], R[k + 1]
        off = (Rj - I).reshape(k, 9) @ self.pd_lip[9:18] + np.concatenate([(Rl - I).ravel(), (Rr - I).ravel()]) @ self.pd_lip[18:36]
        vp = vs[:m] + off.reshape(k, m, 3)                                   # posed lip vertices (neck feature is zero)
        w = self.w_np
        v = (w[:, 0] + w[:, 1])[None, :, None] * vp
        v += w[:, 2][None, :, None] * ((vp - J[2]) @ Rj.transpose(0, 2, 1) + J[2])
        v += w[:, 3][None, :, None] * ((vp - J[3]) @ Rl.T + J[3]) + w[:, 4][None, :, None] * ((vp - J[4]) @ Rr.T + J[4])
        lm = (v[:, self.tri_np] * self.bw_np[None, :, :, None]).sum(2)
        return np.linalg.norm(lm[:, 0] - lm[:, 1], axis=-1) / np.maximum(np.linalg.norm(lm[:, 2] - lm[:, 3], axis=-1), 1e-6)

    @torch.inference_mode()
    def apertures_lbs(self, expression, jaw, eye):
        """A_flame for every jaw change in GRID (GAGAvatar's own lbs() on the reduced 17-vertex model; slower)"""
        k = len(GRID)
        e = torch.as_tensor(np.asarray(expression, np.float32)).reshape(1, -1)[:, :self.sd.shape[2]].expand(k, -1)
        j = torch.as_tensor(np.asarray(jaw, np.float32)).reshape(1, 3).repeat(k, 1)
        j0 = j[:, 0].clone()
        j[:, 0] = torch.maximum(j0 + self.grid, torch.minimum(j0, torch.zeros_like(j0)))     # never past shut
        eye = torch.as_tensor(np.asarray(eye, np.float32)).reshape(1, 6).expand(k, -1)
        pose = torch.cat([torch.zeros(k, 3), torch.zeros(k, 3), j, eye], 1)                # global, neck, jaw, eyes
        v, _ = self.lbs(e, pose, self.vt.expand(k, -1, -1), self.sd, self.pd, self.jr, self.parents, self.w,
                        dtype=torch.float32, detach_pose_correctives=False)
        lm = (v[:, self.tri] * self.bw[None, :, :, None]).sum(2)                            # k x 4 x 3
        a = (lm[:, 0] - lm[:, 1]).norm(dim=-1) / (lm[:, 2] - lm[:, 3]).norm(dim=-1).clamp_min(1e-6)
        return a.numpy().astype(np.float64)

    def __call__(self, expression, jaw, eye, real):
        jaw = np.asarray(jaw, np.float32).reshape(3)
        if real is None or not np.isfinite(real):
            return jaw
        a = self.apertures(expression, jaw, eye)
        self.real.add(float(real))
        self.flame.add(float(a[I0]))
        target = self.flame.value() + (real - self.real.value())
        k = int(np.argmin(np.abs(a - target)))
        out = jaw.copy()
        out[0] = max(jaw[0] + GRID[k], min(jaw[0], 0.0))
        self.last = (float(target), float(a[I0]), float(a[k]), float(GRID[k]))
        return out


@torch.inference_mode()
def check_against_full(flame, shape, expression, jaw, eye):
    """max abs difference between the reduced CPU apertures and the full FLAME forward (as tools/lip_retarget.py)"""
    fix = LiveLipFix(flame, shape)
    a = fix.apertures(expression, jaw, eye)
    a_lbs = fix.apertures_lbs(expression, jaw, eye)
    k, dev = len(GRID), flame.faces_tensor.device
    e = torch.as_tensor(np.asarray(expression, np.float32), device=dev).reshape(1, -1).expand(k, -1)
    j = torch.as_tensor(np.asarray(jaw, np.float32), device=dev).reshape(1, 3).repeat(k, 1)
    g = torch.tensor(GRID, dtype=torch.float32, device=dev)
    j[:, 0] = torch.maximum(j[:, 0] + g, torch.minimum(j[:, 0], torch.zeros_like(j[:, 0])))
    pts = flame(shape_params=shape.reshape(1, -1).float().to(dev).expand(k, -1), pose_params=torch.cat([torch.zeros_like(j), j], -1),
                expression_params=e, eye_pose_params=torch.as_tensor(np.asarray(eye, np.float32), device=dev).reshape(1, 6).expand(k, -1))
    pts = pts[0] if isinstance(pts, tuple) else pts
    tri = flame.faces_tensor[flame.full_lmk_faces_idx.reshape(-1)].long()[LIPS]
    bw = flame.full_lmk_bary_coords.reshape(-1, 3)[LIPS].float()
    lm = (pts.float()[:, tri] * bw[None, :, :, None]).sum(2)
    full = ((lm[:, 0] - lm[:, 1]).norm(dim=-1) / (lm[:, 2] - lm[:, 3]).norm(dim=-1)).cpu().numpy()
    return float(np.abs(a - full).max()), float(np.abs(a_lbs - full).max()), float(np.abs(full).max())
