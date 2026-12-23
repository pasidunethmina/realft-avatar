# coding: utf-8
"""Train a splat refiner with SemFace's exact recipe, optionally on a SPARSE splat.

This is the v6 baseline: a light 3D receiver = GAGAvatar's Gaussian splat (pruned)
+ a small refiner, against which this project's own contributions are measured.

It runs the teammate's training script (`train/refiner/train.py`, imported
READ-ONLY, never modified) with every one of its options, and adds one:

    --sparse-budget N   keep every FLAME-anchored Gaussian plus the N - 5023
                        highest-opacity static ones (files/profile-benchmark/
                        render.py, sparse_avatar). 0 = full splat, i.e. exactly
                        SemFace's recipe.

With a budget, the STUDENT sees the sparse splat's features, while the TARGET is
GAGAvatar's own refiner applied to the FULL splat at the same pose: the student
learns to make up for the pruning, not to copy a pruned teacher.

Everything is written where the arguments say (pass absolute --run-dir, --out and
--tracked-dir outside the SemFace tree); nothing is written into SemFace's tree.

    CUDA_VISIBLE_DEVICES=1 /mnt/pasindu_drive/semface/.venv-train/bin/python -I \\
        tools/train_splat_refiner.py --sparse-budget 50000 \\
        --refs --refs-from-tracked /mnt/pasindu_drive/semface_data/refiner_tracked/train \\
        --holdout-from-tracked /mnt/pasindu_drive/semface_data/refiner_tracked/holdout \\
        --pairs /mnt/pasindu_drive/semface/outputs/refiner/server_seed/flame_codes_v2.npz \\
        --run-dir ~/lite_runs/splat_refiner/sparse50k --out ~/lite_runs/splat_refiner/sparse50k/student.pt \\
        --tracked-dir ~/lite_runs/splat_refiner/tracked --steps 20000 --batch 8 \\
        --buffer 256 --buffer-device cuda --fresh 4 --teacher-chunk 4
"""
import os
import sys
from copy import copy
from pathlib import Path

SEM = Path("/mnt/pasindu_drive/semface")
sys.path[:0] = [str(SEM), str(SEM / "third_party/diff-gaussian-rasterization-32d/build/"
                                    "lib.linux-x86_64-cpython-311")]
os.environ.setdefault("HF_HOME", "/mnt/pasindu_drive/semface_hf")

import torch  # noqa: E402

import train.refiner.data as D  # noqa: E402   (teammate's code, read-only)
import train.refiner.train as T  # noqa: E402

N_FLAME_VERTS = 5023


def sparse_index(avatar, budget):
    """Every moving FLAME vertex plus the strongest static splats, in source order
    (same rule as files/profile-benchmark/render.py)."""
    opacity = avatar.state["gs"]["opacities"][0, N_FLAME_VERTS:, 0]
    count = min(budget - N_FLAME_VERTS, len(opacity))
    idx = (torch.topk(opacity.float(), count).indices + N_FLAME_VERTS).sort().values
    return torch.cat((torch.arange(N_FLAME_VERTS, device=idx.device), idx))


def sparse_avatar(avatar, budget, idx=None):
    idx = sparse_index(avatar, budget) if idx is None else idx
    gs = avatar.state["gs"]
    out = copy(avatar)
    # Per-avatar render caches must not be shared: xyz_buf is sized to the
    # Gaussian count (sharing it was an illegal memory access in the rasterizer).
    state = {k: v for k, v in avatar.state.items()
             if k not in ("xyz_buf", "_last_gs", "_last_cam", "last")}
    out.state = dict(state, gs={k: v.index_select(1, idx.to(v.device)) for k, v in gs.items()})
    out.meta = dict(avatar.meta, n_sparse=int(len(idx)))
    return out


class SparseDistillSource(D.DistillSource):
    """(sparse features, teacher(full features)) pairs at the same avatar, code and pose."""
    budget = 0

    def _sparse(self, i, avatar):
        # The bank hands out a fresh Avatar per call (Gaussians copied to the GPU),
        # so cache only the pruning index, per bank entry, on the CPU. (Keying a
        # cache on id(avatar) both leaked GPU memory and could mix identities.)
        cache = self.__dict__.setdefault("_idx", {})
        if i not in cache:
            cache[i] = sparse_index(avatar, self.budget).cpu()
        return sparse_avatar(avatar, self.budget, cache[i])

    @torch.no_grad()
    def _pairs(self, n, rng, split, avatar_index):
        xs, fulls = [], []
        for _ in range(n):
            # Same RNG draw as bank.pick(), so the sample stream matches the full arm.
            i = int(rng.integers(len(self.bank))) if avatar_index is None else avatar_index
            avatar = self.bank.get(i)
            params = self.sampler.sample(rng, split)
            sparse = self._sparse(i, avatar)
            # The renderer smooths the forehead over successive renders (state
            # "upper"). Start the sparse render from the full avatar's state so
            # input and target get the identical forehead, then render the full.
            sparse.state["upper"] = avatar.state.get("upper")
            xs.append(self.renderer.render_features(sparse, params))
            fulls.append(self.renderer.render_features(avatar, params))
            del sparse, avatar
        return torch.cat(xs).half(), torch.cat(fulls).half()

    @torch.no_grad()
    def batch(self, n, rng, split="train", avatar_index=None):
        x, full = self._pairs(n, rng, split, avatar_index)
        target = self.teach(full)
        for _ in range(10):
            ok = (torch.isfinite(x).flatten(1).all(1) & torch.isfinite(full).flatten(1).all(1))
            redo = (ok & ~torch.isfinite(target).flatten(1).all(1)).nonzero().flatten()
            if redo.numel():    # fp16 teacher overflow: recompute in fp32, as SemFace does
                self.n_bad["target_fp32"] = self.n_bad.get("target_fp32", 0) + redo.numel()
                target[redo] = self.teacher(full[redo].float(), randomize_noise=False).clamp(0, 1).half()
            bad = (~(ok & torch.isfinite(target).flatten(1).all(1))).nonzero().flatten()
            if bad.numel() == 0:
                break
            self.n_bad["features"] += bad.numel()
            nx, nf = self._pairs(bad.numel(), rng, split, avatar_index)
            x[bad], full[bad] = nx, nf
            target[bad] = self.teach(nf)
        return x, target


def main():
    argv = sys.argv[1:]
    budget = 0
    if "--sparse-budget" in argv:
        i = argv.index("--sparse-budget")
        budget = int(argv[i + 1])
        del argv[i:i + 2]
    for flag in ("--run-dir", "--out", "--tracked-dir"):
        if flag not in argv:
            raise SystemExit(f"pass {flag} explicitly (absolute, outside SemFace's tree)")
        p = Path(os.path.expanduser(argv[argv.index(flag) + 1])).resolve()
        if str(p).startswith(str(SEM)):
            raise SystemExit(f"{flag} {p} is inside SemFace's tree; refusing to write there")
    if budget:
        SparseDistillSource.budget = budget
        T.DistillSource = SparseDistillSource          # used by train.py for train and validation
        print(f"sparse splat: {budget} Gaussians as input, full-splat teacher as target", flush=True)
    return T.main(argv)


if __name__ == "__main__":
    sys.exit(main())
