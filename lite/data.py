# coding: utf-8
"""
Datasets for training the lightweight receiver.

On-disk layout (produced by tools/teacher_pass.py)
--------------------------------------------------
    <root>/clips/<video_id>/frames/000000.jpg          real 256x256 crops, shared
    <root>/clips/<video_id>/pairs/src0000/motion.npz    composed keypoints for this source
    <root>/clips/<video_id>/pairs/src0000/teacher/000123.jpg   LivePortrait's render

Why it is organised by *source*: a teacher render depends on the (source, driving)
PAIR, not on the driving frame alone, so rendering every pair would be O(N^2) per
clip. Instead each clip gets a few chosen source frames (`--sources-per-clip`), and
for each source the teacher renders every driving frame against it -- O(N) per
source. This also matches how a call actually works: one reference portrait, many
driving frames.

`motion.npz` holds what the student consumes, already composed by LivePortrait's own
receiver equations (see tools/teacher_pass.py):

    x_s (21,3)  R_s (3,3)  scale_s (1,)          the source, once
    x_d (N,21,3)  R_d (N,3,3)  scale_d (N,)      per driving frame
    driving_idx (N,)                             which frame each row refers to

Storing the composed values rather than raw `kp_info` keeps the stitching network and
the lip-normalisation out of the training loop, so training sees exactly the numbers a
real receiver would hand the renderer. It costs ~290 bytes per frame.
"""

import json
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# splitting
# ---------------------------------------------------------------------------
def split_videos(video_ids: Sequence[str], val_fraction=0.05, seed=1234):
    """Deterministic split BY VIDEO, never by frame.

    Splitting by frame would put frames of the same person (often adjacent frames of
    the same clip) on both sides, so validation would measure memorisation. Sorting
    first makes the split independent of directory order.
    """
    ids = sorted(video_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction))) if ids else 0
    val = sorted(ids[:n_val])
    train = sorted(ids[n_val:])
    return train, val


# ---------------------------------------------------------------------------
# real data
# ---------------------------------------------------------------------------
@dataclass
class PairIndex:
    video: str
    source_dir: str          # .../pairs/src0000
    frames_dir: str          # .../frames
    row: int                 # row in motion.npz
    driving_idx: int


class LitePairDataset(Dataset):
    """(source image, driving frame, teacher render, composed keypoints) tuples."""

    def __init__(self, root, videos=None, image_size=256, target_size=None,
                 use_teacher=True, max_pairs_per_source=None, color_jitter=0.0):
        self.root = root
        self.image_size = image_size
        # The source is always encoded at 256 (SourceEncoder's pyramid is built for it),
        # but the TARGET can be 512 when training the optional 512 head (stage 3). Crops
        # are stored at 512 (LivePortrait's own CropConfig.dsize), so both are available.
        self.target_size = target_size or image_size
        self.use_teacher = use_teacher
        self.color_jitter = color_jitter
        self._cache = {}

        clips_dir = os.path.join(root, "clips")
        if not os.path.isdir(clips_dir):
            raise FileNotFoundError(
                f"no clips directory at {clips_dir}. Run tools/teacher_pass.py first, "
                f"or use SyntheticPairDataset for a smoke test.")

        available = sorted(d for d in os.listdir(clips_dir)
                           if os.path.isdir(os.path.join(clips_dir, d)))
        if videos is not None:
            wanted = set(videos)
            available = [v for v in available if v in wanted]

        self.index: List[PairIndex] = []
        for vid in available:
            frames_dir = os.path.join(clips_dir, vid, "frames")
            pairs_dir = os.path.join(clips_dir, vid, "pairs")
            if not os.path.isdir(pairs_dir):
                continue
            for src in sorted(os.listdir(pairs_dir)):
                src_dir = os.path.join(pairs_dir, src)
                npz = os.path.join(src_dir, "motion.npz")
                if not os.path.isfile(npz):
                    continue
                with np.load(npz) as d:
                    n = int(d["x_d"].shape[0])
                    driving_idx = d["driving_idx"].astype(np.int64)
                rows = range(n)
                if max_pairs_per_source is not None and n > max_pairs_per_source:
                    step = max(1, n // max_pairs_per_source)
                    rows = range(0, n, step)
                for r in rows:
                    self.index.append(
                        PairIndex(vid, src_dir, frames_dir, r, int(driving_idx[r])))

        if not self.index:
            raise RuntimeError(f"found no (source, driving) pairs under {clips_dir}")

    def __len__(self):
        return len(self.index)

    def _motion(self, source_dir):
        """Cache the small npz per source; it is a few hundred kB at most."""
        if source_dir not in self._cache:
            with np.load(os.path.join(source_dir, "motion.npz")) as d:
                self._cache[source_dir] = {k: d[k] for k in d.files}
        return self._cache[source_dir]

    def _read_image(self, path, size):
        if cv2 is None:
            raise ImportError("opencv is required to read training images")
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        if bgr.shape[0] != size:
            interp = cv2.INTER_AREA if bgr.shape[0] > size else cv2.INTER_CUBIC
            bgr = cv2.resize(bgr, (size, size), interpolation=interp)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    def __getitem__(self, i):
        it = self.index[i]
        m = self._motion(it.source_dir)

        source = self._read_image(os.path.join(it.source_dir, "source.jpg"),
                                  self.image_size)
        driving = self._read_image(os.path.join(it.frames_dir, f"{it.driving_idx:06d}.jpg"),
                                   self.target_size)

        sample = {
            "source": source,
            "driving": driving,
            "x_s": torch.from_numpy(m["x_s"]).float(),
            "x_d": torch.from_numpy(m["x_d"][it.row]).float(),
            "R_s": torch.from_numpy(m["R_s"]).float(),
            "R_d": torch.from_numpy(m["R_d"][it.row]).float(),
            "scale_s": torch.from_numpy(np.atleast_1d(m["scale_s"])).float().reshape(1),
            "scale_d": torch.from_numpy(np.atleast_1d(m["scale_d"][it.row])).float().reshape(1),
            "video": it.video,
        }

        if self.use_teacher:
            tp = os.path.join(it.source_dir, "teacher", f"{it.driving_idx:06d}.jpg")
            if os.path.isfile(tp):
                sample["teacher"] = self._read_image(tp, self.target_size)

        if self.color_jitter > 0:
            # Same gain on source and driving: a call shows one camera, so the pair
            # shares its exposure. Jittering them independently would teach the model
            # to recolour, which is not its job.
            g = 1.0 + random.uniform(-self.color_jitter, self.color_jitter)
            sample["source"] = (sample["source"] * g).clamp(0, 1)
            sample["driving"] = (sample["driving"] * g).clamp(0, 1)
            if "teacher" in sample:
                sample["teacher"] = (sample["teacher"] * g).clamp(0, 1)

        return sample


# ---------------------------------------------------------------------------
# synthetic data, for smoke tests without any dataset
# ---------------------------------------------------------------------------
class SyntheticPairDataset(Dataset):
    """Geometrically plausible fake pairs: lets the whole training loop run offline.

    The images are random smooth blobs, not faces, so loss values are meaningless.
    What this does exercise is every shape, dtype and code path in the loop --
    dataloader, AMP, losses, backward, optimiser, checkpointing, validation -- which
    is what a smoke test is for.

    Keypoints are drawn in the range LivePortrait actually produces and the poses are
    real rotation matrices, so the geometry code gets valid input rather than noise.
    """

    def __init__(self, length=64, image_size=256, target_size=None, num_kp=21,
                 with_teacher=True, seed=0):
        self.length = length
        self.image_size = image_size
        self.target_size = target_size or image_size
        self.num_kp = num_kp
        self.with_teacher = with_teacher
        self.seed = seed

    def __len__(self):
        return self.length

    @staticmethod
    def _rotation(gen):
        """A real rotation matrix from random Euler angles, degrees like LivePortrait."""
        ang = (torch.rand(3, generator=gen) * 2 - 1) * torch.tensor([20.0, 30.0, 15.0])
        p, y, r = (ang * torch.pi / 180).tolist()
        cx, sx = np.cos(p), np.sin(p)
        cy, sy = np.cos(y), np.sin(y)
        cz, sz = np.cos(r), np.sin(r)
        Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
        Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
        Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
        return (Rz @ Ry @ Rx).T.contiguous()      # transposed, as get_rotation_matrix returns

    def _image(self, gen, size=None):
        """A smooth random image: low-resolution noise upsampled, so it has gradients
        at every scale instead of per-pixel noise the model could never fit."""
        small = torch.rand(3, 16, 16, generator=gen)
        return torch.nn.functional.interpolate(
            small.unsqueeze(0), size=(size or self.image_size,) * 2,
            mode="bilinear", align_corners=False).squeeze(0).clamp(0, 1)

    def __getitem__(self, i):
        gen = torch.Generator().manual_seed(self.seed * 100003 + i)
        x_s = torch.rand(self.num_kp, 3, generator=gen) * 1.6 - 0.8
        # the driving keypoints are the source plus a small motion, as within one clip
        x_d = x_s + (torch.rand(self.num_kp, 3, generator=gen) * 2 - 1) * 0.08
        sample = {
            "source": self._image(gen, self.image_size),
            "driving": self._image(gen, self.target_size),
            "x_s": x_s,
            "x_d": x_d,
            "R_s": self._rotation(gen),
            "R_d": self._rotation(gen),
            "scale_s": torch.rand(1, generator=gen) * 0.4 + 0.9,
            "scale_d": torch.rand(1, generator=gen) * 0.4 + 0.9,
            "video": f"synthetic{i % 4:02d}",
        }
        if self.with_teacher:
            sample["teacher"] = self._image(gen, self.target_size)
        return sample


# ---------------------------------------------------------------------------
def build_datasets(root=None, image_size=256, target_size=None, val_fraction=0.05,
                   synthetic=False, synthetic_len=64, max_pairs_per_source=None,
                   color_jitter=0.0, seed=1234):
    """Returns (train_dataset, val_dataset, info_dict)."""
    if synthetic or root is None:
        train = SyntheticPairDataset(length=synthetic_len, image_size=image_size,
                                     target_size=target_size, seed=seed)
        val = SyntheticPairDataset(length=max(8, synthetic_len // 8),
                                   image_size=image_size, target_size=target_size,
                                   seed=seed + 1)
        return train, val, {"synthetic": True, "train_videos": 0, "val_videos": 0}

    clips_dir = os.path.join(root, "clips")
    videos = sorted(d for d in os.listdir(clips_dir)
                    if os.path.isdir(os.path.join(clips_dir, d)))
    train_ids, val_ids = split_videos(videos, val_fraction=val_fraction, seed=seed)

    train = LitePairDataset(root, videos=train_ids, image_size=image_size,
                            target_size=target_size,
                            max_pairs_per_source=max_pairs_per_source,
                            color_jitter=color_jitter)
    val = LitePairDataset(root, videos=val_ids, image_size=image_size,
                          target_size=target_size,
                          max_pairs_per_source=max_pairs_per_source)
    info = {
        "synthetic": False,
        "train_videos": len(train_ids),
        "val_videos": len(val_ids),
        "train_pairs": len(train),
        "val_pairs": len(val),
        "val_video_ids": val_ids,
    }
    # record the split so evaluation can never accidentally train on held-out video
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "split.json"), "w") as f:
        json.dump({"train": train_ids, "val": val_ids, "seed": seed}, f, indent=2)
    return train, val, info


def collate(batch):
    """Default collate plus keeping `video` as a list of strings."""
    out = {}
    for k in batch[0]:
        if k == "video":
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out
