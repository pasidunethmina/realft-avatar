"""Extend 37 camera-space FLAME controls with eight samples around each lid."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

BASE = [71, 577, 1087, 1264, 1298, 1726, 1891, 1966, 2629, 2965, 3044, 3206, 3209, 3229, 3258, 3322, 3360, 3525, 3599, 3755, 4861, 2806, 2947, 1791, 2891, 3514, 1690, 1865, 1835, 2786, 1657, 2931, 2904, 1696, 3921, 2812, 1665]
ASSET = Path("/mnt/pasindu_drive/semface/third_party/GAGAvatar/assets/FLAME_with_eye.pt")


@lru_cache(maxsize=1)
def eyelid_basis():
    # Fit identity from the neutral 37 points. This linear estimate uses only
    # the local expression blendshapes for eyelids, without eyeball skinning.
    data = torch.load(ASSET, map_location="cpu", weights_only=True)["flame_model"]
    template = data["v_template"].numpy().astype(np.float64) * 5
    directions = data["shapedirs"].numpy().astype(np.float64) * 5
    selected = []
    for ring in ([2452,2471,2276,2360], [1292,1217,999,827]):
        points = template[ring]
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            for sample in (a, (a+b)/2):
                distance = np.linalg.norm(template-sample, axis=1)
                distance[BASE + selected] = np.inf
                distance[data["weights"].numpy()[:,3:].sum(1) > .2] = np.inf
                selected.append(int(distance.argmin()))
    base = template[BASE]
    centered = directions[BASE,:,:300]
    centered = (centered - centered.mean(0)).reshape(-1,300)
    # Regularize the underdetermined shape fit, precompute its 16-point output.
    transform = np.linalg.solve(centered @ centered.T + 1e-6*np.eye(len(centered)),
                                centered @ directions[selected,:,:300].reshape(-1,300).T)
    return base, template[selected], transform, directions[selected,:,300:400], selected


def extend_eyes(source, rotation_source, rotation, expression):
    if source.shape != (1,37,3) or expression.shape != (len(rotation),100):
        raise ValueError("eyelid extension requires 37 reference points and 100 expression coefficients")
    base, neutral, transform, directions, _ = eyelid_basis()
    canonical = source[0] @ rotation_source[0]
    difference = canonical - base
    translation = difference.mean(0) @ rotation_source[0].T
    rest = neutral + ((difference - difference.mean(0)).reshape(-1) @ transform).reshape(16,3)
    driven = rest + np.einsum("ne,kce->nkc", expression, directions)
    return ((rest @ rotation_source[0].T + translation)[None].astype(np.float32),
            (driven @ rotation.transpose(0,2,1) + translation).astype(np.float32))


def extend_sample(meta):
    neutral, driven = extend_eyes(meta["kp_source"], meta["rot_source"],
                                  meta["rotation"], meta["expression"][:, :100])
    meta["kp_source"] = np.concatenate((meta["kp_source"], neutral), axis=1)
    meta["keypoints"] = np.concatenate((meta["keypoints"], driven), axis=1)
