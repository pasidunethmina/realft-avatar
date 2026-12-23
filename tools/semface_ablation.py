"""Offline replay of SemFace's neutral calibration and sender lip correction."""
import time

import numpy as np

from semface.code.calibration import NeutralCalibration, neutral_frames
from semface.code.channels import MOUTH_ARTICULATION_IDX, MOUTH_EMOTION_IDX
from semface.code.lip_refine import LipRefiner


def sender_variants(blend, pose, face, lips, fps, weights):
    """Fit rest from the first two seconds, then replay the sender update."""
    window = min(len(face), round(2 * fps))
    valid = face[:window] & np.isfinite(lips[:window]).all(axis=(1, 2))
    selected = neutral_frames(pose[:window], blend[:window], valid)
    if len(selected) < 5:
        raise ValueError("SemFace ablation requires five valid lip tracks in the first two seconds")
    calibration = NeutralCalibration.from_frames(blend[selected], lips[selected])
    refiner = LipRefiner.load(weights)
    mouth_channels = [*MOUTH_ARTICULATION_IDX, *MOUTH_EMOTION_IDX]
    rest = calibration.lips.copy()
    calibrated, corrected = blend.copy(), blend.copy()
    correction_ms = []
    for index in np.flatnonzero(face):
        calibrated[index] = calibration.apply(blend[index])
        corrected[index] = calibrated[index]
        if not np.isfinite(lips[index]).all():
            continue
        start = time.perf_counter()
        offset = lips[index] - rest
        if calibrated[index, mouth_channels].max() < 0.1:
            rest += 0.01 * offset
        corrected[index] = refiner(calibrated[index], offset)
        correction_ms.append(1000 * (time.perf_counter() - start))
    return calibrated, corrected, selected, np.asarray(correction_ms)


def source_aperture(landmarks, width, height):
    if landmarks is None:
        return np.full(3, np.nan, dtype=np.float32)
    points = landmarks[:, :2] * (width, height)
    pairs = ((13, 14, 78, 308), (159, 145, 33, 133), (386, 374, 362, 263))
    return np.asarray([
        np.linalg.norm(points[top] - points[bottom]) /
        max(1e-6, np.linalg.norm(points[left] - points[right]))
        for top, bottom, left, right in pairs
    ], dtype=np.float32)
