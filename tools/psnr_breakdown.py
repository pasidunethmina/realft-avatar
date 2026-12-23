"""Diagnostic low-yaw PSNR with oracle alignment and colour corrections."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def metrics(target, prediction, mask, landmarks):
    gray = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    affine = np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(gray(target), gray(prediction), affine, cv2.MOTION_AFFINE,
                             (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-5),
                             np.uint8(mask > .5), 5)
    except cv2.error:
        return None
    h, w = mask.shape
    aligned = cv2.warpAffine(prediction, affine, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    target = target.astype(np.float32)
    aligned = aligned.astype(np.float32)
    inside = mask > .5
    a, b = aligned[inside], target[inside]
    gain = np.clip(((a-a.mean(0))*(b-b.mean(0))).mean(0)/(a.var(0)+1e-6), .7, 1.3)
    corrected = np.clip((aligned-a.mean(0))*gain+b.mean(0), 0, 255)
    regions = np.zeros_like(mask)
    for subset, radius in [(landmarks[:4], 26), (landmarks[4:8], 26), (landmarks[8:16], 33)]:
        for point in subset:
            cv2.circle(regions, tuple(np.int32((point+1)*.5*(w-1))), radius, 1, -1)
    error = (corrected-target)
    low = cv2.GaussianBlur(error, (0,0), 2)
    def mse(diff, weights):
        return float((np.mean(diff**2, axis=2)*weights).sum()/max(weights.sum(),1))
    def psnr(diff):
        return 10*np.log10(255**2/max(mse(diff,mask),1e-8))
    return [psnr(target-prediction), psnr(target-aligned), psnr(error),
            mse(error,mask*regions), mse(error,mask*(1-regions)), mse(error-low,mask), mse(error,mask)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clip", required=True)
    p.add_argument("--root", type=Path, default=Path("/home/pasindu/real_data/testclips"))
    p.add_argument("--render", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(2)
    folder = args.root/"built"/"holdout"/args.clip
    indices = np.load(folder/"params.npz")["source_frame"]
    drive = np.load(args.root/"drives"/(args.clip+".npz"))
    yaw = drive["pose"][:, 0]
    points = drive["face_landmarks"]
    cap = cv2.VideoCapture(str(args.render))
    rows = []
    pos = -1
    count = 0
    for i, frame in enumerate(indices):
        while pos < frame:
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"missing frame {frame}")
            pos += 1
        if abs(yaw[frame]) >= 5:
            continue
        count += 1
        target = cv2.imread(str(folder/f"{i:04d}.jpg"))
        mask = cv2.imread(str(folder/f"{i:04d}_mask.png"),0).astype(np.float32)/255
        row = metrics(target, image, mask, points[frame])
        if row is not None:
            rows.append(row)
    cap.release()
    if not rows:
        raise ValueError("no low-yaw frames with a successful alignment")
    keys = ["raw_db","oracle_affine_db","oracle_affine_color_db","eyes_mouth_mse",
            "other_mse","highpass_mse","total_mse"]
    report = dict(zip(keys,np.mean(rows,axis=0).tolist()))
    report.update(eligible=count,aligned=len(rows))
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(args.clip, report)


if __name__ == "__main__":
    main()
