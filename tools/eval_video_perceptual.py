"""Score paired aligned renders against real photographs with DISTS and LPIPS."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import lpips
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lite.third_party.dists import DISTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--render", action="append", required=True, metavar="LABEL=VIDEO")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--profiles", action="store_true",
                        help="score all eligible side-view frames and report signed yaw bands")
    args = parser.parse_args()
    with np.load(args.aligned / "params.npz") as metadata:
        frames = metadata["source_frame"].astype(int)
    with np.load(args.drive) as drive:
        yaw = drive["pose"][frames, 0]
        valid = drive["face"][frames]
        if args.profiles:
            valid = valid & (np.abs(yaw) >= 17)
        else:
            yaw = np.abs(yaw)
    if np.any(np.diff(frames) <= 0):
        parser.error("aligned source frames must be strictly increasing")
    labels = dict(entry.split("=", 1) for entry in args.render)
    captures = {name: cv2.VideoCapture(path) for name, path in labels.items()}
    device = torch.device("cuda:0")
    dists = DISTS().to(device).eval()
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []

    def tensor(images):
        return torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float() / 255

    try:
        if not all(cap.isOpened() for cap in captures.values()):
            raise ValueError("Could not open all renders")
        position = -1
        with torch.inference_mode():
            for index in np.flatnonzero(valid)[::1 if args.profiles else 5]:
                frame = frames[index]
                for cap in captures.values():
                    for _ in range(frame - position - 1):
                        if not cap.grab():
                            raise ValueError(f"render ended before frame {frame}")
                position = frame
                images = [cap.read()[1] for cap in captures.values()]
                target = cv2.imread(str(args.aligned / f"{index:04d}.jpg"))
                mask = cv2.imread(str(args.aligned / f"{index:04d}_mask.png"), 0)
                if any(image is None or image.shape != (512, 512, 3) for image in [target, *images]):
                    raise ValueError(f"missing or invalid RGB frame {frame}")
                if mask is None or mask.shape != (512, 512):
                    raise ValueError(f"missing or invalid mask for frame {frame}")
                if not mask.any():
                    continue
                weight = torch.from_numpy(mask).to(device).float()[None, None] / 255
                prediction = tensor([image[..., ::-1] for image in images]) * weight
                reference = tensor([target[..., ::-1]]).expand_as(prediction) * weight
                ds = dists(prediction, reference, batch_average=False).flatten().tolist()
                ls = lp(2 * prediction - 1, 2 * reference - 1).flatten().tolist()
                rows.append((float(yaw[index]), dict(zip(labels, zip(ds, ls)))))
    finally:
        for cap in captures.values():
            cap.release()
    if not rows:
        raise ValueError("No valid masked frames")
    groups = {}
    if args.profiles:
        bands = [("all_side_views", -181, 181)]
        for lo, hi in ((17, 30), (30, 45), (45, 60), (60, 75), (75, 91)):
            bands.extend(((f"negative_{lo}_{hi}", -hi, -lo),
                          (f"positive_{lo}_{hi}", lo, hi)))
    else:
        bands = [(f"{lo}-{hi}", lo, hi) for lo, hi in ((0, 181), (0, 5), (5, 17), (17, 181))]
    for label, lo, hi in bands:
        subset = [record for angle, record in rows if (lo < angle <= hi if label.startswith("negative_") else lo <= angle < hi)]
        groups[label] = {"n": len(subset), **{
            name: dict(zip(("dists", "lpips"), np.mean([record[name] for record in subset], axis=0).tolist()))
            if subset else None for name in labels
        }}
    args.json.write_text(json.dumps(groups, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
