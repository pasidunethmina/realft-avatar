"""Build real-frame score tables and contact sheets for the synthetic sweeps."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("lightweight", "personal", "gagavatar", "semface", "sparse")


def contact_sheet(folder):
    labels = ("lightweight", "gagavatar", "semface", "sparse")
    angles = (-90, -60, -30, 0, 30, 60, 90)
    frames = {(angle + 90) // 5: col for col, angle in enumerate(angles)}
    size, title = 176, 26
    sheet = np.full((len(labels) * (size + title), len(angles) * size, 3), 24, np.uint8)
    for row, name in enumerate(labels):
        cap = cv2.VideoCapture(str(folder / f"sweep-{name}.avi"))
        try:
            for idx in range(37):
                ok, frame = cap.read()
                if not ok or frame.shape != (512, 512, 3):
                    raise ValueError(f"Invalid sweep {folder} {name} {idx}")
                if idx in frames:
                    col = frames[idx]
                    x, y = col * size, row * (title + size)
                    sheet[y + title:y + title + size, x:x + size] = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
                    cv2.putText(sheet, f"{name} {angles[col]:+d}", (x + 5, y + 17),
                                cv2.FONT_HERSHEY_SIMPLEX, .46, (240,240,240), 1, cv2.LINE_AA)
            if cap.read()[0]:
                raise ValueError("Unexpected extra sweep frame")
        finally:
            cap.release()
    if not cv2.imwrite(str(folder / "sweep.png"), sheet):
        raise ValueError("Could not save sweep contact sheet")


def main():
    print("# Wide yaw benchmark pilot\n")
    print("Real photographs provide the reconstruction targets below. The sweep images use synthetic camera rotations and have no photographic target.\n")
    print("| Clip | Signed yaw band | Frames | Model | DISTS | LPIPS |")
    print("|---|---|---:|---|---:|---:|")
    for clip in ("matric_comparison", "my_video2"):
        folder = ROOT / clip
        scores = json.loads((folder / "real-scores.json").read_text())
        for band, row in scores.items():
            if not row["n"]:
                print(f"| {clip} | {band} | 0 | — | — | — |")
                continue
            for model in MODELS:
                pair = row[model]
                print(f"| {clip} | {band} | {row['n']} | {model} | {pair['dists']:.5f} | {pair['lpips']:.5f} |")
        contact_sheet(folder)
    print("\nThe sparse arm retains all FLAME anchors and the highest-opacity static splats from the existing avatar, up to 50,000 total. It uses the same SemFace refiner as the full-density SemFace arm. This tests a splat budget with existing geometry.\n")
    print("| Clip | Original splats | Sparse splats |\n|---|---:|---:|")
    for clip in ("matric_comparison", "my_video2"):
        data = json.loads((ROOT / clip / "render.json").read_text())
        print(f"| {clip} | {data['full']:,} | {data['sparse']:,} |")


if __name__ == "__main__":
    main()
