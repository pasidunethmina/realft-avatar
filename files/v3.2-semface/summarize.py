"""Summarize paired changes and sender timings after the experiment."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
CLIPS = ("my_video", "matric_comparison", "JonKyl_0", "JimRisch_0", "JimRisch_0_blur")
MODELS = ("v28", "blink")
VARIANTS = ("v3d", "v3c_raw", "v3c_cal", "v3c_lips")


def show(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def main():
    reports = {clip: json.loads((ROOT / "scores" / f"{clip}.json").read_text()) for clip in CLIPS}
    lines = [
        "# SemFace sender comparison", "",
        "Mouth aperture and velocity errors use the aligned source crop. "
        "Lag is in source frames. The blur repeat is excluded from the means.", "",
        "| Clip | Model | Drive | Low-yaw PSNR | Lip correlation | Amplitude ratio | Aperture MAE | Velocity MAE | Lag | Blink F1 image-left/right |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for clip, report in reports.items():
        for model in MODELS:
            for variant in VARIANTS:
                name = f"{model}-{variant}"
                motion = report["motion"][name]
                mouth = motion["mouth"]
                metrics = [report["psnr"]["0-5"][name]]
                metrics.extend(mouth[k] for k in ("correlation", "amplitude_ratio", "aperture_mae", "velocity_mae", "lag_frames"))
                blink = "/".join(show(motion[eye]["blink_frame_f1"], 2)
                                 for eye in ("eye_left", "eye_right"))
                values = [show(value) for value in metrics] + [blink]
                lines.append("| " + " | ".join([clip, model, variant, *values]) + " |")

    lines.extend([
        "", "## Mean paired change on four clean clips", "",
        "| Model | Change | Lip correlation | Aperture MAE | Velocity MAE |",
        "|---|---|---:|---:|---:|",
    ])
    for model in MODELS:
        for before, after in zip(VARIANTS, VARIANTS[1:]):
            changes = []
            for metric in ("correlation", "aperture_mae", "velocity_mae"):
                deltas = []
                for clip in CLIPS[:-1]:
                    motion = reports[clip]["motion"]
                    a = motion[f"{model}-{after}"]["mouth"][metric]
                    b = motion[f"{model}-{before}"]["mouth"][metric]
                    if a is not None and b is not None:
                        deltas.append(a - b)
                changes.append(f"{mean(deltas):+.4f}" if deltas else "—")
            lines.append("| " + " | ".join([model, f"{before} to {after}", *changes]) + " |")

    lines.extend(["", "## Image-left eye on my_video", "",
                  "| Stage | Aperture correlation | Amplitude ratio |", "|---|---:|---:|"])
    for label in ("source_tracker", "flame", "flame_v3c_cal", "flame_v3c_lips",
                  "v28-v3d", "blink-v3d", "blink-v3c_lips"):
        eye = reports["my_video"]["motion"][label]["eye_left"]
        lines.append(f"| {label} | {show(eye['correlation'])} | {show(eye['amplitude_ratio'])} |")
    lines.extend(["", "FLAME and MediaPipe use different aperture landmarks.", "",
                  "## CPU lip correction time", "",
                  "| Clip | Frames corrected | Median ms | P95 ms |", "|---|---:|---:|---:|"])
    for clip in CLIPS:
        with np.load(ROOT / "drives" / f"{clip}-v3d.npz") as data:
            timing = data["lip_correction_ms"]
        median, p95 = np.percentile(timing, [50, 95])
        lines.append(f"| {clip} | {len(timing)} | {median:.3f} | {p95:.3f} |")
    lines.extend([
        "", "See the [matched CUDA benchmark](logs/benchmark.log) and the "
        "[earlier cross-check](logs/benchmark-check.log). Both exceeded 2×; "
        "use the lower measured speedup, 3.03×, because GAGAvatar's time varied.", "",
    ])
    (ROOT / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
