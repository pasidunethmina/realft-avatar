"""Summarize saved paired evaluations with equal weight per clip."""
import json
from pathlib import Path
from statistics import mean
import sys

root = Path(sys.argv[1])
print("# Lightweight versus SemFace\n")
print("Both receivers replayed the same saved driving motion and reference frame. Lower DISTS, LPIPS and aperture MAE are better. Higher PSNR and blink F1 are better.\n")
print("| Clip | Receiver | DISTS | LPIPS | 0–5° PSNR | Mouth MAE | Closing MAE | Blink F1 L/R |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
rows = {"lightweight": [], "semface": []}


def number(value, precision=4):
    return "—" if value is None else f"{value:.{precision}f}"


for path in sorted(root.glob("*/motion.json")):
    motion = json.loads(path.read_text())
    quality = json.loads(path.with_name("perceptual.json").read_text())["0-181"]
    for model in ("lightweight", "semface"):
        movements = motion["motion"][model]
        mouth = movements["mouth"]
        row = [quality[model]["dists"], quality[model]["lpips"], motion["psnr"]["0-5"][model],
               mouth.get("aperture_mae"), mouth.get("closing_mae")]
        eyes = [movements[eye].get("blink_frame_f1") for eye in ("eye_left", "eye_right")]
        rows[model].append(row + eyes)
        print("| " + " | ".join([path.parent.name, model, *map(number, row),
                                " / ".join(number(value, 3) for value in eyes)]) + " |")
if not rows["lightweight"]:
    raise ValueError("No matched scores")
if len(rows["lightweight"]) > 1:
    for model, records in rows.items():
        # Use only clips for which both models can report that metric.
        paired = zip(zip(*records), zip(*rows["semface" if model == "lightweight" else "lightweight"]))
        values = []
        for current, other in paired:
            eligible = [a for a, b in zip(current, other) if a is not None and b is not None]
            values.append(mean(eligible) if eligible else None)
        print("| " + " | ".join(["Equal-clip mean", model, *map(number, values[:-2]),
                                " / ".join(number(value, 3) for value in values[-2:])]) + " |")
print("\nDISTS and LPIPS use every fifth valid aligned frame. The scores use the same real-frame soft mask for both arms.")

timing_path = root / "timings.json"
if timing_path.exists():
    from statistics import median, quantiles

    timings = json.loads(timing_path.read_text())
    clips = timings["clips"]
    if set(clips) != {p.parent.name for p in root.glob("*/motion.json")}:
        raise ValueError("Timing clips differ from the quality run")
    print("\n## Matched render speed\n")
    print(f"{timings['gpu']}, 512×512, batch one, FP16, CUDA graphs. "
          f"Each clip used {timings['warmup']} warm-up frames per model.\n")
    print("| Clip | Receiver | Frames | Mean throughput (FPS) | Median FPS | Median ms | P95 ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    pooled = {name: [] for name in rows}
    for clip, data in clips.items():
        for name, samples in data["ms"].items():
            if len(samples) != len(data["frames"]):
                raise ValueError(f"Missing timing samples for {clip} {name}")
            pooled[name].extend(samples)
    for clip, samples in [(key, value["ms"]) for key, value in clips.items()] + [("All frames", pooled)]:
        for name, values in samples.items():
            mid = median(values)
            p95 = quantiles(values, n=100, method="inclusive")[94]
            print(f"| {clip} | {name} | {len(values)} | {1000/mean(values):.2f} | "
                  f"{1000/mid:.2f} | {mid:.3f} | {p95:.3f} |")
    print("\nThe benchmark alternates render order each frame and synchronizes CUDA before and after each render. "
          "It times prepared CPU motion inputs through GPU RGB output, including input uploads. "
          "Lightweight receives normalized keypoints and SemFace receives FLAME parameters. "
          "Tracking, input preparation, avatar setup, display download, encoding and network time are excluded. "
          "Mean throughput uses total frames divided by total measured render time. Median FPS uses 1,000 divided by median milliseconds.")
