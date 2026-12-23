"""Matched v3.3 comparisons with clip-level quality and timing checks."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
models = ("v28", "blink", "control", "mouth", "eyes")
clips = ("my_video", "matric_comparison", "JonKyl_0", "JimRisch_0", "JimRisch_0_blur")
reports = {clip: json.loads((root / "scores" / f"{clip}.json").read_text()) for clip in clips}
def benchmark(path):
    timings = path.read_text().splitlines()
    speeds = [float(line.split()[-1]) for line in timings if " speedup " in line
              and ("best.pt" in line or "last.pt" in line)]
    if len(speeds) != len(models):
        raise ValueError("Expected a benchmark for every checkpoint")
    return speeds


runs = [benchmark(root / "logs/benchmark.log")]
if (root / "logs/repeat.log").exists():
    runs.append(benchmark(root / "logs/repeat.log"))
speeds = list(map(min, zip(*runs)))


def metrics(data, name):
    motion = data["motion"][name]
    mouth = motion["mouth"]
    return [mouth.get(key) for key in ("correlation", "aperture_mae", "near_closed_mae",
                                      "opening_mae", "closing_mae", "velocity_mae")] + [
        motion[eye]["blink_frame_f1"] for eye in ("eye_left", "eye_right")]

def average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None

def row(values):
    return "| " + " | ".join("—" if v is None else f"{v:.4f}" if isinstance(v, float)
                             else str(v) for v in values) + " |"

lines = ["# v3.3 motion results", "", "## Mean across four clean clips", "",
         "Lower errors are better. Opening and closing errors measure the change in normalized "
         "lip aperture per source frame. Blink F1 uses image sides.", "",
         "| Model | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for model in models:
    values = [metrics(reports[c], model) for c in clips[:-1]]
    lines.append(row([model, *map(average, zip(*values))]))
lines += ["", "## Guardrails", "", "PSNR changes are relative to v2.8 below 5° absolute yaw. "
          "The worst change includes the blurred repeat. Speed uses the lowest measured median speedup across matched CUDA render runs on a shared GPU. Timing varied with load.", "",
          "| Model | Speed vs GAGAvatar | Lowest PSNR change (dB) | Within both limits |",
          "|---|---:|---:|---|"]
for model, speed in zip(models, speeds):
    bands = [d["psnr"]["0-5"] for d in reports.values()]
    worst = min(b[model] - b["v28"] for b in bands)
    lines.append(row([model, speed, worst, "yes" if speed >= 2 and worst >= -.1 else "no"]))
for clip, data in reports.items():
    band = data["psnr"]["0-5"]
    lines.extend(["", "## " + clip, "", f"Low-yaw PSNR covers {band['n']} frames.", "",
                  "| Model | PSNR | Lag | Lip correlation | Aperture error | Near closed | Opening | Closing | Velocity | Left F1 | Right F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for model in models:
        lag = data["motion"][model]["mouth"]["lag_frames"]
        lines.append(row([model, band[model], lag, *metrics(data, model)]))
(root / "RESULTS.md").write_text("\n".join(lines) + "\n")
