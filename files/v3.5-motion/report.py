"""Compare matched 3k runs and screen for the expanded-data experiment."""
import json
from pathlib import Path
from statistics import mean
import sys

root = Path(__file__).resolve().parent
suffix = sys.argv[1] if len(sys.argv) > 1 else ""
clips = ("my_video2", "matric_comparison", "JonKyl_0", "JimRisch_0", "JimRisch_0_blur")
models = ["v28", "branches", "control", "mouth", "geometry"]
if suffix:
    models.append("expanded")
scores = [json.loads((root / "scores" / f"{clip}{suffix}.json").read_text()) for clip in clips]
lines = (root / "logs" / f"benchmark{suffix}.log").read_text().splitlines()
speeds = [float(line.split()[-1]) for line in lines if " speedup " in line and ".pt " in line]
if len(speeds) != len(models):
    raise ValueError("Missing matched timings")
report = ["# v3.5 evaluation", "", "Equal means across four clean clips. Worst PSNR includes the blurred repeat.", "",
          "| Model | Aperture MAE | Correlation | Closing MAE | Left F1 | Right F1 | Worst low-yaw PSNR change | Speed |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]

def metric(model, key, region="mouth"):
    return mean(d["motion"][model][region][key] for d in scores[:-1])

eligible = {}
for model, speed in zip(models, speeds):
    error = metric(model, "aperture_mae")
    corr = metric(model, "correlation")
    left, right = [metric(model, "blink_frame_f1", eye) for eye in ("eye_left", "eye_right")]
    closing = metric(model, "closing_mae")
    worst = min(d["psnr"]["0-5"][model] - d["psnr"]["0-5"]["v28"] for d in scores)
    report.append(f"| {model} | {error:.5f} | {corr:.4f} | {closing:.4f} | {left:.3f} | {right:.3f} | {worst:+.3f} dB | {speed:.2f}× |")
    if model in ("mouth", "geometry", "branches") and speed >= 2 and worst >= -.1:
        if error < min(metric("control", "aperture_mae"), metric("v28", "aperture_mae")) and corr >= metric("v28", "correlation") - .01:
            eligible[model] = error
if not suffix:
    winner = min(eligible, key=eligible.get) if eligible else ""
    (root / "winner.txt").write_text(winner)
    report.extend(["", "Expanded-data candidate " + (winner or "none") + "."])
report.extend(["", "## Same-checkpoint branch ablation", "",
               "| Clip | Off | Mouth only | Eyes only | All |", "|---|---:|---:|---:|---:|"])
for clip in clips:
    d = json.loads((root / "scores" / f"{clip}-ablation.json").read_text())
    errors = [d["motion"][k]["mouth"]["aperture_mae"] for k in ("off", "mouth", "eyes", "all")]
    report.append(f"| {clip} | " + " | ".join(f"{x:.5f}" for x in errors) + " |")
(root / f"RESULTS{suffix}.md").write_text("\n".join(report) + "\n")
