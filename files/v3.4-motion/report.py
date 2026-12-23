"""Report matched v3.4 results and select changes for the combined experiment."""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
FLAGS = {"highres": "--highres-landmarks", "gate": "--expression-reference-gate",
         "branches": "--separate-face-features"}
CLIPS = ("my_video2", "matric_comparison", "JonKyl_0", "JimRisch_0", "JimRisch_0_blur")
parser = argparse.ArgumentParser()
parser.add_argument("--combined", action="store_true")
args = parser.parse_args()
suffix = "-combined" if args.combined else ""
names = ["v28", "control", *FLAGS]
if args.combined:
    names.append("combined")
reports = [json.loads((ROOT / "scores" / f"{clip}{suffix}.json").read_text()) for clip in CLIPS]
speeds = [float(line.split()[-1]) for line in
          (ROOT / "logs" / f"benchmark{suffix}.log").read_text().splitlines()
          if " speedup " in line and ".pt " in line]
if len(speeds) != len(names):
    raise ValueError("Expected a CUDA benchmark for each checkpoint")

def metric(name, region, key):
    values = [d["motion"][name][region].get(key) for d in reports[:-1]]
    if any(v is None for v in values):
        raise ValueError(f"Missing {key} for {name} {region}")
    return mean(values)

def outcome(name):
    return (
        metric(name, "mouth", "correlation"),
        metric(name, "mouth", "aperture_mae"),
        metric(name, "eye_left", "blink_frame_f1"),
        metric(name, "eye_right", "blink_frame_f1"),
    )

base = outcome("control")
chosen = []
lines = ["# v3.4 renderer comparison", "",
         "Motion scores average four clean clips. Worst low-yaw PSNR includes the blurred repeat.",
         "Speed measures 512 px CUDA rendering.", "",
         "| Arm | Mouth correlation | Aperture MAE | Image-left blink F1 | Image-right blink F1 | Worst PSNR vs v2.8 | Speed vs GAGAvatar |",
         "|---|---:|---:|---:|---:|---:|---:|"]
for name, speed in zip(names, speeds):
    corr, err, left, right = outcome(name)
    worst = min(d["psnr"]["0-5"][name] - d["psnr"]["0-5"]["v28"] for d in reports)
    lines.append(f"| {name} | {corr:.3f} | {err:.4f} | {left:.3f} | {right:.3f} | {worst:+.3f} dB | {speed:.2f}× |")
    improved = corr >= base[0] + .02 or err <= .95 * base[1] or max(left-base[2], right-base[3]) >= .05
    stable = corr >= base[0] - .01 and err <= 1.05 * base[1] and min(left-base[2], right-base[3]) >= -.02
    if name in FLAGS and speed >= 2 and worst >= -.10 and improved and stable:
        chosen.append(FLAGS[name])
if not args.combined:
    lines.extend(["", "Combination candidates require a measurable motion gain and pass both guardrails.",
                  "Qualifying flags " + (", ".join(chosen) if chosen else "none") + "."])
    (ROOT / "combination.txt").write_text(" ".join(chosen) + "\n" if len(chosen) >= 2 else "")
(ROOT / f"RESULTS{suffix}.md").write_text("\n".join(lines) + "\n")
