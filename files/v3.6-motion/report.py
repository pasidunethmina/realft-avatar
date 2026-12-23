"""Summarize the fixed set of four clean clips after scoring."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
clips = ("my_video2", "matric_comparison", "JonKyl_0", "JimRisch_0")
scores = [json.loads((root / f"{clip}.json").read_text()) for clip in clips]
for clip, score in zip(clips, scores):
    previous = json.loads((root.parent / "v3.5-motion/scores" / f"{clip}.json").read_text())
    p = score["psnr"]["0-5"]
    print(clip, "PSNR delta", round(p["blend"]-p["v28"], 5), "n", p["n"])
    for model in ("v28", "blend"):
        m = score["motion"][model]
        mouth = m["mouth"]
        print(model, *(round(mouth[key], 6) for key in ("aperture_mae", "correlation", "closing_mae", "opening_mae")),
              *(round(m[eye]["blink_frame_f1"], 5) for eye in ("eye_left", "eye_right")), mouth["tracked"])
    print("baseline repeat MAE difference", score["motion"]["v28"]["mouth"]["aperture_mae"] -
          previous["motion"]["v28"]["mouth"]["aperture_mae"])
    print("regional", score["regional_mse_0_5"]["delta"]["blend"])
for region, keys in (("mouth", ["aperture_mae", "correlation", "opening_mae", "closing_mae", "near_closed_mae"]),
                     ("eye_left", ["blink_frame_f1"]), ("eye_right", ["blink_frame_f1"])):
    for key in keys:
        base, blend = [mean(score["motion"][label][region][key] for score in scores) for label in ("v28", "blend")]
        print(region, key, base, blend, "percent change", 100*(blend/base-1))
