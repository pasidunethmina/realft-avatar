"""Choose independent changes for one exploratory combined fine-tune."""
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
FLAGS = {"A_blink": "--blink-weight 3", "B_eyes": "--eyelid-kp --num-kp 53 --grow-kp",
         "C_temporal": "--w-temporal-face 2"}


def assess(arm, clips, holdout, speed):
    eye_gain, mouth_gain, corr, blink, psnr, coverage = [], [], [], [], [], []
    for clip in clips:
        band = clip["psnr"]["0-5"]
        psnr.append(band[arm] - band["neural"])
        for part in ("mouth", "eye_left", "eye_right"):
            baseline = clip["motion"]["neural"][part]
            candidate = clip["motion"][arm][part]
            coverage.append(candidate["tracked"] / baseline["tracked"])
            gain = abs(1-baseline["amplitude_ratio"]) - abs(1-candidate["amplitude_ratio"])
            if part == "mouth":
                mouth_gain.append(gain)
                corr.append(candidate["correlation"] - baseline["correlation"])
            else:
                eye_gain.append(gain)
                blink.append(candidate["blink_frame_f1"] - baseline["blink_frame_f1"])
    drift = max(holdout[arm][k]/holdout["v28"][k]-1 for k in ("eyes","mouth","dists","lpips"))
    print(arm, dict(speed=speed, psnr=psnr, coverage=min(coverage), drift=drift,
                    eyes=mean(eye_gain), mouth=mean(mouth_gain), blink=mean(blink), corr=mean(corr)))
    safe = (math.isfinite(speed) and speed >= 2 and min(psnr) >= -.1 and min(coverage) >= .98
            and drift <= .02 and min(corr) >= -.01 and mean(eye_gain) >= -.02
            and mean(mouth_gain) >= -.02 and mean(blink) >= -.02)
    useful = (mean(eye_gain) >= .05 or mean(blink) >= .05 or
              mean(mouth_gain) >= .05 or mean(corr) >= .02)
    return safe and useful


if __name__ == "__main__":
    clips = [json.loads((ROOT/f"{c}.json").read_text()) for c in ("my_video","matric_comparison")]
    holdout = json.loads((ROOT/"heldout.json").read_text())["report"]["0-10"]
    speeds = {Path(line.split()[0]).parent.name: float(line.split()[-1])
              for line in (ROOT/"benchmark.log").read_text().splitlines() if " ms " in line and " speedup " in line}
    chosen = [flags for arm, flags in FLAGS.items() if assess(arm, clips, holdout, speeds[arm])]
    if len(chosen) < 2:
        print("Fewer than two qualifying changes. No combined run.")
        raise SystemExit(1)
    (ROOT/"combination.txt").write_text(" ".join(chosen)+"\n")
