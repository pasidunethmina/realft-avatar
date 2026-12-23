"""Aggregate the same complete cases for v2.8, v4.1 and SemFace."""
import json
from pathlib import Path
from statistics import mean, median, quantiles

HERE = Path(__file__).resolve().parent
BASE = HERE / "expanded"
TRIAL = HERE / "v41"
MODELS = ("v28", "v41", "semface")


def metrics(folder, name):
    label = "semface" if name == "semface" else "lightweight"
    motion = json.loads((folder / "motion.json").read_text())
    quality = json.loads((folder / "perceptual.json").read_text())["0-181"][label]
    signal = motion["motion"][label]
    return [quality["dists"], quality["lpips"], motion["psnr"]["0-5"][label],
            signal["mouth"].get("aperture_mae"), signal["mouth"].get("closing_mae"),
            signal["eye_left"].get("blink_frame_f1"), signal["eye_right"].get("blink_frame_f1")]


def summarize():
    clips = sorted(p.parent.name for p in BASE.glob("*/perceptual.json"))
    if len(clips) != 20 or set(clips) != {p.parent.name for p in TRIAL.glob("*/perceptual.json")}:
        raise ValueError("Expected 20 paired clips")
    scores = {}
    for clip in clips:
        scores[clip] = {model: metrics((TRIAL if model == "v41" else BASE) / clip, model)
                        for model in MODELS}
    print("# v4.0 and v4.1 comparison\n")
    print("20 clips, including 18 HDTF speakers excluded from real-frame training. Each metric gives equal weight to clips with valid scores for all three models.\n")
    print("| Clip | Model | DISTS | LPIPS | 0–5° PSNR | Mouth MAE | Closing MAE | Left F1 | Right F1 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    complete = [[clip for clip in clips if all(scores[clip][m][i] is not None for m in MODELS)]
                for i in range(7)]
    scores["Mean"] = {model: [mean(scores[clip][model][i] for clip in group)
                               for i, group in enumerate(complete)] for model in MODELS}
    for clip in ["Mean", *clips]:
        for model in MODELS:
            values = ["—" if v is None else f"{v:.5f}" for v in scores[clip][model]]
            print("| " + " | ".join([clip, model, *values]) + " |")
    print("\nEligible clip counts in column order are", ", ".join(str(len(group)) for group in complete))
    deltas = {clip: scores[clip]["v41"][2] - scores[clip]["v28"][2] for clip in complete[2]}
    worst = min(deltas, key=deltas.get)
    print(f"\nWorst low-yaw change from v2.8 was {deltas[worst]:+.4f} dB on {worst}.")
    profile = json.loads((TRIAL / "profile.json").read_text())
    print(f"\n## Interleaved render timing on {profile['gpu']}\n")
    print("All 1,521 frames from the original four clips. Timed from prepared CPU inputs to GPU RGB, with 20 warm-ups per clip and rotating order.\n")
    print("| Model | Mean FPS | Median ms | P95 ms |\n|---|---:|---:|---:|")
    for model in MODELS:
        values = [ms for clip in profile["timings"].values() for ms in clip[model]]
        assert len(values) == 1521
        print(f"| {model} | {1000/mean(values):.2f} | {median(values):.3f} | {quantiles(values, n=100, method='inclusive')[94]:.3f} |")
    print("\n## Median GPU stage times in milliseconds\n")
    print("Separate CUDA-event pass on every fourth frame. Instrumentation adds overhead. The first stage includes input transfers.\n")
    print("| Model | Stage | Median ms |\n|---|---|---:|")
    for model in MODELS:
        records = [row for clip in profile["profile"].values() for row in clip[model]]
        for key in records[0]:
            print(f"| {model} | {key} | {median(row[key] for row in records):.3f} |")


if __name__ == "__main__":
    summarize()
