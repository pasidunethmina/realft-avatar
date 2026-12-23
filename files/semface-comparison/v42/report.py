"""Compare staged v4.2 exports using matched clip means and interleaved timing."""
import json
from pathlib import Path
from statistics import mean, median, quantiles

HERE = Path(__file__).resolve().parent
MODELS = ("v28", "v41", "eyes", "flow", "flow_fast", "semface")


def metrics(clip, model):
    folder = {"v28": "expanded", "semface": "expanded", "v41": "v41"}.get(model, "v42")
    label = "lightweight" if model in ("v28", "v41") else model
    path = HERE.parent / folder / clip
    data = json.loads((path / "motion.json").read_text())
    quality = json.loads((path / "perceptual.json").read_text())["0-181"][label]
    signal = data["motion"][label]
    return [quality["dists"], quality["lpips"], data["psnr"]["0-5"][label],
            signal["mouth"].get("aperture_mae"), signal["mouth"].get("closing_mae"),
            signal["eye_left"].get("blink_frame_f1"), signal["eye_right"].get("blink_frame_f1")]


def main():
    clips = sorted(path.parent.name for path in HERE.glob("*/perceptual.json"))
    if len(clips) not in (4, 20):
        raise ValueError("Incomplete comparison")
    scores = {clip: {name: metrics(clip, name) for name in MODELS} for clip in clips}
    valid = [[clip for clip in clips if all(scores[clip][name][i] is not None for name in MODELS)]
             for i in range(7)]
    scores["Mean"] = {name: [mean(scores[c][name][i] for c in group) if group else None
                             for i, group in enumerate(valid)] for name in MODELS}
    print("# v4.2 screen\n")
    print("Eyes uses the 14 ARKit eye coefficients. Flow adds a landmark-guided correction to the fine warp. "
          "Flow_fast applies the inference optimization to the same flow checkpoint.\n")
    print("| Clip | Model | DISTS | LPIPS | PSNR 0–5° | Mouth MAE | Closing MAE | Left F1 | Right F1 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for clip in ["Mean", *clips]:
        for name in MODELS:
            values = ["—" if x is None else f"{x:.5f}" for x in scores[clip][name]]
            print("| " + " | ".join([clip, name, *values]) + " |")
    print("\nEligible clip counts in metric order are", ", ".join(str(len(v)) for v in valid))
    speed = json.loads((HERE / "speed.json").read_text())
    print(f"\n## Rotating render benchmark on shared {speed['gpu']}\n")
    print("Four original clips, 20 warm-up frames per clip, FP16 CUDA graphs, host motion inputs through GPU RGB.\n")
    print("| Model | Frames | FPS | Median ms | P95 ms |\n|---|---:|---:|---:|---:|")
    for name in next(iter(speed["clips"].values()))["ms"]:
        samples = [ms for row in speed["clips"].values() for ms in row["ms"][name]]
        print(f"| {name} | {len(samples)} | {1000/mean(samples):.2f} | {median(samples):.3f} | "
              f"{quantiles(samples, n=100, method='inclusive')[94]:.3f} |")
    print("\nMean absolute RGB difference from fast context on the 0–1 scale, averaged over clips,"
          f" was {mean(row['fast_rgb_mae'] for row in speed['clips'].values()):.7f}.")


if __name__ == "__main__":
    main()
