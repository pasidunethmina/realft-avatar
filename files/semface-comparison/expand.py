"""Reuse four historical pairs and add 16 real speakers reserved from adapter training."""
from concurrent.futures import ThreadPoolExecutor
import os
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    os.environ["EXPANDED_STEP"] = "1"
    output = Path(sys.argv[1]).resolve()
    output.mkdir(exist_ok=True)
    original = HERE / "first-run"
    clips = sorted(p.parent.name for p in original.glob("*/motion.json"))
    old = json.loads((Path.home() / "real_data/split.json").read_text())
    reserve = json.loads((ROOT / "files/v3.5-motion/extra.json").read_text())["train"]
    new = sorted((set(old["holdout"]) | set(reserve)) - set(clips))
    assert len(new) == 16 and not set(old["train"]).intersection(new + clips)
    for name in [*clips, "checkpoints.sha256"]:
        if not (output / name).exists():
            (output / name).symlink_to(original / name)
    subprocess.run(["sha256sum", "-c", output / "checkpoints.sha256"], check=True)
    env = dict(os.environ)
    for name, entry in zip(("LITE_CHECKPOINT", "SEMFACE_CHECKPOINT"),
                           (original / "checkpoints.sha256").read_text().splitlines()):
        env[name] = entry.split("  ", 1)[1]

    def run(clip):
        folder = output / clip
        if (folder / "perceptual.json").exists():
            return
        print("Evaluating", clip, flush=True)
        with (output / f"{clip}.log").open("w") as log:
            subprocess.run(["bash", HERE / "run.sh", folder, clip], cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, new))
    with (output / "RESULTS.md").open("w") as report:
        subprocess.run([sys.executable, HERE / "report.py", output], stdout=report, check=True)


if __name__ == "__main__":
    main()
