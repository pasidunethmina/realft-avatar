"""Run the four-clip v4.2 screen, optionally extending to the full suite."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LITE = Path.home() / "lite-venv/bin/python"
SEM = "/mnt/pasindu_drive/semface/.venv-train/bin/python"


def execute(command, log):
    subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def score(manifest):
    folder = HERE / manifest.parent.name
    folder.mkdir(exist_ok=True)
    if (folder / "perceptual.json").exists():
        return
    print(folder.name, flush=True)
    filenames = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
    drive, _, params = filenames
    shared = ["--drive", drive, "--aligned", Path(params).parent]
    with (folder / "run.log").open("w") as log:
        execute(["sha256sum", "-c", manifest], log)
        for label, ckpt in (("eyes", paths[1]), ("flow", paths[2]), ("flow_fast", paths[2])):
            video = folder / f"{label}.avi"
            options = ["--fast-context"] if label == "flow_fast" else []
            execute([LITE, "-I", "tools/render_video3d.py", "--checkpoint", ckpt, "--kp", drive,
                     "--cuda-graph", "--codec", "FFV1", "--out", video, *options], log)
            shared.extend(["--render", f"{label}={video}"])
        execute([SEM, "-I", "tools/eval_face_motion.py", *shared, "--track", "eyes", "flow", "flow_fast",
                 "--json", folder / "motion.json"], log)
        execute([LITE, "-I", "tools/eval_video_perceptual.py", *shared, "--json", folder / "perceptual.json"], log)


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    os.environ["LD_LIBRARY_PATH"] = "/mnt/pasindu_drive/semface_libs/gl:" + os.getenv("LD_LIBRARY_PATH", "")
    hashes = HERE / "checkpoints.sha256"
    subprocess.run(["sha256sum", "-c", hashes], check=True)
    paths = [line.split("  ", 1)[1] for line in hashes.read_text().splitlines()]
    suite = "expanded" if "--all" in sys.argv else "first-run"
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(score, sorted((HERE.parent / suite).glob("*/inputs.sha256"))))
