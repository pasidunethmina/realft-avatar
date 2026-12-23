"""Score the direct-expression checkpoint against the expanded benchmark's inputs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LITE = Path.home() / "lite-venv/bin/python"
SEM = "/mnt/pasindu_drive/semface/.venv-train/bin/python"


def score(manifest):
    clip = manifest.parent.name
    target = output / clip
    target.mkdir(exist_ok=True)
    if (target / "perceptual.json").exists():
        return
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=ROOT, check=True)
    if not (target / "inputs.sha256").exists():
        (target / "inputs.sha256").symlink_to(manifest)
    drive, _, params = [line.split("  ", 1)[1] for line in manifest.read_text().splitlines()]
    aligned = Path(params).parent
    video = target / "lightweight.avi"
    print("Scoring", clip, flush=True)
    shared = ["--drive", drive, "--aligned", aligned, "--render", f"lightweight={video}"]
    with (target / "run.log").open("w") as log:
        for command in (
            [LITE, "-I", "tools/render_video3d.py", "--checkpoint", checkpoint, "--kp", drive,
             "--cuda-graph", "--codec", "FFV1", "--out", video],
            [SEM, "-I", "tools/eval_face_motion.py", *shared, "--track", "lightweight",
             "--json", target / "motion.json"],
            [LITE, "-I", "tools/eval_video_perceptual.py", *shared, "--json", target / "perceptual.json"],
        ):
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    os.environ["LD_LIBRARY_PATH"] = "/mnt/pasindu_drive/semface_libs/gl:" + os.getenv("LD_LIBRARY_PATH", "")
    checkpoint = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    output.mkdir(exist_ok=True)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = f"{digest}  {checkpoint}\n" + (HERE / "expanded/checkpoints.sha256").read_text().splitlines(True)[1]
    hashes = output / "checkpoints.sha256"
    if hashes.exists() and hashes.read_text() != identity:
        raise ValueError("Choose a fresh directory for a different checkpoint")
    hashes.write_text(identity)
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            paths = sorted((HERE / "expanded").glob("*/inputs.sha256"))
            pending = [p for p in paths if not (output / p.parent.name / "perceptual.json").exists()]
            if not pending:
                break
            list(pool.map(score, pending))
