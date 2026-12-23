# Lightweight versus SemFace receiver comparison

The default SemFace model is the local deployment checkpoint at
`/mnt/pasindu_drive/semface/weights/refiner/student_base.pt`, run through
SemFace's GAGAvatar receiver with the distilled refiner enabled. The default
Lightweight model is v2.8, step 1,000. Each run records SHA-256 hashes for
the checkpoints, source videos, drives and aligned frame indices.

Run from the Lightweight model directory with the existing Python
environments and a free CUDA GPU.

```bash
CUDA_VISIBLE_DEVICES=1 bash files/semface-comparison/run.sh \
    files/semface-comparison/run-01
```

Supply a new output directory for each run. Add a clip name as the second
argument to run one clip. The supported names are `my_video2`,
`matric_comparison`, `JonKyl_0` and `JimRisch_0`. Set
`SEMFACE_CHECKPOINT` to compare a specific trusted release artifact or
`LITE_CHECKPOINT` to compare another compatible Lightweight checkpoint.
Pass checkpoint and output paths as absolute paths when launching from
another working directory.

Each receiver uses the same reference frame selection, pose trace and
stored FLAME expression, jaw and eye values. SemFace rebuilds its Gaussian
avatar from the source frame selected in the drive. Each model uses its
native reference preprocessing. Both export 512×512 FFV1 videos. The
evaluation uses matched real crops and applies their soft foreground masks
for PSNR and perceptual metrics.

- `RESULTS.md` summarizes PSNR within 5° of frontal, masked DISTS and LPIPS,
  mouth aperture and closing error, and blink frame F1.
- Per-clip `motion.json` includes PSNR by yaw, opening and closing errors,
  lip correlation, lag, tracking coverage and blink F1.
- Per-clip `perceptual.json` contains masked DISTS and LPIPS by yaw, sampled
  on every fifth eligible aligned frame. Each pair uses the same frames.
- The renderer logs include latency diagnostics. The exports run sequentially,
  with different warm-up accounting. A matched speed claim requires an
  interleaved benchmark on the same GPU with a shared timing boundary.

This evaluates a common offline drive. SemFace's live tracking, personalized
mapping, codec, transport and application latency are outside this benchmark.
The local checkpoint hash identifies the exact artifact evaluated and can
be matched against a release manifest if one is available.

## Matched FPS benchmark

The comparison runner now adds an interleaved render benchmark after scoring.
It verifies the checkpoint and input hashes, warms up both arms, alternates
execution order and records per-frame milliseconds in `timings.json`.
The benchmark uses one Python environment and one GPU for both models.
To refresh only the timing section of a completed run, use the project root.

```bash
run=files/semface-comparison/first-run
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    /mnt/pasindu_drive/semface/.venv-train/bin/python -I \
    files/semface-comparison/benchmark.py "$run"
python3 files/semface-comparison/report.py "$run" > "$run/RESULTS.md"
```

The timed interval starts with each receiver's prepared motion in host memory
and ends at GPU RGB output. Lightweight uses a captured model graph.
SemFace runs FLAME, Gaussian splatting and its captured student refiner.
Read the all-frame throughput as serialized rendering capacity on this GPU.
The saved comparison videos retain their original playback rates.

## v4.0 expanded suite and v4.1 trial

The expanded benchmark reuses the four original results and adds four other
HDTF holdout speakers plus 12 unused speakers from the v3.5 expansion.
The original 40 real-data training identities are excluded. This split covers
the Lightweight real-data fine-tuning stage. Exposure during synthetic
teacher training or SemFace training is unknown. Aligned HDTF targets
sample every second video frame. The two original user-selected clips
use all aligned frames. The perceptual scorer samples every fifth eligible
aligned frame and the motion scorer uses all eligible aligned frames.
Direct-expression scoring reuses the same manifests and real targets.

Run these commands from the Lightweight model directory in order.
Existing completed quality scores are reused. The timing pass should run
on an idle GPU. It rotates v2.8, v4.1 and SemFace on the four original
clips, then repeats every fourth frame with CUDA events to profile stages.

```bash
cd files/semface-comparison
CUDA_VISIBLE_DEVICES=1 python3 expand.py expanded
CUDA_VISIBLE_DEVICES=0 python3 direct.py ~/lite_runs/gaga3d_v31/v41_direct/best.pt v41
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I profile_receivers.py
python3 compare_direct.py > v41/RESULTS.md
```

The Lightweight motion interval includes motion upload and dense motion.
The context interval ends after the local 64×64 refinement. The decoder
intervals include feature warping and upsampling. Detail includes reference
detail fusion and refinement. The final interval covers RGB reconstruction.
For SemFace, the first interval includes motion upload, FLAME and Gaussian
splatting, and the second includes the captured refiner and output clamp.
