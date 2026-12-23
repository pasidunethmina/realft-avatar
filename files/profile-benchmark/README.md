# Wide yaw benchmark and Gaussian prototype

This pilot uses the existing 512×512 benchmark drives and reference frames
for Matric and my_video2. The real-frame report scores every eligible side-view
aligned frame with the existing soft mask. Signed yaw bands keep each turn
direction visible. The real targets cover up to about 37° in either
direction. The empty bands show where new recordings are needed.

The second test turns the camera through −90° to +90° in 5° increments
while holding the selected expression fixed. It renders full GAGAvatar,
SemFace, Lightweight v2.8 and a sparse Gaussian prototype. The sweeps
support visual inspection of ears, hair and silhouettes. They have no
real reference images at the requested angles. The images at different
angles also share one avatar, so they are not independent observations.

The sparse prototype uses GAGAvatar initialization and preserves all
5,023 deforming FLAME anchors. It selects the highest-opacity static
splats up to a total budget of 50,000 and renders with the SemFace student
refiner. Full-density SemFace is the corresponding comparison. Reported
latencies in render.json are sequential diagnostics. A paired speed claim
requires matched interleaved timing.

The v4.3 personal-basis pilot caches 16 source-dependent feature channels
at 64×64, warps them with the existing field, and modulates them using the
52 tracked blendshapes. The projected residual uses the existing eye and
lip masks. The final projection starts at zero. All v2.8 weights are frozen
and checked at checkpoint save. This uses absolute driving coefficients
and needs no new source tracking. The 300-step pilot uses the same
36/4 training and internal validation split as v4.1.

From the Lightweight model directory, use the existing virtual environments.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  ~/lite-venv/bin/python -I tools/train_direct_expression.py \
  --stage personal --steps 300 --out ~/lite_runs/gaga3d_v31/v43_personal
CUDA_VISIBLE_DEVICES=1 bash files/profile-benchmark/run.sh
~/lite-venv/bin/python -I files/profile-benchmark/report.py > files/profile-benchmark/RESULTS.md
```

To extend the real benchmark, collect independent left and right profile
targets, label yaw consistently, and prepare aligned 512×512 targets and
head masks using the same reference frame for every receiver. Include ear
and hair annotations if reporting fidelity for those regions. UV completion,
new ear geometry, and multi-view initialization require separate prototypes.
