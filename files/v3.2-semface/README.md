# SemFace sender comparison

The experiment replays four drive variants through two fixed 512 px
checkpoints. v2.8 uses step 1,000 and blink sampling uses step 250.

| Variant | ARKit-to-FLAME map | Neutral calibration | Learned lip correction |
|---|---|---|---|
| v3d | v3d | off | off |
| v3c_raw | v3c | off | off |
| v3c_cal | v3c | on | off |
| v3c_lips | v3c | on | on |

Within a clip, all variants use one tracking pass, one avatar reference, one
pose trace and the same aligned scoring targets. The offline neutral estimate
uses the most neutral frames in the first two seconds, with at least five
valid tracks. The correction replays the sender's per-frame rest update.
CPU timings cover that update and the lip correction model.

JonKyl_0 and JimRisch_0 are HDTF validation speakers excluded from the v3.1
real training set. JonKyl_0 had the fastest average mouth aperture change
among the six available held-out drives. JimRisch_0 had the widest combined
eye aperture variation. Both use their first 300 frames. A second JimRisch
pass applies sigma 1.5 pixel Gaussian blur only to the tracking input and
scores against the original clean crops.

Progress is in run.log. Videos are under videos and per-clip scores are under
scores. The matched GAGAvatar comparison is in logs/benchmark.log.

Run from the Lightweight model directory using
`bash files/v3.2-semface/run.sh`. The summary can be regenerated with
`/home/pasindu/lite-venv/bin/python -I files/v3.2-semface/summarize.py`.
The JSON reports preserve tracking coverage and the number of low-yaw
frames per clip. Blink labels follow image sides.
