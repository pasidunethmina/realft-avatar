# Lip retargeting in the sender (28 Dec 2026)

**Why.** `tools/lip_probe.py` runs MediaPipe on the real clip and on each rendered video and compares the mouth
opening ratio frame by frame. On the 5 VAL clips every receiver opened the mouth only ~70% as much as the real person
(GAGAvatar 0.68, r15 0.71), and the sender's FLAME codes already carried only ~76% (correlation 0.76): the loss is in
the MediaPipe -> ArkitToFlame -> FLAME step, shared by every receiver.

**What (after LivePortrait's lip retargeting).** LivePortrait corrects lips with one scalar per frame, the lip-open
ratio from the driving frame's landmarks, relative to a neutral frame. `tools/lip_retarget.py` does the same in FLAME
space: per frame, the jaw angle is moved (grid -0.08..+0.40 rad) so the FLAME mesh's inner-lip opening ratio equals
`flame_neutral + (real - real_neutral)`, both ratios in 3D, neutral = running 10th percentile (causal). Jaw never closes
past shut. Sender only; no receiver weights change; cost is one FLAME evaluation per candidate angle (could be a
lookup at run time). `files/multiview-bench/render.py --lipfix NAME` applies it to one arm.

**FLAME stage (VAL):** mouth correlation / amplitude vs real: my_video2 0.96/1.07 -> 0.99/0.98, AdamSchiff 0.27/0.43 ->
0.91/0.94, ChrisVanHollen 0.78/0.72 -> 0.96/0.98, Radio38 0.81/0.77 -> 0.99/0.99, Radio50 0.76/0.77 -> 0.97/0.96.
Median jaw change 0.01-0.07 rad.

**Rendered (VAL, mean of 5 clips), mouth correlation / amplitude:**

| | without | with lip retargeting |
|---|---|---|
| GAGAvatar | 0.84 / 0.68 | 0.89 / 0.93 |
| r15 (final) | 0.89 / 0.71 | 0.89 / 0.90 |

Passed the pre-set rule (FINAL_PROTOCOL addendum y); quality on VAL is level (HDTF FVD -15.6%, FID -4.9%, face DISTS
+0.5 points, LPIPS -2.4 points; my_video2 FVD +2.3 points, FID -1.1). Eyes are not changed: rendered eye amplitude
is r15 0.78-0.84 (GAGAvatar overshoots at ~1.2 with lower correlation).

Test scoring: `lip_test_chain.sh` (HDTF test + cross, test1, my_video, matric_comparison, then the labelled VFHQ
second look). Same-signal comparisons (ours_r15lf vs gagavatar_lf) are in `same_*.json` here.

**Result of the one-time test scoring, 28 Dec 07:33 (final system = r15 + lip retargeting, arm ours_r15lf):**
Scoreboard vs GAGAvatar (plain signal): ours_r15lf **20 wins / 2 losses / 3 level** (r15 without it: 19 / 2 / 4).
- HDTF test (20 speakers): FVD +16.6% -> **-1.9%** (level), FID +1.3% -> -1.3% (level); face DISTS -8.0, LPIPS -19.6
  (r15: -8.4 / -18.3); AKD -17.3% (r15 -14.3%); all std and cross scores still WIN.
- test1: FVD +54.8% -> **+33.8%** (still the one video LOSS), FID +0.7% (level) -> **-1.5% WIN**; APD +19.7% (LOSS,
  unchanged: a head-pose error the lip fix does not touch).
- Same driving signal for both (vs GAGAvatar also given the fix, `files/lip-retarget/same_*`): HDTF face DISTS -7.2,
  LPIPS -16.2, every std and cross score better; HDTF FVD +8.4% and FID -0.2% (both not shown); test1 FVD +47% (worse),
  FID +0.5% (not shown), APD +22% (worse).
- Rendered mouth amplitude on the 23 test clips (lip_probe): r15 0.73 -> **0.88** of real, correlation 0.88 -> 0.90
  (GAGAvatar 0.80 -> 0.99 with the fix). test1 mouth: 0.48 / corr 0.52 -> 0.58 / 0.74. matric_comparison's FLAME mouth
  over-opened (1.24) and the fix brought it to 0.99, so its rendered amplitude fell 0.72 -> 0.60.
- Eyes unchanged (r15 eye amplitude 0.87-0.88; GAGAvatar overshoots at ~1.22).
**Verdict:** kept. The final system is r15 + lip retargeting. Remaining LOSSes are both on test1: FVD and APD.

**Final model speed, user's RTX 4050 laptop, 28 Dec 2026** (bench_4050.py, 300 frames per arm, interleaved, plugged in,
Best performance): GAGAvatar median 35.76 ms / P95 37.52 ms (28.0 fps); **r15 (final) median 12.35 ms / P95 13.05 ms
(81.0 fps), 2.87x GAGAvatar at P95**, inside the 17 ms budget; r10 9.57 / 10.27 ms; SemFace 9.99 / 10.75 ms; full splat
alone 5.64 / 6.34 ms. r15 refiner 6.71 ms (r10 4.54 ms). The lip retargeting runs on the sender and is not in these numbers.

**Labelled VFHQ-Test second look, 28 Dec 10:40** (used set: reported, never used to choose; 49 clips + 49 cross pairs;
`files/vfhq-bench/*_2nd*`, `files/lip-retarget/final_scoreboard.txt`). Final system ours_r15lf vs GAGAvatar on VFHQ:
face DISTS +0.3 (level), face LPIPS -3.6 WIN, whole LPIPS +1.5 (level; r15 without the fix +2.0 LOSS), CSIM +1.6 WIN,
AED -19.2 WIN, APD -4.0 (level), AKD -9.0 WIN, x-CSIM +6.6 WIN, x-AED -4.9 WIN, x-APD -1.2 (level),
**FID +7.1% LOSS**, FVD -4.5% (level). Mouth amplitude on VFHQ: r15 0.70 -> 0.93 with the fix (GAGAvatar 0.74 -> 1.00).
**Whole scoreboard (HDTF + VFHQ + test1, 39 scores): ours_r15lf 26 wins / 3 losses / 10 level** (r15: 26 / 4 / 9).
The 3 losses: VFHQ FID, test1 FVD, test1 APD.
