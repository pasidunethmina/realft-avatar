# LiteRenderer v2: proposed architecture

> **Naming notice, added 13 Dec 2026 -- read this before anything else in the file.**
> This document uses "v2" for the **sender-side speed work** written up below:
> motion scheduling, async extraction, CUDA graphs. As of `CLAUDE.md` (12-13 Dec),
> that work is **v1 scope** -- it is part of the finished 140 B/frame receiver's
> endpoint (`RESULTS.md` sections 3-4.6), not the project's current "v2".
> **The current v2 -- distilling the whole of GAGAvatar into one feed-forward
> student -- is described in `CLAUDE.md` and `RESULTS.md` sections 4d onward.**
> This file predates that scoping and is kept as the historical record of why
> the sender-side decisions below were made; do not use it to orient on v2 work.

**Date:** 10 December 2026
**Status:** partly built. `lite/motion_lite.py` (LiteMotion, benchmarked at 15x the
teacher's speed) and `lite/schedule.py` (the hold scheduler) exist; neither is trained or
wired into the live path. Everything else here is proposed. v1 (`w32_stage2b`) is trained,
measured and unaffected by this document.
**Requirement:** **20 FPS on an RTX 2050 laptop GPU, 4 GB, is the MINIMUM -- not a target.**
50 ms per frame, per endpoint, and 20 FPS must still hold at P95 and after thermal
throttling. That makes the engineering target **40 ms median (25 FPS)**: a 50 ms median with
a 70 ms P95 fails this requirement even though its average looks like it passes.

Read with `ARCHITECTURE.md` (v1 as built and measured) and `UPGRADE_PLAN.md` section 6.7
(the v2 plan, its evidence and its risks). This file is the architecture only.

---

## 1. What changes, and what does not

v1 replaced LivePortrait's warping and generation networks (W + G) on the **receiver**.
v2's requirement is 20 FPS **per endpoint**, and an endpoint in a live call does both jobs:
it analyses its own camera to send, and renders the far end to display. So v2 is an endpoint
architecture, not a renderer architecture. That reframing is the main change.

| | v1 | **v2** |
|---|---|---|
| scope | receiver only | **endpoint: analyse + render** |
| sender's motion extractor | LivePortrait M, 28.1 M params, untouched | **LiteMotion, distilled, + half-rate scheduler** |
| renderer | LiteRenderer w32, 3.46 M | LiteRenderer w32, **lighter DenseMotion** |
| output | 256 px | 256 px (unchanged -- stage 3's 512 head is the quality model) |
| payload | 140 B/frame (see below) | **identical** |
| rotation range supervised | +/-17 deg (all HDTF has) | **+/-60 deg, from a 3D teacher offline** |

**The payload does not change.** Everything downstream -- the semantic codec, the JSCC/VQ
work, the SEI alignment -- keeps working, and v1 and v2 endpoints interoperate.

Exactly what the 140 B is, counted from the tensors the motion extractor produces
(`webapp/server.py: Engine.code_bytes`):

| field | values | note |
|---|---|---|
| `exp` | 21 x 3 = 63 | expression deltas, not the final keypoints |
| `pitch`, `yaw`, `roll` | 3 | **Euler angles, not a 3x3 matrix** |
| `t` | 3 | translation |
| `scale` | 1 | |
| **total** | **70 at fp16 = 140 B** | 28.0 kbit/s at 20 FPS |

The receiver reconstructs `kp` and the rotation matrix from these, so a 3x3 matrix is never
transmitted -- it would be 152 B and is redundant with three angles. The implication for
3.2: if any future fill does blend rotations, the blend happens on the matrix the receiver
builds, so the SO(3) projection belongs on the receiver, not in the payload.

## 2. Why the architecture changes where it does

Measured through the live demo on a Quadro RTX 6000 (80 frames, medians, shared card):

| stage | ms | share | runs on |
|---|---|---|---|
| face crop + track | 8.7 | 29% | sender |
| **motion extractor M** | **12.4** | **41%** | sender |
| LiteRenderer | 5.3 | 17% | receiver |
| decode + encode | 3.7 | 12% | both |
| **endpoint total** | **30.4** | 32.9 FPS ceiling | |

And inside the renderer, from `tools/bench.py`:

| part | ms | note |
|---|---|---|
| **DenseMotion25D** | **3.63** | 3.8 GFLOPs, **independent of width** |
| GeneratorLite (w32) | 2.03 | 13.4 GFLOPs |
| sum of the two | 5.66 | |

The 5.66 ms sum does not match the 5.3 ms in the table above, and the difference is the
benchmark, not noise: `bench.py` times each module alone in a loop with its own synchronise,
while the webapp figure is the whole `render()` call inside a live session with the reference
cache warm and one CUDA synchronise for the pair. Treat 5.3 ms as the deployable figure and
5.66 ms as the per-module attribution -- use the ratio between the two parts, not their
absolute sum.

Two facts set the whole design:

1. **The renderer is not the bottleneck.** It is 17% of the endpoint. The thing this project
   is named after is the cheapest part of it. Shrinking it further is the lowest-value work
   available, which is why width reduction is last in the plan.
2. **Both bottlenecks are launch-bound, not FLOP-bound.** M is 41% of the frame;
   DenseMotion25D is 69% of the renderer at 3.5x *fewer* FLOPs than the generator, because
   it is a U-Net of many small layers plus a 22-way `grid_sample`. On a 112 GB/s laptop GPU
   that pattern is dominated by kernel launches and memory traffic. **FLOP counts will
   mislead here** -- this project has already measured width 16 to 48 barely moving total
   time.

The RTX 2050 has roughly 1/6 the memory bandwidth and 1/2 the cores of the card above, so
30.4 ms there is optimistic and 50 ms is genuinely tight. **Every number in this section is
from a shared Quadro. The 2050 is unmeasured, and that measurement gates the design.**

## 3. Proposed endpoint

```
                    ENDPOINT (one laptop, both directions)

  camera ──► crop+track ──► [LiteMotion] ──► 21 kp, R, t, scale ──► 140 B ──► network
                                 ▲
                          half-rate scheduler
                       (interpolate the odd frames)

  network ──► 140 B ──► compose ──► [LiteRenderer v2] ──► 256x256 ──► display
                                          ▲
                                  reference cache
                              (f256, f128, f64, once per call)
```

```mermaid
flowchart TB
    subgraph SEND["SEND PATH - new in v2"]
        CAM["camera frame"]
        CROP["crop + landmark track<br/>detect once, then track<br/>1.9x faster than per-frame detect"]
        SCHED{"frame even?"}
        LM["LiteMotion student<br/>distilled from LivePortrait M<br/>target: 28.1 M -> ~2 M params"]
        INTERP["interpolate from the last two<br/>keypoints + t + scale: linear<br/>R: linear then SVD back to SO(3)"]
        PKT["21 kp + R + t + scale<br/>140 B/frame at fp16"]
        CAM --> CROP --> SCHED
        SCHED -- "yes" --> LM --> PKT
        SCHED -- "no" --> INTERP --> PKT
    end

    subgraph ONCE["ONCE PER CALL - unchanged from v1"]
        REF["reference image<br/>chosen by measurement, not frame 0"]
        SE["SourceEncoder<br/>0.10 M params"]
        CACHE["f256, f128, f64<br/>+ f_c, g_s, z_s, grid"]
        REF --> SE --> CACHE
    end

    subgraph RECV["RECEIVE PATH - v1 with a lighter motion block"]
        COMP["compose<br/>relative motion, stitching<br/>CUDA-graph safe"]
        DM["DenseMotion25D v2<br/>64x64 flow, 22 parts<br/>fused grid_sample, fewer layers<br/>3.63 ms -> target under 2 ms"]
        GEN["GeneratorLite w32<br/>2.03 ms, unchanged"]
        OUT["256 x 256"]
        COMP --> DM --> GEN --> OUT
    end

    CACHE --> DM
    CACHE --> GEN
```

### 3.1 LiteMotion -- built, trained three times, and currently LOSING to section 3.2

**Status, 11 Dec 2026: DROPPED from the v2 endpoint.** Three 60,000-step runs are complete
(`wide`, `wide2` with a corrected objective, `xl` at 3x capacity) and all three are beaten on
both time and quality by simply running LivePortrait's own M on fewer frames (section 3.2). The component is kept here because the
*architecture* result is sound and reusable, and because the A/B is reproducible -- but the
plan of record for the sender is now **M + HoldScheduler**, not LiteMotion.

Code: `lite/motion_lite.py`, `tools/train_motion.py`, `tools/bench_motion.py`.
Runs: `/mnt/pasindu_drive/lite_runs/motion_{wide,wide2,xl}/`.

LivePortrait's motion extractor is 28.1 M parameters and 41% of the endpoint frame. It is
the largest single cost and the only part of the pipeline that had never been attacked.

#### Latency: the launch-bound hypothesis is CONFIRMED, and capacity is nearly free

Quadro RTX 6000, fp16, batch 1, 256 px, median of 150 calls. The GPU was ~65% busy with
another user's jobs, so **read the graph-captured column** -- eager timings under contention
are dominated by scheduling noise (`tiny` at 2.34 ms eager and 0.41 ms captured is that
noise, not a property of the model).

| model | params | ms eager | **ms (CUDA graph)** | vs M |
|---|---|---|---|---|
| LivePortrait M | 28.12 M | 7.23 | **4.27** | 1.00x |
| tiny | 1.56 M | 2.34 | **0.41** | 10.4x |
| small | 2.47 M | 0.51 | **0.53** | 8.1x |
| wide | 3.08 M | 0.48 | **0.50** | 8.5x |
| **xl** | **9.46 M** | 2.27 | **0.69** | **6.2x** |
| xxl | 23.16 M | 2.22 | **1.17** | 3.6x |

**This is the most reusable result in the document.** Capacity costs almost nothing: `xl` is
**3x the parameters of `wide` for +0.19 ms**, and `xxl` is 7.5x the parameters for +0.67 ms.
`xxl` is 82% of M's parameter count and still 3.6x faster, because M is many thin
ConvNeXtV2 blocks while these are few wide ones. Depth costs time; width is close to free.

Two consequences. First, any future motion student should be sized by *accuracy*, not by
parameter count -- the usual FLOP-driven instinct is wrong on this hardware. Second,
**re-check the ranking on the 2050**: at 1/6 the memory bandwidth and 1/4.5 the SM count,
wide layers may stop being free (section 5.3).

*Reading the numbers correctly:* 4.27 ms is M's forward pass alone. The 12.4 ms stage in
section 2 is the whole step as the live demo measures it. **Do not subtract one from the
other** -- an earlier draft of this document did, concluded the non-forward overhead was
5.3 ms, and used that to argue the stage was not worth attacking. Direct profiling of the
stage (contended GPU, medians of 120) gives:

| sub-step | ms | share |
|---|---|---|
| prepare (resize, normalise, upload) | 0.61 | 5% |
| `kp_info` -- M's forward pass | **10.96** | **83%** |
| compose + stitching | 1.80 | 14% |
| **full stage** | **13.26** | |

**The forward pass is 83% of the stage, not 57%.** Attacking the extractor is therefore the
right lever -- which is what section 3.2 does, by running it less often.

#### Quality: three runs, and the gap did not close

21 held-out videos x 24 frames, `evaluate.py --motion` (M still encodes the source once, as
a live session does; only the per-frame extractor changes):

| configuration | DISTS | LPIPS | cost vs M | margin over LivePortrait left |
|---|---|---|---|---|
| **M every frame** | **0.0829** | **0.0899** | -- | 100% |
| LiteMotion `wide` | 0.0889 | 0.1053 | +0.0060 | DISTS 16%, LPIPS 76% |
| LiteMotion `wide2` (fixed objective) | 0.0892 | 0.1083 | +0.0063 | DISTS 12%, LPIPS 71% |
| LivePortrait (teacher baseline) | 0.0900 | 0.1528 | -- | -- |

**+0.0060 DISTS consumes 84% of the student's entire margin over LivePortrait.** That is the
whole reason this component is not shipping.

Three hypotheses were tested and all three failed:

1. **Bad objective.** The render-consistency term composed the student's *driving-frame*
   canonical keypoints against the teacher's *source* canonical -- penalising a mismatch
   deployment never has, since a session encodes the reference once with M and the student's
   canonical head is never consumed. Fixed; `--w-kp` demoted 10.0 to 2.0. Result: `wide2`
   came out **marginally worse** (+0.0063 vs +0.0060), within noise.
2. **Bad metric.** `validate()` had the same mismatch and reported 3.30 px where the
   deployable error is 0.48 px. Fixed. It changed the number, not the conclusion.
3. **Insufficient capacity.** `xl` at 9.46 M -- 3x `wide`, +0.19 ms. Validation plateaued at
   **3.00 px against `wide2`'s 3.18 px (6% better, for 3x the parameters)**, flat from step
   20,000, while training loss kept falling (0.113 to 0.077) -- the signature of fitting the
   training set while validation stands still. The **render-consistency loss ended at the
   identical 0.040** both runs. Geometry improved slightly; perceived output did not.

   **And the two evaluation bases disagree on whether `xl` beat `wide` at all**, by the same
   magnitude in opposite directions:

   | basis | `wide2` | `xl` | difference |
   |---|---|---|---|
   | 21 videos x 24 strided frames | +0.0062 | **+0.0048** | `xl` better by 0.0014 |
   | 12 videos x 40 consecutive frames | **+0.0097** | +0.0109 | `xl` worse by 0.0012 |

   **So 3x the parameters bought nothing measurable at this sample size.** `xl`'s best
   figure, +0.0048, is still above the +0.004 bar below, and on the consecutive-frame basis
   it is nearly twice M-at-rate-4's +0.0059 for comparable time. One detail worth keeping:
   on the consecutive basis `xl`'s *regions* were better than `wide2`'s (eyes 0.0932 vs
   0.0946, mouth 0.1337 vs 0.1372) while the whole frame was worse -- it rendered the face
   better and something outside it worse, most likely the stitched boundary.

**Conclusion: the gap to M is not a supervision gap and not a capacity gap.** The most
likely remaining explanations are that single-frame feed-forward regression has irreducible
error on this target, or that 51k pairs from 403 clips is the data limit. Neither is cheap
to test, and section 3.2 already solves the problem without a new model.

#### What would have to be true for LiteMotion to be worth resuming

- Its cost falls **below +0.004 DISTS**. At that level `xl` at half rate (~1.9 ms stage)
  would beat M at rate 3 (~4.1 ms, +0.0041) on both axes, and the component earns its place.
- Or the 2050 benchmark shows the endpoint missing 20 FPS *even with* M at rate 3, so the
  remaining ~4 ms has to come from somewhere.

Routes not yet tried, in order of expected value: temporal input (two frames, or the
previous code as conditioning) to attack the single-frame limitation directly; distilling
from M's *intermediate features* rather than only its outputs; and more data, which means
the GAGAvatar engine of section 4 rather than more HDTF.

- **Input/output contract is fixed by the payload:** `(1,3,256,256)` in, and out
  `pitch`, `yaw`, `roll` (as degree logits, so `headpose_pred_to_degree` still applies),
  `t` (3), `exp` (21x3), `scale` (1), `kp` (21x3). Keeping this exact dictionary means
  `lite/compose.py` and the codec are untouched and a v2 sender talks to a v1 receiver.
- **Distilled, not retrained from scratch.** Teacher is LivePortrait M itself, on the same
  403-clip corpus already on disk. Supervision is the teacher's outputs directly -- this is
  a regression problem with a known target, far easier than the renderer's was.
- **Loss:** L1 on keypoints and `exp`, geodesic (not L1) on rotation, L1 on `t` and `scale`,
  plus a **render-consistency term**: feed both the teacher's and the student's codes through
  the *frozen* LiteRenderer and penalise the difference in the output image. A 0.5 px
  keypoint error is not equally harmful everywhere, and only the render knows that.
- **Architecture: decide it by wall-clock on the 2050, not by FLOPs, and the two disagree
  here.** JVET's own GFVC lightweighting contributions use depthwise-separable convolutions,
  and they do cut FLOPs -- but a separable convolution is *two* kernel launches and an extra
  round trip to memory in place of one, and this pipeline is launch-bound (section 2). On a
  112 GB/s laptop GPU that can be slower in wall-clock while looking better on paper.
  Benchmark both: separable stacks against fewer, wider standard convolutions. The same
  caution applies to 3.3.
- **Acceptance:** keypoint error small enough that render quality is unchanged -- the
  existing `motion_rate.py` sweep already calibrates this: 0.47 px of keypoint error costs
  +0.0023 DISTS (section 3.2). Budget LiteMotion against that scale.
- **Validate on unseen identities, not unseen frames.** `split.json` is already split by
  video (403 train / 21 val), so held-out frames are held-out people; keep it that way. A
  motion extractor that has seen a face can memorise its geometry, and the failure would
  not show on a frame-level split.
- **The fallback if it does not distil:** half rate with LivePortrait's own M. That alone
  removes ~37% of extraction cost with no new model and no new risk, so LiteMotion is an
  improvement on a working plan rather than a dependency of it.

### 3.2 Scheduler -- THE PLAN OF RECORD for the sender

**This beats LiteMotion.** `lite/schedule.py` (`HoldScheduler`), measured by
`tools/motion_rate.py`.

Measured on the final weights, 12 held-out videos x 40 consecutive frames, three fill
strategies (`tools/motion_rate.py --fill`). DISTS cost against running M every frame:

| M runs | **hold** (causal) | **extrapolate** (causal) | centred (NOT deployable) |
|---|---|---|---|
| every 2nd | **+0.0023** (0.47 px) | +0.0039 (0.58 px) | +0.0011 (0.29 px) |
| every 3rd | **+0.0041** (0.84 px) | +0.0075 (1.08 px) | +0.0020 (0.54 px) |
| every 4th | **+0.0059** (1.05 px) | +0.0104 (1.30 px) | +0.0032 (0.73 px) |

Two results here, and both corrected an earlier plan.

**1. The deployable cost of half rate is +0.0023, not +0.0011.** The figure quoted earlier in
this project came from `centred` interpolation, which blends the analysed frames on *either*
side -- it needs the next one, so at rate 2 the renderer must wait a frame before it can
draw (40 ms at 25 FPS, per hop). A call cannot pay that. `centred` is kept in the tool only
as the upper bound on what any fill could achieve. **Still a good trade:** +0.0023 is about
the size of the entire student-to-teacher gap (0.0022), bought for ~37% of endpoint cost.

**2. Zero-order hold beats first-order extrapolation**, at every rate, by roughly 2x.
Repeating the last analysed frame is better than continuing its velocity. Talking-head
motion is not constant-velocity -- it is jittery about a slowly moving mean -- so
extrapolation amplifies that jitter instead of predicting through it. This was the opposite
of what this document originally proposed.

A useful consequence: **hold at rate 3 (+0.0041) costs about the same as extrapolate at rate
2 (+0.0039)**, so choosing hold buys another third off the extraction cost for free.

**Ship `hold`.** It is also the cheapest possible fill -- a copy, no arithmetic, no state
beyond the last analysed code, nothing to get wrong under CUDA Graphs.

**The one correctness detail, if any blending is ever reintroduced:** a linear blend of two
rotation matrices is not a rotation. Blend, then project back to the nearest member of SO(3)
by SVD -- the orthogonal Procrustes solution, microseconds on a 3x3. Feeding a non-rotation
into the warp reads as a scale wobble. `hold` avoids the issue entirely, since it copies a
matrix that is already a rotation.

#### Scheduling vs distillation, on ONE basis

Both levers attack the same stage, and until 11 Dec they had only ever been measured on
different bases. 12 held-out videos x 40 **consecutive** frames, causal `hold`, same
checkpoint, same frames:

| sender configuration | DISTS | cost vs M-every-frame | est. stage ms |
|---|---|---|---|
| **M every frame** | **0.0638** | -- | 13.3 |
| **M every 2nd (hold)** | **0.0661** | **+0.0023** | **6.6** |
| **M every 3rd (hold)** | **0.0679** | **+0.0041** | **4.4** |
| M every 4th (hold) | 0.0697 | +0.0059 | 3.3 |
| LiteMotion `wide` every frame | 0.0735 | +0.0097 | ~2.9 |
| LiteMotion `wide` every 2nd | 0.0747 | +0.0109 | ~1.7 |

| LiteMotion `xl` every frame | 0.0747 | +0.0109 | ~3.1 |
| LiteMotion `xl` every 2nd | 0.0762 | +0.0124 | ~1.8 |

**Running M on only every 4th frame is both faster and better than either student every
frame.** The students are strictly dominated, which is what moved the sender plan to this
section.

One incidental result worth keeping: LiteMotion at rate 2 adds only **+0.0012** of
interpolation damage against its own rate-1 baseline, where M adds +0.0023. Its codes are
already noisier, so holding them costs relatively less -- a reminder that "cost of
scheduling" is relative to the extractor's own accuracy, not an absolute.

**Recommendation: rate 2 for the first 2050 build, rate 3 if it misses 20 FPS.** Rate 3
costs +0.0041, which is still inside the student-to-teacher gap, and halves the stage again.

**Worth testing next, but not first:** a motion-adaptive rate -- rate 3 when still, rate 2
while talking, rate 1 during fast head turns. The signal is nearly free, because the landmark
tracker already runs on every frame (section 3), so frame-to-frame landmark displacement
costs nothing extra. Establish the fixed-rate baseline before adding it, and re-measure on
the rotation test set: fast head turns are exactly where any fill is weakest, and they are
what the 3D supervision exists to improve.

### 3.3 DenseMotion25D v2

Structure unchanged -- 64x64 flow, 22 parts, depth cue, residual flow, 3 occlusion maps.
The work is purely making it faster, because it is 69% of the renderer:

- **Fuse the 22-way `grid_sample`** into one batched call.
- **Shrink the hourglass** (`motion_block_expansion`, `motion_num_blocks`), which
  `tools/sweep_motion.py` already exists to size.
- **Prune channels** by BatchNorm gamma -- prior art: *A Lightweight Dual-Mode Optimization
  for GFVC* (arXiv 2508.13547).
- **Capture under CUDA Graphs**, then TensorRT fp16. A launch-bound block is exactly what
  graph capture helps most.

Target under 2 ms, which with the generator's 2.03 ms puts the renderer near 4 ms.

### 3.4 Unchanged

`SourceEncoder`, `GeneratorLite`, `lite/compose.py`, `lite/kp.py`, the payload, the reference
cache, and the measured reference-frame selection (median eye openness, mouth shut, frontal,
sharp -- see `TRAINING.md` 3c; maximising eye openness was measured to bake a stare into
every frame).

## 4. Training: supervision changes, architecture does not

Two defects are fixed by the objective and the data, not by layers. Recorded here only so
the architecture is not blamed for them.

**Rotation (`UPGRADE_PLAN.md` 6.7).** Held-out HDTF spans -16.8 to +16.9 deg yaw, with 0% of
frames past 20 deg. The model has never been tested past +/-17 deg and HDTF cannot test it.
GAGAvatar renders the same identity and expression at +/-20/40/60 deg **offline**, on the
Quadro. Mixed supervision: real frames for appearance, renders only for poses real frames
lack.

*Provenance of the 99 ms:* GAGAvatar's full frame costs 99 ms on an RTX 2050, of which its
StyleUNet refiner alone is 78 ms (48.7 M params, 137 GFLOP). Both figures are stated in the
adapter docstring in the teammate's SemFace tree, not measured by this project -- they
should be re-measured before being quoted in the thesis. Either way it is ~10 FPS and
cannot ship.

**Weight the synthetic frames by confidence.** A render at 60 deg is a reconstruction, not a
photograph, and its errors are largest exactly where the supervision is most needed. Without
down-weighting, GAGAvatar's artifacts become the student's learned behaviour. Two cheap
signals: the yaw itself (trust falls with distance from the reference pose), and the
teacher's own occlusion or alpha where available. Mask the background out of the loss
entirely -- GAGAvatar renders black, HDTF does not, and a student that learns to predict
black behind a turned head is worse than one that was never shown the pose.

**Damping (`TRAINING.md` 4e, `UPGRADE_PLAN.md` 6.6).** The trained model moves the eyes at
0.76-0.77x and the mouth at 0.58-0.72x of the real face, on two clips from different
distributions, because L1 + VGG + distillation are all minimised by the conditional mean.
Candidate fixes are objective changes; both are flagged in 6.7 as unsupported by the
literature and to be run as ablations first.

**One fix that does not work, worth recording so it is not tried twice.** An L1 on
frame-to-frame differences -- `|dI_pred - dI_true|` or `|dK_pred - dK_true|` -- does *not*
cure damping. It is still an L1, so it is still minimised by the conditional mean of the
difference, and the mean of a difference the model is unsure about is a small difference. It
replaces one regression-to-mean objective with another. What charges for damping is a term
that is **asymmetric in magnitude** -- the ratio form in 6.6, or an adversarial term -- not
a norm on deltas. (A delta-L1 is still useful on **LiteMotion**, where the target geometry
is known exactly and there is no uncertainty to average over. The distinction is whether the
supervision is deterministic.)

## 5. Budget

Target endpoint, with every v2 item landing. **Speculative: scaled from a shared Quadro,
not measured on a 2050.**

Budget against **40 ms**, not 50: the 10 ms of headroom is what absorbs P95 spikes and
thermal throttling on a thin laptop, and 20 FPS is a floor that has to hold throughout a
15-minute call.

**Revised 11 Dec: LiteMotion is out of the budget, M at rate 2 is in.** The earlier version
of this table budgeted the motion stage at 3.5 ms on the strength of LiteMotion's 0.46 ms
forward pass. That is no longer the plan (section 3.1), and the stage profile is now
measured rather than inferred.

| stage | v1 measured (Quadro) | v2 target (Quadro) | how |
|---|---|---|---|
| crop + track | 8.7 | 8.7 | unchanged |
| motion extract | 13.3 | **6.6** | M at rate 2, `hold` |
| *of which: M forward* | *10.96* | *5.5* | *measured; 83% of the stage* |
| *of which: prepare* | *0.61* | *0.61* | *runs every frame regardless* |
| *of which: compose + stitch* | *1.80* | *0.9* | *skipped with the forward* |
| render: DenseMotion | 3.63 | **1.8** | fuse, shrink, prune, graph |
| render: generator | 2.03 | 2.03 | unchanged |
| decode + encode | 3.7 | 3.7 | unchanged |
| **total** | **31.4** | **22.8** | |
| *same, M at rate 3* | | **20.6** | *costs +0.0041 DISTS* |

Caveat on the absolute numbers: the stage profile was taken with another user's jobs holding
the GPU ~65% busy, so these are **inflated**. The 83/5/14 split between forward, prepare and
compose is the trustworthy part; re-measure the absolutes on a quiet card before quoting
them in the thesis.

**The 2050 is still the only number that matters, and it is still unmeasured.** Section 5.3
estimates it. If the estimate holds, the order of attack after the scheduler is: **crop and
track** -- it becomes the largest remaining stage at 38% of the v2 budget and has never been
touched -- then DenseMotion, then generator width, which costs quality and is therefore last.

### 5.1 Memory, and what still has no budget

v1 measured **221 MiB peak inference VRAM** on a 4 GB card, so the renderer is not the
constraint. But the endpoint budget here counts time only, and three things that occupy the
same 4 GB have never been measured together:

| resident at once | VRAM | measured? |
|---|---|---|
| LiteRenderer + reference cache | 221 MiB | yes (v1) |
| LivePortrait M, or LiteMotion | ? | no |
| face detector + landmark tracker | ? | no |
| the far end's reference cache (bidirectional) | ? | no |
| CUDA context, cuDNN and TensorRT workspaces | ? | no |

**Add a peak-VRAM figure to the 2050 baseline run**, with both directions active, not just a
latency figure. 4 GB is also shared with the display on a laptop. This is a gap in the
plan, not a solved problem.

### 5.2 Acceptance beyond the mean

A median frame time of 50 ms is not the same as a call that feels like 20 FPS. The baseline
run and every later run should report:

- **P95 and P99 frame interval**, not just the median. **20 FPS is the minimum, so the P95
  frame interval -- not the median -- is what must be under 50 ms.** One 200 ms frame per
  second is visible and a median hides it.
- **15 minutes sustained**, with the frame interval plotted over time.
- **Thermal behaviour.** A thin laptop throttles, and a number taken in the first 30 seconds
  is the best case, not the steady state. `lite/thermal.py` already exists for this.
- **No growing backlog** -- the queue depth should be flat, and the live demo already drops
  stale frames rather than queueing them.

### 5.3 RTX 2050 estimate, pending the measurement

Not measured. `/mnt/pasindu_drive/rtx2050_pack/bench2050.py` is ready and takes ~10 minutes
on the laptop; until it runs, every latency figure in this document is a Quadro figure.

| | Quadro RTX 6000 | RTX 2050 (laptop) | ratio |
|---|---|---|---|
| architecture | Turing TU102 | **Ampere GA107** | -- |
| SMs | 72 | **16** | **4.5x** |
| FP32 | 16.3 TFLOPS | ~5.3 sustained | 3.1x |
| memory bandwidth | 672 GB/s | **112 GB/s** | **6.0x** |
| sustained clock | ~1.77 GHz | ~1.3 GHz | 1.4x |
| VRAM | 24 GB | **4 GB**, shared with display | 6x |
| board power | 260 W | **30-45 W** | -- |

**The scaling factor depends entirely on which resource each stage is limited by**, and the
three regimes differ by 4x:

| regime | scales with | factor |
|---|---|---|
| launch / latency-bound | clock | **1.4x** |
| compute-bound | FP32 throughput | **3.1x** |
| bandwidth-bound | memory bandwidth | **6.0x** |

**The subtlety that decides the answer:** this pipeline is launch-bound *on a 72-SM card*.
With 16 SMs each kernel takes ~4.5x longer to execute, so work currently hidden behind
launch latency becomes exposed -- **launch-bound here does not stay launch-bound there.**
1.4x is a floor, not an estimate.

#### Measured roofline, 11 Dec -- and it is far more launch-bound than assumed

Each stage timed at batch 1 and batch 8 on a **quiet** Quadro RTX 6000, fp16, 256 px,
median of 80. `work` is the marginal cost of one more image at batch 8; `launch` is what is
left of the batch-1 time, i.e. the GPU sitting idle between kernels.

| stage | b1 ms | b8 ms | b8/b1 | launch ms | work ms | **launch share** |
|---|---|---|---|---|---|---|
| M (extractor) | 7.75 | 21.71 | 2.80 | 5.76 | 1.99 | **74%** |
| DenseMotion25D | 2.62 | 3.94 | **1.50** | 2.43 | 0.19 | **93%** |
| GeneratorLite | 1.52 | 6.85 | 4.49 | 0.76 | 0.76 | 50% |
| encode_source (once/call) | 0.51 | 1.77 | 3.49 | 0.33 | 0.18 | 64% |

**DenseMotion25D is 93% launch overhead** -- 8x the work costs 1.5x the time. This is the
single most actionable number in the document: CUDA Graphs attacks exactly that 93%, costs
no quality, and the v1 sweep already measured a **2.4x** win from graph replay on the
renderer. Do it before touching architecture.

#### Revised estimate

Scaling each stage by the regime it actually obeys -- launch at the 1.5x clock ratio, work
at 4.0x (a blend of compute 3.1x and bandwidth 6.0x) -- and scaling crop/track and the codec
gently at 1.5-1.8x because they are largely CPU and NVENC:

| stage | 2050 ms | factor |
|---|---|---|
| M forward | 16.6 | 2.14x |
| DenseMotion25D | 4.4 | **1.68x** |
| GeneratorLite | 4.2 | 2.75x |
| **per-frame GPU work** | **25.2** (from 11.9) | **2.12x** |

| endpoint configuration | crop | motion | render | codec | total | FPS |
|---|---|---|---|---|---|---|
| v1, M every frame | 15.7 | 20.2 | 8.6 | 5.6 | **50.0** | **20.0** |
| **v2, M every 2nd** | 15.7 | 10.6 | 8.6 | 5.6 | **40.4** | **24.8** |
| v2, M every 3rd | 15.7 | 7.4 | 8.6 | 5.6 | **37.1** | **26.9** |

**This supersedes an earlier estimate in this document of 13-16 FPS.** That figure applied a
blended 2.0-2.5x to the *contended* stage totals; the measured blended factor is 2.12x, but
the quiet-card baseline is much lower than the contended one, and crop/codec do not scale
with the GPU. **The scheduler alone appears to clear 20 FPS with ~20% margin** *on the
mean* -- but see **5.5**: measured end to end, it improves the mean by 26% and the p95 by
only 4%, and 20 FPS is a floor accepted at p95 (5.2). This table answers the wrong question;
5.5 answers the right one.

**Accuracy: about +-20%, and the risks are no longer about the GPU.**

- **Windows is now the top risk, not the hardware.** 74-93% of this pipeline is per-launch
  overhead, which is CPU- and driver-bound. WDDM's launch path is materially worse than
  Linux's, and it is precisely the part that dominates. If the laptop runs Windows, measure
  there -- a Linux dual-boot number would be optimistic.
- **Crop and track is now PROFILED -- see 5.4 -- and it is 86% one ONNX session.** Its 1.8x
  scaling factor is still a guess, but the shape of the stage is known, and one finding
  there (a silent CPU fallback costing 17x) could invalidate the whole estimate on a
  machine where it triggers.
- **Thermal.** A 30-45 W part throttles within minutes, which bites a 20 FPS *floor* far
  harder than a median. `lite/thermal.py` exists; the acceptance run must be 15 minutes.
- VRAM should not bind -- inference is ~1.5-2.5 GB against 4 GB -- but not with a browser
  and the webapp resident on the same card (5.1).

**It is still an extrapolation. Run `bench2050.py`.**

### 5.4 Crop and track, profiled -- 86% one ONNX session, and a 17x landmine

`lite/fast_landmark.py`, profiled 11 Dec 2026. This stage is 39% of the v2 budget and had
never been broken down. Quadro RTX 6000, 720x1280 input, medians of 60:

| sub-step | ms | share | where |
|---|---|---|---|
| `landmark.onnx` session.run | **7.87** | **86%** | GPU (ONNX, CUDA EP) |
| `crop_image` affine warp | 2.35 | 26% | CPU |
| `cv2.resize` -> 512 cubic | 0.09 | 1% | CPU |
| **steady-state stage** | **9.20** | | matches the webapp's 8.7 ms |
| *face detector* | *17.35* | | *GPU, FIRST FRAME ONLY -- then tracking* |

The detector is not in the recurring cost at all: `LiveCropper` detects once and then
tracks, which is why the stage is 9 ms and not 27. The stage is therefore **one ONNX
session and ~2.4 ms of CPU**.

**The landmine, and the most important result in this section.** ORT's
`CUDAExecutionProvider` requires `libcublasLt.so.13`, which is **not on this system's
library path** -- it ships inside the torch wheel. Import torch before onnxruntime and the
EP loads. Import onnxruntime alone and it falls back to CPU **silently**, where this model
costs **82.8 ms instead of 4.9 -- 17x, with no symptom but a slow call.** The webapp works
today only because it happens to import torch first. `check_landmark_device()` now raises
instead. **Call it at startup on the 2050**: if it triggers there, the endpoint is ~95 ms
and every estimate in 5.3 is void.

**An optimisation that did not work, recorded so it is not retried.** 585 nodes of which
only 58 are Conv/MatMul looks launch-bound, so CUDA graph capture should have been a large
free win. An isolated benchmark said **1.71x**. An interleaved A/B in the real `Cropper` --
12 blocks of 15 calls per arm, alternating -- says **1.12x median, 1.02x at p10, i.e.
nothing.** The 1.71x came from measurement order: three sessions built and timed
sequentially in one process, the later ones inheriting cuBLAS autotuning caches warmed by
the earlier ones. **Never compare two configurations measured one after the other on a
shared GPU; alternate them.** This is the second time in this project that a sequential
benchmark flattered a change.

**What is left to try, in order:**

1. **TensorRT is not installed here.** ORT advertises the EP and falls back to CUDA. TRT
   fuses the glue into the matmuls and runs fp16 -- a different mechanism from graph replay,
   and the only untested lever on the stage's dominant 7.87 ms. Install before `bench2050`.
2. **`crop_image` runs twice per frame** -- once inside `LandmarkRunner.run` (dsize 224,
   scale 1.5) and once in `LiveCropper` (dsize 512, scale 2.3), both on the full frame, for
   ~3.0 ms of CPU. One warp yielding both crops saves ~1 ms *of CPU*, which matters more on
   a laptop than on this box.
3. Not downscaling the camera feed: the warp costs 0.66 ms at 720x1280 and 0.61 ms at half
   that, so frame size is nearly irrelevant to it.

### 5.5 The scheduler fixes the MEAN and not the FLOOR -- measured 11 Dec

`HoldScheduler` is now wired into `webapp/server.py` (`--motion-every`, default 2). Driven
with 81 real frames through `Session.handle`, so this is the whole endpoint including JPEG
decode and encode, not a model benchmark:

| `--motion-every` | analysed | server **mean** | **mean fps** | server **p95** | **p95 fps** | pixel diff |
|---|---|---|---|---|---|---|
| 1 | 81/81 | 50.9 ms | 19.7 | 62.4 ms | **16.0** | -- |
| **2** | 41/81 | **40.1 ms** | **24.9** | 60.2 ms | **16.6** | 1.03/255 |
| 3 | 27/81 | 36.5 ms | 27.4 | 60.0 ms | **16.7** | 1.38/255 |

**The mean improves 26% and the p95 improves 4%.** That is not a measurement artifact, it is
the mechanism: a schedule makes frame time **bimodal**, and p95 samples the expensive mode.
An analysed frame costs exactly what it always did -- the scheduler makes *fewer* frames
expensive, not expensive frames cheaper.

**This matters because 20 FPS is a floor, and section 5.2 says to accept on p95.** The budget
in 5.3 is built from mean stage times and therefore answers the wrong question. Restated
against the right one: **the scheduler alone cannot deliver a 20 FPS floor, however good its
average looks.** It was still the right choice over distillation -- it is strictly better on
both axes (3.1) -- but it is not sufficient.

*Two caveats on the numbers.* They were taken on a Quadro RTX 5000 (cuda:0 was full with
another user's jobs) under contention, so the absolute fps is not this project's reference
figure; and part of the p95 spread is that contention rather than the bimodal split -- for
`every=2` the analysed-frame mean is ~49 ms against a p95 of 60 ms. **The direction and the
mechanism are structural and hold on any card; the magnitudes need a quiet machine.**

#### What actually fixes a p95 floor

1. **Take the extractor off the critical path.** This is the one that follows from the
   scheduler rather than replacing it, and it is nearly free. Holding a code already means
   the renderer tolerates a *stale* code -- so the analysis does not have to finish inside
   the frame that triggered it. Run M on its own CUDA stream or worker thread and let the
   renderer use the newest code available. Every frame then costs crop + render + codec,
   with the extractor overlapping instead of adding. It converts a latency spike into a
   throughput cost, which is exactly the trade a floor wants. The staleness it adds is
   bounded by one analysis interval and is the same kind of error `hold` already charges
   for, so the +0.0023 is an upper bound on the new cost, not an addition to it.
2. **Make the analysed frame itself cheaper.** TensorRT on M, or on `landmark.onnx` (5.4).
   This is the only thing LiteMotion could have done for p95, and it is the reason the
   component is recorded as "resume if the 2050 misses the floor" rather than deleted.
3. **CUDA Graphs on the receiver.** DenseMotion25D is 93% launch overhead (5.3) and the v1
   sweep measured 2.4x from graph replay. It lowers every frame equally, analysed or held,
   so unlike the scheduler it moves the p95 directly.

Order: 1 first (free, and it is the scheduler's own logical conclusion), then 3, then 2.

#### 1 is DONE and it works: `--motion-async`, default on

`lite/async_motion.py`, wired into `webapp/server.py`. One worker thread, its own CUDA
stream, a **one-slot mailbox**: if the extractor is still busy when the next analysis is
due, the frame is **dropped, not queued**. Queueing would build a backlog of codes that are
stale by the time they are used, which is strictly worse than skipping -- the scheduler's
premise is that a slightly old code is fine and a late one is not.

Full endpoint, 81 real frames through `Session.handle` including JPEG decode, crop and
encode, **paced at 30 fps** as a browser sends them:

| sender | mean | **p95** | mean fps | **p95 fps** | analysis rate | pixel diff |
|---|---|---|---|---|---|---|
| sync, every=1 (v1) | 69.4 ms | 84.0 ms | 14.4 | **11.9** | 1.00 | -- |
| sync, every=2 | 51.3 ms | 79.1 ms | 19.5 | **12.6** | 0.51 | 1.17/255 |
| **async, every=1** | **38.9 ms** | **46.0 ms** | 25.7 | **21.7** | 0.46 | 1.82/255 |
| async, every=2 | 38.2 ms | 49.0 ms | 26.2 | **20.4** | 0.47 | 1.73/255 |

**The p95 goes from 12.6 to 21.7 fps -- a 72% improvement, and the first configuration in
this project to clear a 20 FPS floor at p95.** The scheduler improved the p95 by 4%; moving
the same work off the render thread improved it by 72%. The GIL risk named in
`async_motion.py` did not materialise: the extractor's launch-side work overlaps the
renderer's well enough in practice.

**And it makes the schedule redundant on this hardware.** `every=1` and `every=2` reach the
*same* analysis rate (0.46 vs 0.47), because the extractor is already saturated -- the rate
is set by how fast it runs, not by the schedule. So **run `--motion-every 1` with async**:
the extractor goes flat out, drops what it cannot keep up with, and the p95 is slightly
better than with a schedule on top. The schedule becomes a throttle for a *faster* machine,
not a necessity on a slow one.

#### The cost, now measured: `--lag`, and it is NOT free

An earlier draft of this section said the async staleness was "an upper bound on the new
cost, not an addition to it." **That was wrong.** `tools/motion_rate.py --lag L` delays the
filled code stream by L frames, which is exactly what running off-thread does: an analysis
launched on frame `a` is not ready until `a + L`, so **every** frame renders with a code at
least L frames old, including the ones that triggered an analysis. 12 videos x 40
consecutive frames, causal `hold`, DISTS against analysing every frame with zero lag:

| | rate 1 | rate 2 | rate 3 |
|---|---|---|---|
| **lag 0** (inline) | +0.0000 | **+0.0023** | +0.0041 |
| lag 1 | **+0.0042** | +0.0063 | +0.0075 |
| **lag 2** | +0.0077 | **+0.0090** | +0.0099 |
| lag 3 | +0.0099 | +0.0109 | +0.0116 |

**Lag costs about twice what skipping does.** One frame of lag (+0.0042) is dearer than
skipping every other frame (+0.0023). The configuration measured above -- rate ~2, lag ~2 --
costs **+0.0090**, which is almost exactly what LiteMotion `wide` cost (+0.0097), the
student dropped that same morning for being too expensive. **Async buys the p95 at about
the price distillation was refused at.**

One consistent sub-result: as lag rises, the marginal cost of *skipping* falls (+0.0023,
+0.0021, +0.0014, +0.0010). Once a code is already stale, staling it further on half the
frames matters less. That is the second reason async made the schedule redundant.

#### Where the lag comes from -- the GIL is innocent

`async_motion.py` named GIL contention as the risk, and a first reading of the fps numbers
said it had not materialised. The opposite was then suspected: that the render thread won
the GIL and the extractor lost, running ~3x slower off-thread. **Both readings were wrong.**
Interleaved, with both arms on their own CUDA stream and synchronising at the same
granularity:

| condition | inline | on thread | thread costs |
|---|---|---|---|
| GPU to itself | 45.1 ms | 51.0 ms | **1.13x** |
| render loop running | 40.6 ms | 43.3 ms | **1.07x** |

**Being on a worker thread costs 3-18%, not 3x.** The lag is not a threading artifact: it is
simply the extractor's own wall time divided by the frame interval,

    lag (frames) ~= ceil( extraction wall time / frame interval )

and on this shared card, under the full pipeline (crop + render + JPEG all competing),
extraction takes ~85 ms against a ~39 ms frame interval, giving the lag of ~2.2 that was
measured. **So the +0.0090 is a property of a loaded Quadro RTX 5000, not of the design.**
On a quiet card the extractor is ~13 ms against a 33 ms frame, which is lag 1 and
**+0.0042** -- and the floor for any non-blocking design is lag 1, because a code that is
ready in the same frame could only be used by waiting for it, which is what async exists to
avoid.

**The lever is therefore extraction wall time, not threading.** TensorRT on M, and freeing
the card, both move lag directly; a GIL fix would buy 3-18%.

#### And the lag cost itself is measured on near-static content

`tools/eval_video.py` evaluates an arbitrary video across the same rate/lag surface.
Run on `my_video.mp4` -- handheld phone footage, the project's designated realistic clip --
160 consecutive frames:

| | rate 1 | rate 2 | rate 3 |
|---|---|---|---|
| lag 0 | 0.0590 | 0.0589 | +0.0001 |
| lag 1 | +0.0001 | +0.0002 | +0.0003 |
| lag 2 | +0.0003 | +0.0003 | **+0.0004** |

**Flat.** The worst corner costs +0.0004 DISTS where the same corner on HDTF costs +0.0099.
The reason is in the clip's motion statistics, which the tool now prints:

| | yaw span | per-frame pose change |
|---|---|---|
| HDTF held-out | 33.7 deg | -- |
| `my_video.mp4` | **1.5 deg** | 0.16 deg median, 0.53 p95 |

The phone clip is realistic in *capture conditions* and **easier than HDTF in motion, by
~23x in yaw span** -- someone holding a phone and looking at it barely moves their head. It
is a good test of appearance generalisation and a useless one for rate and lag.

**Consequence for the plan: every rate and lag figure in this document is a lower bound.**
Holding and delay are wrong in proportion to how fast the face moves, and neither test set
contains a speaker who turns their head. This is the same gap that motivates the 3D
supervision in section 4, but it is an **evaluation** gap as well as a training one -- a
model trained on 60-degree renders still has nothing to be *tested* on. One recording of a
speaker turning their head and gesturing fixes the evaluation half cheaply, and should come
before any more tuning of the schedule.

*Two measurement lessons, both paid for three times in this project.* Arms compared
sequentially on a shared GPU are not comparable -- a first version of this experiment had
the worker-plus-render-loop arm coming out **faster** than inline-with-the-card-to-itself.
And both arms must synchronise at the same granularity: `torch.cuda.synchronize(device)` is
device-wide and charges the caller for every other stream's work, which made on-thread look
1.75x faster still.

*Same two caveats as above:* Quadro RTX 5000 under another user's load, so the absolute fps
is not the reference figure. The relative result -- async moves the p95 where the scheduler
could not -- is structural.

## 6. What could invalidate this

- **The 2050 measurement.** The entire budget is extrapolated from a card with ~6x the
  memory bandwidth. If the 2050 comes in at 3x rather than 1.5x of the Quadro's time, the
  architecture is wrong, not just slow. **Measure first.**
- **LiteMotion may not distil cleanly.** The renderer distilled well, but M predicts a
  geometric code, and small keypoint errors compound through the warp. The
  render-consistency loss is there for exactly this, and the fallback is half-rate alone with
  the teacher's M -- which still removes 37% of its cost with no new model.
- **Half rate assumes slow motion.** The fill measurements are on talking-head video whose
  yaw never exceeds 17 deg. Fast head turns -- precisely what the 3D supervision exists to
  improve -- are where any fill is weakest, and the two goals therefore pull against each
  other: v2 adds pose range while also analysing half as often. **Re-run
  `motion_rate.py --fill hold` on the rotation test set**, not only on HDTF, and treat the
  motion-adaptive scheduler (3.2) as the mitigation if the gap opens up.
- **Two speed steps and two quality steps pull in opposite directions.** LiteMotion and a
  pruned DenseMotion make the model cheaper while the 3D supervision and the anti-damping
  objective ask it to represent more. Measure quality after *every* speed step, not at the
  end, or the attribution is lost.
## 6b. CUDA graph replay on the renderer -- implemented 11 Dec 2026

`lite/graph_renderer.py`. On by default in `webapp/server.py`; `--no-cuda-graph` disables it.

**Why here and not elsewhere.** The roofline measurement in 5.3 showed DenseMotion25D at
1.50x for 8x the work, i.e. 93% launch overhead. A CUDA graph records the launches once
and replays them in a single call, so it attacks that and nothing else. It changes no
weights and no arithmetic: `verify()` returns a max absolute difference of exactly 0.

| | median | P95 |
|---|---|---|
| eager fp16 | 5.61 ms | 7.38 ms |
| graphed fp16 | **1.99 ms** | **2.45 ms** |
| | 2.82x | **3.01x** |

**The P95 gain matches the median gain**, which is the property the scheduler lacked (5.5:
mean +26%, P95 +4%). A graph lowers every frame equally, so it moves a floor.

**Design: capture once, not once per reference.** The feature pyramid and the motion
reference depend only on the reference portrait, and per frame only x_d, R_d and scale_d
change -- the 70 fp16 values of the packet. Both constants live in static buffers that
`set_reference` refreshes with `copy_`, so changing reference mid-call costs a copy rather
than a re-capture. Capture happens while the reference is being chosen, not on the first
rendered frame. The output buffer is reused by the next replay, which `render` is safe
against because it converts to uint8 immediately.

**It exposed a second win.** The server ran the renderer in fp32 while only the teacher was
halved. Eager that is free -- a launch-bound pipeline never reaches the arithmetic -- but
graphed it costs 1.47x (2.92 -> 1.99 ms). Measured quality cost of switching: +0.0003 DISTS,
eyes -0.0001, mean pixel difference 0.24/255 over 100 driving frames. The two changes are
not additive and only make sense together: fp32 eager to fp16 graphed is **2.6x**.

**Endpoint, interleaved, paced at 30 fps, two runs:**

| | P95 | P95 FPS | renderer stage |
|---|---|---|---|
| eager fp32 | 34.9-36.8 ms | 27.1-28.7 | 8.6-8.8 ms |
| graphed fp16 | **27.1-27.3 ms** | **36.6-37.0** | **2.6 ms** |

First configuration to clear the 20 fps floor with margin on this server. Still a Quadro
RTX 5000 under light background load, not the RTX 2050 the requirement is about.

