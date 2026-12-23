# LiteRenderer: Architecture Upgrades and RTX 2050 Deployment Plan

> **Naming notice, added 13 Dec 2026.** Sections up through **6.6** use "v2" for
> the sender-side speed work (motion scheduling, async extraction, CUDA
> graphs), which is **v1 scope** under the current terminology (`CLAUDE.md`) --
> that work is part of the finished 140 B/frame receiver, `RESULTS.md`
> sections 3-4.6. **Section 6.7 is the actual origin of the current v2**
> (GAGAvatar as a data engine, distilling the whole teacher) and is broadly
> accurate as the original plan, but `RESULTS.md` sections 4d onward and
> `CLAUDE.md` are now the current source of truth for what v2 actually is,
> what was built, and what it measured -- read those first, this plan second.

**Date:** 6 December 2026  
**Purpose:** Train and deploy a lightweight alternative to LivePortrait's warping and generation networks for a real-time semantic video call.  
**Target hardware:** Two laptops, each with an NVIDIA GeForce RTX 2050 Laptop GPU (4 GB VRAM).  
**Minimum requirement:** Sustained 15 FPS in both directions during a live call.  
**v2 requirement (10 December 2026):** **20 FPS is the MINIMUM** -- 50 ms per frame, per
endpoint, sustained and at P95, not a target or a preference. Wherever this document says
15 FPS is the floor and 20 FPS is "preferred capacity", both are superseded for v2: 20 FPS
is the floor and the engineering target is 40 ms median (25 FPS) to leave headroom for P95
and thermal throttling. See 6.7.  
**Status:** Proposed upgrades. The current renderer is implemented and geometry-tested, but not trained. RTX 2050 deployment performance has not yet been measured.

This document supplements `ARCHITECTURE.md` and `README.md`. It does not replace their measured results or describe the proposed upgrades as already implemented.

---

## 1. Requirements and constraints

- Replace only LivePortrait's receiver-side warping network (W) and generator (G) in the first development stage.
- Preserve the existing sender, 69-value motion packet, keypoint composition, stitching, JSCC/VQ pipeline and MuseTalk compatibility.
- Keep all 21 LivePortrait implicit 3D keypoints.
- Use 256 × 256 face crops for initial deployment; retain the optional 512-pixel head for separate experiments only.
- Run the full bidirectional pipeline on both RTX 2050 laptops, not just the renderer in isolation.
- Prefer quality improvements that add little or no inference-time computation.
- Support unseen identities from a single reference image without mandatory per-user training.

The raw semantic motion payload is unchanged:

$$
69 \times 7 \times 15 = 7,245\ \text{bits/s} = 7.245\ \text{kbit/s}.
$$

This excludes audio, transport headers, error protection, reference-image transmission and any other codec overhead. The actual transmitted bitrate must be measured separately.

## 2. Existing implementation and performance

The current architecture uses `SourceEncoder`, `DenseMotion25D` and `GeneratorLite`. The reference feature pyramid is computed once per call. Per-frame processing uses 22 candidate warps (21 keypoints and one background), a 64 × 64 motion hourglass, residual flow and three occlusion maps.

### 2.1 Measured server performance

Measurements reported in `ARCHITECTURE.md`, section 3: Quadro RTX 6000 (Turing), batch 1, FP16 autocast, channels-last, median of 50 iterations, untrained models.

| Model | Parameters | GFLOPs/frame | Eager (ms) | CUDA Graph (ms) |
|---|---:|---:|---:|---:|
| LivePortrait W + G | 100.9 M | 1233.6 | 42.9 | Not measured |
| Lite, width 16 | 2.83 M | 7.1 | 5.3 | 2.15 |
| Lite, width 24 | 3.09 M | 11.3 | 5.5 | 2.27 |
| Lite, width 32 | 3.46 M | 17.2 | 5.8 | 2.75 |
| Lite, width 48 | 4.50 M | 33.8 | 6.6 | 3.78 |

The width-16 student is about 8.1× faster than eager LivePortrait in eager mode and about 20× faster with CUDA Graphs compared with eager LivePortrait. The latter is not a comparison against an equally optimized teacher. These numbers are renderer-only measurements, not live-call FPS or RTX 2050 results. Verify actual teacher output resolution for matched comparisons.

At width 32, the motion network takes 3.63 ms and the generator takes 2.03 ms in individual eager module measurements. The motion cost is approximately independent of generator width. Therefore, profile the motion network and launch overhead before reducing decoder capacity.

The architecture passes 18 geometry checks. No dataset, teacher pass, trained checkpoint or complete live integration is available according to `ARCHITECTURE.md`.

## 3. RTX 2050 performance budget

Each laptop sends and receives simultaneously. It must support outgoing motion extraction as well as incoming rendering, audio-driven lip synchronization and the associated preprocessing, transport and presentation work.

At 15 FPS, the frame interval is:

$$
T_{15} = \frac{1000}{15} = 66.67\ \text{ms}.
$$

Aim for 20 FPS processing capacity (50 ms/frame) to provide headroom. The following values are **engineering targets, not measured or predicted RTX 2050 timings**.

| Component | Target budget (ms) |
|---|---:|
| Outgoing LivePortrait motion extraction | 6 |
| Semantic encoding/decoding | 3 |
| Incoming LiteRenderer | 7 |
| MuseTalk and audio features | 27 |
| Preprocessing, compositing and other processing | 7 |
| Total sequential processing target | **50** |
| Headroom within 15 FPS frame interval | **16.67** |

For a sequential pipeline, estimated processing capacity is `1000 / total_ms`. With concurrent processing, measure the actual steady-state throughput, GPU contention, queueing and end-to-end latency instead of assuming that summing isolated medians predicts FPS. Network and audio buffering delays are separate from this compute budget.

The RTX 2050 has much less VRAM and memory bandwidth than the development Quadro RTX 6000. Measure both laptops independently, as their power limits, cooling and CPU performance may differ. The main deployment risks are MuseTalk latency and combined GPU memory usage.

## 4. Proposed deployment configuration

| Parameter | Initial choice |
|---|---|
| Generator width | 24 (initial deployment candidate) |
| Alternative widths | 16 (fallback), 32 (quality candidate) |
| Motion grid | 64 × 64 |
| Compressed reference channels | 4 initially |
| Keypoints | 21 |
| Candidate warps | 22 |
| Output crop | 256 × 256 |
| Inference batch | 1 |
| Precision | FP16; FP32 for sensitive geometry if needed |
| Execution | Eager baseline, CUDA Graphs, then TensorRT if useful |
| Reference caching | Enabled |
| Motion conditioning | Proposed FiLM blocks |
| Minimum throughput | 15 FPS per direction on both laptops (v1 only) |
| **v2 minimum** | **20 FPS per direction, sustained and at P95 (see 6.7)** |
| v2 engineering target | 25 FPS / 40 ms median, for P95 and thermal headroom |

Width 24 is provisional: it has 59% more FLOPs than width 16 but only 0.12 ms more measured CUDA Graph latency on the server. Width 32 should remain an option if its quality improves and it fits the actual laptop budget. Select the final width using matched quality, latency and VRAM experiments, not FLOPs alone.

## 5. Architecture upgrades

Implement upgrades incrementally behind configuration flags. Retain the current model as the baseline.

### 5.1 Motion-conditioned generator (FiLM) — high priority

The current generator receives motion primarily through warped features and occlusion maps. Add direct motion conditioning to its two 64 × 64 residual blocks, particularly to help synthesize newly visible regions.

Create a small motion MLP from the existing keypoint positions/displacements, pose and scale. Predict per-channel modulation parameters:

$$
 h' = (1 + \gamma(m)) \odot h + \beta(m).
$$

Initialize the final MLP layer to zero so the initial modulation is the identity. Do not reintroduce expensive spatial SPADE blocks. No new transmitted parameters are needed. Benchmark the additional runtime and quality improvement.

### 5.2 Expression-aware local affine correction — high priority

The current backward warp uses the row-vector pose transform:

$$
 A_{\mathrm{pose}} = \left[\frac{s_s}{s_d}R_d^T R_s\right]_{2\times2}.
$$

This is a useful rigid prior, but the projected 2D block is not generally the inverse of the projected forward mapping for out-of-plane rotations. Facial expressions also introduce non-rigid local changes.

Predict a bounded residual 2 × 2 matrix for each of the 21 keypoints:

$$
 A_i = A_{\mathrm{pose}} + \Delta A_i.
$$

Use a small MLP conditioned on existing source/driving motion. Zero-initialize the residual head and regularize corrections to discourage singular, extreme or unstable transforms. Preserve the row-vector backward-sampling convention. Test yaw and pitch using projected synthetic surfaces before training.

### 5.3 Extended reference cache — high priority

Cache reference-only values once per call:

- Source feature pyramid (`f256`, `f128`, `f64`).
- Four-channel compressed source motion features.
- Source keypoint heatmaps and reference geometry.
- Fixed coordinate grids and reusable static tensors.
- Foreground mask and background features, when implemented.

Invalidate the cache when the reference changes. Do not detach or cache learned source features across optimizer updates during training; gradients must reach the source encoder and compression layers. Use graph-compatible fixed buffers at inference.

### 5.4 DenseMotion25D optimization — high priority

Profile the 22-way candidate sampling, hourglass, masks, flow refinement and occlusion heads individually. Verify that candidate warps are batched rather than launched separately in Python. Reuse static tensors and minimize unnecessary allocations, copies and layout conversions.

Test a small set of configurations, changing one dimension at a time:

| Component | Candidate values |
|---|---|
| Motion grid | 64, 48, 32 (64 is the baseline) |
| Compressed appearance channels | 4, 2, 8 |
| Hourglass depth | Current configuration, then 2–4 blocks if compatible |
| `motion_block_expansion` | Current configuration, then smaller variants |
| Generator width | 16, 24, 32 |

A smaller motion grid can reduce fine expression accuracy. Check tensor shapes, skip connections, and geometric consistency for every proposed grid size. Do not remove keypoints or shrink the hourglass unless measurements justify it. Consider structural reparameterization only if the profiler identifies a benefit and fused blocks preserve numerical equivalence.

### 5.5 Enhanced depth conditioning — medium priority

Use source depth, driving depth, depth difference and relative visibility cues to improve out-of-plane rotations and disocclusion. Normalize depth consistently with the existing pose/scale convention. Prefer a compact heatmap representation; compare against the existing depth cue before expanding network capacity.

### 5.6 Foreground/background separation — high priority after baseline

Estimate a foreground mask and an inpainted background once per reference. Reuse the background instead of regenerating it on every frame. Blend the rendered foreground with the cached background using an appropriate mask. This assumes a largely static background; evaluate hair boundaries and moving-camera or moving-background cases.

### 5.7 Higher-resolution flow refinement — conditional

If the 64 × 64 flow fails to capture eyelid, eyebrow or lip motion, add a small zero-initialized residual refinement head at 128 × 128:

$$
 F_{128} = \operatorname{Upsample}(F_{64}) + \Delta F_{128}.
$$

Use the same normalized backward-grid convention and consistent `align_corners=True` for student grid sampling and resizing. Retain the existing multi-scale occlusion gates. Add this head only if it provides a measurable improvement within the latency budget.

### 5.8 Features to defer

Defer receiver-side landmark expansion, multi-plane appearance representations, pseudo-multiview reference banks, recurrent networks, attention-heavy modules and 512 × 512 generation until a specific measured failure justifies them. Optional personalization adapters can be investigated after unseen-identity performance is established.

### 5.9 Proposed data flow

```mermaid
flowchart TD
    A[Reference image] --> B[SourceEncoder]
    B --> C[Cached feature pyramid and source geometry]
    D[69-value motion packet] --> E[Existing codec and LivePortrait composition]
    E --> F[Pose-guided affine with learned residual]
    C --> G[DenseMotion25D]
    F --> G
    G --> H[Multi-scale feature warping and occlusion]
    C --> H
    E --> I[Motion MLP]
    H --> J[GeneratorLite with FiLM]
    I --> J
    J --> K[256 x 256 reconstructed crop]
    K --> L[MuseTalk]
    M[Received audio] --> L
    L --> N[Final compositing and display]
```

## 6. Training upgrades

The largest opportunity is improving quality through supervision without increasing deployment cost. Training-only models and loss heads must be excluded from the exported inference graph.

| Loss / method | Purpose | Priority |
|---|---|---|
| L1 reconstruction | Match real driving frames | Baseline |
| VGG perceptual | Preserve texture and visual structure | Baseline |
| Teacher output distillation | Transfer LivePortrait rendering quality | Baseline |
| Intermediate feature distillation | Learn compatible 2D teacher generator features | High |
| Motion consistency | Match intended head pose and facial motion | High |
| Identity loss (frozen ArcFace) | Preserve reference identity | High |
| Eye/mouth and landmark supervision | Preserve fine facial movements | High |
| Temporal consistency | Reduce flicker without recurrent inference | High |
| Quantization/channel-aware training | Match received motion representation | High |
| Flow regularization | Discourage unstable deformation | Conditional |
| PatchGAN | Improve sharpness | Later |

### 6.1 Distillation and motion supervision

Use pretrained LivePortrait as a frozen teacher. Match both real driving frames and teacher outputs for the exact same source–driving pair. Introduce selected intermediate 2D generator features with trainable projection heads where channels differ. Do not directly force 3D teacher volumes to match 2D student tensors. Remove projection heads after training.

For motion consistency, run generated frames through the frozen LivePortrait motion extractor and compare the relevant pose/expression/keypoint quantities against clean intended motion, accounting for relative-motion composition and source identity. A frozen network must still allow gradients to flow to its image input. Use a differentiable landmark estimator for landmark loss; offline detectors can provide targets but do not themselves support backpropagation.

### 6.2 Temporal consistency

Train with short sequences of 3–5 consecutive driving frames sharing the same reference. Estimate inter-frame optical flow from real frames (e.g., offline) and mask invalid or occluded regions. Penalize motion-compensated differences rather than raw frame-to-frame differences, which would suppress legitimate movement. Keep frame-independent inference.

**Amended 10 December 2026.** Measurement on the trained model found no flicker to suppress: every region of every clip tested reverses direction *less* often than the real face does, and the teacher damps motion harder still. The caution above is therefore the operative half of this section and the flicker-reduction goal is not. The real defect is the opposite one — see 6.6, which supersedes this section's framing.

### 6.3 Quantization and channel-aware training

Use the actual deployed codec rather than arbitrary input noise alone:

1. Begin with clean floating-point motion to learn reconstruction.
2. Mix in reconstructed 7-bit motion values early in training.
3. Introduce actual VQ/JSCC reconstruction errors at deployment-relevant operating points.
4. Optionally include other bit depths, packet loss and burst errors if required by the communication experiments.

For corrupted inputs, retain the clean real frame or clean teacher output as the target. Apply the actual receiver's packet-loss concealment policy for missing packets rather than assuming every dropped packet can be reconstructed exactly. Report clean and degraded-input performance separately. No new semantic bits are required.

### 6.4 Dataset and storage

Start with HDTF, then expand to CelebV-HQ if needed; consider VFHQ for additional high-quality identity diversity. Check dataset access and usage terms. Use identity-disjoint train/validation/test splits and keep project test clips separate. Sample a mixture of easy and difficult source–driving pairs, including head turns, blinks and expressive speech. Preserve consecutive higher-frame-rate segments for temporal training.

Cache motion extractor outputs and landmarks per frame, but teacher renders per source–driving pair. If references are randomized, a single teacher render per driving frame is insufficient. Cache selected pairs and compact features, or compute teacher features online. Avoid storing every full intermediate activation.

Use `/mnt/pasindu_drive` for datasets, cached targets and checkpoints as specified in `ARCHITECTURE.md`. Verify that the SSD is mounted before writing large files; do not fall back to the nearly full root filesystem.

### 6.5 Training stages and hardware

The development server has two Quadro RTX 6000 (24 GB) GPUs and one Quadro RTX 5000 (16 GB) GPU, as reported in `ARCHITECTURE.md`. These Turing GPUs should use FP16 autocast with GradScaler, not native BF16 training. Start with batch 16–32 per GPU; remeasure memory after adding auxiliary losses and temporal sequences. Use the RTX 5000 for teacher preprocessing if available, and scale training to DDP on the two RTX 6000s after validating single-GPU correctness. Availability is subject to shared-server usage.

| Stage | Work |
|---|---|
| 0 | Benchmark the current untrained widths on both RTX 2050 laptops, including MuseTalk and sender motion extraction. |
| 1 | Download teacher weights and a small dataset subset; implement training and overfit a few videos to verify learning. |
| 2 | Train a width-24 baseline with L1, perceptual and teacher output supervision. |
| 3 | Compare FiLM and learned affine residuals using controlled ablations; introduce identity, motion and feature distillation losses gradually. |
| 4 | Add temporal supervision and real quantized/channel-degraded motion. |
| 5 | Expand identity diversity and add background priors; introduce GAN or fine-flow refinement only if needed. |
| 6 | Train/compare width 16 or 32 as indicated by laptop benchmarks and quality results; export the selected model. |
| 7 | Integrate and validate sustained bidirectional calls on both laptops. |

### 6.6 v2: motion fidelity — the model hedges, and the metrics reward it

**Added 10 December 2026, from measurement, not prediction.** This is the first item in
this document backed by a trained model rather than a design argument, and it changes
the priority order in section 10.

#### The finding

Frame-to-frame motion as a fraction of what the real face did, on two clips chosen to be
unalike: `my_video_fixed.mp4` (260 frames, **out of distribution** — portrait phone
video, room lighting, head ~20° off-axis throughout) and `demo_mceachin.mp4` (250 frames,
held-out HDTF, in distribution).

| region | LivePortrait | | **LiteRenderer** | |
|---|---|---|---|---|
| | phone | HDTF | phone | HDTF |
| whole frame | 0.45× | 0.40× | 0.75× | 0.82× |
| eyes | 1.26× | 1.29× | **0.76×** | **0.77×** |
| mouth | 0.83× | 1.00× | **0.58×** | **0.72×** |

**The damping is the finding, and it reproduces.** Eye motion lands at 0.76× and 0.77×
on two clips from different distributions; the mouth at 0.58× and 0.72×. The teacher
over-drives the eyes to the same degree both times (1.26×, 1.29×) and damps the whole
frame harder than the student does. The face is stiff, and a viewer reports the teacher
as better despite the student winning every per-frame score.

A second measurement — landmark aperture, how far the eyes and mouth are *open* rather
than how much they move — does **not** reproduce, and the reason is instructive:

| | eye open vs truth | | lip open vs truth | |
|---|---|---|---|---|
| | phone | HDTF | phone | HDTF |
| LivePortrait | 1.04× | 1.01× | 1.05× | 1.10× |
| **LiteRenderer** | 1.20× | 1.10× | **0.43×** | **1.24×** |

The eyes sit mildly too wide on both (1.20×, 1.10×) — small, same direction, plausibly
real. The lip figures contradict each other outright, and the denominator says why: the
phone subject barely opened their mouth (truth lip-open 0.017) while McEachin is
speaking throughout (0.148). **A ratio against a near-zero baseline is noise**; 0.007
against 0.017 is a trivial absolute difference inflated into "0.43×". The tool now warns
when the baseline is that small. Treat the lip aperture as unmeasured, not as a defect.

**Caveat on the rest:** two clips, two people. The damping ratios agree closely across a
distribution shift, which is the strongest evidence in this section, but widen the sample
with `tools/motion_fidelity.py` before training against these exact targets.

#### Why the metrics missed it

Whole-frame LPIPS against the real frame:

| clip | | mean | median | p90 | frames the teacher wins |
|---|---|---|---|---|---|
| phone | ours | 0.1207 | **0.1195** | 0.1573 | |
| | LivePortrait | 0.1373 | **0.1210** | 0.2335 | **93/260 (36%)** |
| HDTF | ours | 0.1639 | **0.1615** | 0.1830 | |
| | LivePortrait | 0.1670 | **0.1669** | 0.2239 | **124/250 (50%)** |

On a typical frame the two are **tied**, and on HDTF the teacher wins exactly half the
frames. The student's whole mean advantage is the teacher's tail: the teacher attempts the
real expression, sometimes overshoots and pays heavily; the student never commits and
never pays.

**Per-frame LPIPS and DISTS cannot separate "accurate" from "damped."** Averaged over a
clip, hedging wins the number and loses the viewer. This was the fourth time in this
project that a metric disagreed with the eye, and the fourth time the eye was right.

#### Why the model hedges

L1, VGG and teacher distillation are all minimised by predicting the conditional mean.
Faced with an uncertain expression, the loss-optimal output is an average of the
possibilities, which is a damped face. Three regression losses pull that way and only
the region GAN pulls back. Section 4c of `TRAINING.md` records stage 2b moving the
region loss 2.8% in 25,000 steps; read alongside this, that looks less like convergence
and more like the GAN being outvoted.

Note this is the **opposite** failure to the one section 6.2 anticipated. That section
guards against suppressing legitimate movement while reducing flicker. Measurement says
there is no flicker to reduce — every region of every clip tested reverses *less* than
the real face does. The problem is damping, and a naive temporal-consistency loss would
make it worse.

#### Proposed interventions, in order

1. **Motion-ratio loss.** Penalise `|mean|Δŷ| / mean|Δy| − 1|` per region over short
   sequences, so under-movement is charged directly and symmetrically with
   over-movement. This is the one that targets the measured defect; nothing in the
   current objective penalises damping at all. **No prior art was found for this** (search
   10 December 2026) -- either it is novel, or the field names it differently. Do a proper
   literature check before claiming it as a contribution.
2. **Rebalance the GAN against the regression terms.** Raise `--w-gan-region`, or decay
   `--w-l1` and the teacher term over training once reconstruction is established. The
   evidence that the current balance is wrong is the 2.8%/25k-step plateau. **Against the
   grain:** the reenactment literature reports the opposite (more L1 to prevent collapse,
   and one face super-resolution paper decays the adversarial weight while raising L1). See
   the related-work subsection in 6.7 -- run this as a small ablation first, not a full run.
3. **Expression-magnitude supervision.** Compare eye- and lip-close ratios of the render
   against the driving frame through a differentiable landmark estimator. This addresses a
   constant aperture offset, which a motion-ratio loss cannot: it is an offset, not a
   damping. Justified only by the eyes (1.10–1.20× on both clips) and so the weakest of
   the three — the lip aperture measurement did not survive a second clip. Do 1 and 2
   first and re-measure; if the eyes still sit wide once they move the right amount, add
   this.

Items 1 and 3 need short sequences in the batch; the dataset already stores consecutive
frames, so no teacher pass is required.

#### How to know it worked

The acceptance test is the tables at the top of this section, not DISTS or LPIPS. **Target
the eye and mouth motion ratios at 0.9–1.1×** on several clips, with whole-frame LPIPS not
regressing by more than ~0.005. A run that improves LPIPS while the ratios stay
near 0.6× has made the problem worse and the metric better.

```
tools/motion_fidelity.py <compare.mp4> --panels truth,teacher,ours \
    --json-out out.json
```

It takes a `render_video.py --compare` video, prints motion, aperture and the per-frame
LPIPS distribution side by side, and ends with PASS/FAIL against the 0.9–1.1× band. Every
number in this section is its output; the two JSON files are in
`/mnt/pasindu_drive/after_finetune/`, so a v2 run can be compared against them directly.

#### Risk

Pushing a model toward larger motion makes it commit, and committing wrongly costs more
than hedging. Expect per-frame LPIPS to get slightly **worse** while the video looks
better. Decide before training that this is acceptable, or the first evaluation will
read as a regression and get reverted.

### 6.7 v2: 20 FPS on the RTX 2050, with GAGAvatar as an offline data engine

**Added 10 December 2026.** v2 has two parts. They are independent, and only one of them
can fail the project.

#### The requirement

The architecture this plan implies is written out in
`ARCHITECTURE_V2.md`.

**20 FPS on the RTX 2050 = 50 ms per frame, end to end, and it is the MINIMUM.** Not a
target: the floor. It has to hold at P95 and after the laptop has warmed up, which makes the
engineering target 40 ms median. Nothing below matters if it is not met.

For scale, measured on a Quadro RTX 6000 through the live web demo (`webapp/`, 80 frames,
medians, card shared with other users):

| stage | ms | share |
|---|---|---|
| face crop | 8.7 | 29% |
| motion extractor | 12.4 | 41% |
| **LiteRenderer** | **5.3** | **17%** |
| decode + encode | 3.7 | 12% |
| **total** | **30.4** | 32.9 FPS ceiling |

**The renderer is not the bottleneck -- the motion extractor is.** That is now measured
three independent ways, and it sets the order of the speed work below. The RTX 2050 has
roughly 1/6 the memory bandwidth and 1/2 the cores of this card, so 30.4 ms there is
optimistic and the 50 ms budget is genuinely tight.

#### Why a 3D teacher does not conflict with it

GAGAvatar costs **99 ms per frame on an RTX 2050** -- its StyleUNet refiner alone is 78 ms
(48.7 M parameters, 137 GFLOP), per the adapter docstring in the teammate's SemFace tree.
It can never run inside the call.

So it is not a runtime component. It is an **offline data engine** that runs here on the
Quadro and produces training frames. What ships to the laptop is still the 2D LiteRenderer
at 3.46 M parameters. **The teacher costs 0 ms of the 50 ms budget**, which is the only
reason both halves of v2 can coexist.

#### What the data engine is for, measured

Head yaw across 8 held-out HDTF clips, 480 frames, via LivePortrait's own pose estimator:

| | |
|---|---|
| yaw range | **-16.8 deg to +16.9 deg** |
| median absolute yaw | 4.9 deg |
| frames beyond 20 deg | **0.0%** |
| frames beyond 45 deg | 0.0% |

**HDTF contains no head rotation.** The model has never been tested past +/-17 deg, and no
amount of training or evaluating on HDTF could change that, because the supervision does
not exist. The user's own phone clip sits at ~20.7 deg median -- already outside HDTF's
entire range -- and the student still won whole-frame LPIPS there (0.1042 vs the teacher's
0.1303), which is weak but real evidence that it does not collapse immediately past the
training range.

A one-shot 3D avatar can render the same identity and expression at poses the camera never
captured. That is the unlock, and it is the only route to rotation coverage that does not
require a new dataset -- relevant because HDTF is the approved dataset and VFHQ and
CelebV-HQ are not.

#### Teacher choice: GAGAvatar

| | GAGAvatar (NeurIPS'24) | OMG-Avatar (CVPR'26) |
|---|---|---|
| licence | **MIT** | **none** (`license: null` via the GitHub API) |
| stars / last push | 629 / Nov 2026 | 21 / Jul 2026 |
| training code | **released** | inference only |
| already vendored here | **yes**, `semface/third_party/GAGAvatar` | no |
| shoulders | head only | head + shoulders |
| LOD control | no | 3 levels |

OMG-Avatar is newer and claims to beat GAGAvatar, and it renders shoulders, which matters
for video-call framing. It was rejected anyway: **no licence means no rights granted**, and
a student distilled from it is arguably a derivative work -- a real problem for a thesis
that gets submitted and possibly published. The README's "academic research purposes only"
does not fix that, because there is no licence for it to qualify.

The fidelity argument for OMG-Avatar is also weaker than it first looks. Its own LOD levels
span PSNR 22.18 to 22.72 on VFHQ; that entire range is smaller than the student's current
error. What a data engine needs is **plausible novel poses and throughput**, not maximum
fidelity.

The choice is also cheap to reverse: OMG-Avatar's README sends you to GAGAvatar to install
the 3DGS renderer, and it reuses GAGAvatar's FLAME tracker. Both teachers sit on the same
plumbing, so swapping later is a swap, not a rebuild.

#### Boundary with the teammate's work

`semface/semface/render/fast_refiner.py` **is already a GAGAvatar distillation** -- it
replaces the StyleUNet refiner (78 ms of GAGAvatar's 99 ms) with a small student, and two
`train.refiner.train` runs have been training it. Building "a student from GAGAvatar"
without agreeing a boundary duplicates that work.

The split that does not overlap:

- **Teammate:** make one stage of the 3D pipeline fast; keep the pipeline.
- **This project:** replace the pipeline -- no rasterizer and no FLAME tracking at
  inference -- with a 2D warp student trained on its renders.

Settle this before either side builds.

#### Steps, in order

**Speed track. This decides whether v2 succeeds, so it goes first.**

1. **Benchmark the RTX 2050.** `/mnt/pasindu_drive/rtx2050_pack`, `python bench2050.py
   --target-fps 20`, about ten minutes. Every latency number in this document is
   extrapolated from a shared Quadro; the 50 ms budget is currently unallocated. **This is
   the gate.** Alternative, and more convincing for a demo: copy `webapp/` and the
   checkpoint to the laptop, run the server there, and read the page's own round-trip tile.
2. **Half-rate motion extraction, filled by zero-order hold.** The largest lever, and
   re-measured causally on 10 December 2026: **+0.0023 DISTS**, removing ~37% of endpoint
   cost. The `+0.0011` quoted earlier in this document came from *centred* interpolation,
   which needs the next analysed frame and so adds a frame of latency -- not deployable.
   Holding the last analysed code also beat extrapolating its velocity by about 2x at every
   rate, because talking-head motion is jittery rather than constant-velocity. See
   `ARCHITECTURE_V2.md` 3.2. The motion extractor is 41% of the frame, the renderer 17%.
3. **TensorRT fp16** for the renderer and the motion extractor; CUDA Graphs first if
   TensorRT stalls (section 7). Check JVET's decoder-side lightweighting here too --
   depthwise separable convolutions, and the contribution that removes the decoder-side
   analysis model, which targets this pipeline's largest stage (related work below).
4. **Narrow the width, 32 to 24**, only if 1-3 leave it short. This is the only step that
   costs quality, so it is last.

**Quality track. Additive, changes no runtime cost, can run in parallel.**

5. **Build `diff-gaussian-rasterization-32d` and render one GAGAvatar frame.** Second gate.
   It does not import in either venv today, and `nvcc` here is 12.0 while torch is built
   against CUDA 13.2 -- a mismatch that commonly breaks these extensions. The source is
   vendored in the teammate's tree, so this is a conversation with them, not a unilateral
   build.
6. **Render novel poses** of HDTF identities at yaw 0, +/-20, +/-40, +/-60 deg, holding
   expression fixed per pose set.
7. **Retrain with mixed supervision:** real HDTF frames for appearance, GAGAvatar renders
   only for the poses real frames lack. A student taught only on renders inherits the
   teacher's black background, FLAME-limited mouth interior, absent tongue and static hair.
   Keep the LivePortrait 140 B/frame payload unchanged so only the supervision varies and
   the result stays comparable to v1.

#### Related work, and two places it contradicts this plan

Searched 10 December 2026. **Caveat: these come from abstracts and search summaries, not
full readings.** Verify before citing any number in the thesis.

**Prior art for the speed work, worth citing:**

- *A Lightweight Dual-Mode Optimization for Generative Face Video Coding* --
  <https://arxiv.org/pdf/2508.13547>, Neurocomputing 2026. Architectural redesign plus
  **adaptive channel pruning** to cut GFVC decoder complexity while holding reconstruction
  quality. This is prior art for the gamma-based channel pruning already proposed in
  section 6.3 / 6.5, and it should be cited rather than re-derived.
- **JVET has already contributed lightweighting work.** Two threads matter here: using
  depthwise separable convolutions inside the GFVC model, and a contribution that **removes
  the analysis model on the decoder side**. The second is aimed at exactly the stage that
  dominates this pipeline -- the motion/analysis stage is 41% of the measured frame and the
  renderer only 17% -- so it belongs in the step 2-3 design, not just the bibliography.
- *Generative Models at the Frontier of Compression: A Survey on Generative Face Video
  Coding* -- <https://arxiv.org/html/2506.07369>. The overview this project already uses for
  the metric correlation table in section 4b.
- **Standardization status:** GFVC is in the SEI track. A draft amendment to VSEI carries the
  GFVC SEI approach and is expected to become a new version of ITU-T H.274 / ISO/IEC
  23002-7. The first proposal was JVET-AC0088 (January 2023). Relevant to the
  `motion_codec.py` SEI alignment item.

**The opposite bet, worth one paragraph in the thesis:**

- *ReGenVC: End-to-End Real-Time Generative Video Coding at Ultra-Low Bitrate* --
  <https://arxiv.org/pdf/2607.28144>. Replaces the low-capacity keypoint-warping decoder
  with a distilled video-diffusion transformer: heavier but stronger, and reports real-time
  decoding on several GPUs. It is the inverse of the bet made here (shrink the warping
  decoder), so stating why this project chose the other direction -- a 4 GB laptop GPU --
  is a stronger framing than ignoring it.

**Two places the literature does not support section 6.6, recorded so neither is built on
a false premise:**

1. **6.6 intervention 2 (raise the GAN weight against L1) is contrarian.** Reenactment work
   reports the opposite: fixed loss weights rather than scheduling, and *more* L1 weight to
   stop the generator collapsing; one face super-resolution paper (Journal of Imaging, 2025)
   deliberately **decays** the adversarial weight and **raises** L1 over training to improve
   high-frequency reconstruction. Reference points found: L1 weight 10-20 whole-image with a
   perceptual weight of 10, and 5 on the face region. The defect measured in 6.6 is damping
   rather than collapse, so the suggestion may still be correct for this case -- but it is
   against the grain, and it should be run as a small ablation before a full training run.
2. **6.6 intervention 1 (motion-ratio loss) has no prior art that this search could find.**
   No reenactment or GFVC work was located that penalises *under*-movement. That means it is
   either novel -- in which case it is a thesis contribution and needs a proper literature
   review to claim -- or the field uses a different term for it. Do not treat it as a known
   technique.

#### Acceptance

Two numbers, and both are required:

- **20 FPS measured on the RTX 2050**, 15 minutes, no growing backlog.
- **LPIPS versus yaw** on a test set that actually contains rotation. HDTF cannot serve as
  that test set -- see the table above -- so building it is part of the work, not an
  afterthought. Report the motion-fidelity ratios from 6.6 alongside it.

#### Risks

- GAGAvatar's renders are not photographs. Mixed supervision is not optional.
- Monocular-trained 3D avatars lose robustness at large viewpoints; the OMG-Avatar paper
  reports artifacts past roughly +/-60 deg. The realistic gain is 17 deg to ~60 deg, not
  profile views.
- Steps 2-4 shrink or cheapen the model while 6-7 ask it to represent more poses. Those
  pull in opposite directions. Measure quality after every speed step, not at the end.

## 7. Runtime optimization and integration

- Use `eval()` and `torch.inference_mode()` for deployment; keep inference separate from training.
- Use FP16 where stable; retain sensitive sampling/pose operations in FP32 if numerical tests show a need.
- Benchmark channels-last and standard layouts rather than assuming one is universally faster.
- Capture CUDA Graphs with fixed batch-1 input shapes, update input buffers before every replay, and verify that changing motion produces changing output. Account for graph-private memory pools.
- Benchmark TensorRT FP16 with fixed shapes and compatible sampling operations if conversion is practical. Check output quality against eager PyTorch.
- Preallocate reusable buffers and avoid per-frame CPU/GPU synchronization, allocations and unnecessary tensor copies.
- Keep reconstructed crops, MuseTalk inputs/outputs and compositing tensors on GPU wherever possible. A final transfer for display may still be required.
- Cache only genuinely reusable MuseTalk and audio-processing state. Its prepared-avatar optimizations may not directly apply to dynamically generated faces.
- Pipeline outgoing and incoming tasks with bounded queues. Measure contention before adding concurrent CUDA streams. Avoid an accumulating frame backlog; record dropped frames rather than counting repeated frames as successful output.
- Integrate a selectable `--renderer lite` path while retaining LivePortrait for fair comparison and debugging.
- Keep total VRAM within the available laptop budget, including sender, receiver, MuseTalk, audio models, runtime workspaces, CUDA contexts and display overhead.

### 7.1 Longer-term upgrade: joint audio-conditioned rendering

If optimized MuseTalk prevents the full pipeline from meeting 15 FPS, investigate a small audio-conditioned mouth refinement head or a joint renderer distilled from LivePortrait and MuseTalk. Use received audio features to condition lower-face synthesis, with lip-sync, reconstruction, identity and temporal supervision. Evaluate audio context latency and lip-sync quality. This is a separate research extension, not required for the first LiteRenderer implementation; it may change internal audio processing but should preserve the existing motion payload.

## 8. Benchmark and acceptance criteria

### 8.1 Measurement protocol

1. Test each RTX 2050 laptop while plugged in and using its normal performance mode; record GPU power limit, software versions and model configurations.
2. Warm up models and exclude compilation, CUDA Graph capture and reference preparation from steady-state timings; report startup costs separately.
3. Use synchronized wall-clock or CUDA-event measurements as appropriate. Report median, P95 and P99 for module latency.
4. Measure standalone renderer widths 16, 24 and 32 in eager and CUDA Graph modes, then benchmark the complete sender/receiver stack.
5. Run at least 15 minutes of simultaneous bidirectional calls, including representative speech, head movement, blinking and challenging expressions.
6. Log unique output frames per second, dropped/duplicated frames, queue length, audio/video synchronization, peak allocated/reserved VRAM, GPU temperature, power and clock speeds on both laptops.
7. Compare trained models with LivePortrait at matched output resolution, precision, hardware and optimization mode where supported. Report optimized vs eager results separately.

### 8.2 Acceptance targets

| Criterion | Requirement / proposed target |
|---|---|
| Full live call throughput | At least 15 unique reconstructed/displayed FPS per direction on both laptops, with no sustained backlog |
| Test duration | At least 15 minutes |
| **v2 minimum throughput** | **20 FPS (50 ms/frame) per direction, as a floor: sustained over 15 minutes and at P95, not on average** |
| v2 engineering target | 25 FPS / 40 ms median, so P95 and thermal throttling still clear the floor |
| v2 frame-interval distribution | Report P95 and P99, plus the interval plotted over the full 15 minutes |
| Renderer latency | Aim for ≤ 7 ms median; revise based on measured full-pipeline headroom |
| End-to-end latency | Measure and report separately from throughput; avoid growing queues |
| VRAM | Fits available RTX 2050 VRAM without OOM or sustained memory paging |
| Payload compatibility | Existing 69 values and existing codec unchanged |
| Quality | Compare with LivePortrait on identical held-out clips; establish acceptable LPIPS/identity/motion trade-offs from experiments |
| Lip synchronization | Compare before and after MuseTalk; report LSE-C/LSE-D and qualitative results |
| Temporal stability | Report motion-compensated temporal error and inspect flickering |

An isolated renderer FPS greater than 15 does not satisfy the full-call requirement. Neither does the server's reported 2.27 ms CUDA Graph time establish the same performance on a laptop. The suggested module budgets are provisional and can be reallocated after real measurements.

### 8.3 Result table (to fill after testing)

| Model / mode | Laptop | Renderer P50 / P95 (ms) | Full-call FPS TX / RX | Peak VRAM | Notes |
|---|---|---|---|---|---|
| LivePortrait baseline | A | TBD | TBD | TBD | |
| LivePortrait baseline | B | TBD | TBD | TBD | |
| Lite w16, CUDA Graph | A/B (separate runs) | TBD | TBD | TBD | |
| Lite w24, CUDA Graph | A/B (separate runs) | TBD | TBD | TBD | |
| Lite w32, CUDA Graph | A/B (separate runs) | TBD | TBD | TBD | |
| Selected trained model + MuseTalk | A/B (separate runs) | TBD | TBD | TBD | |

## 9. Suggested code changes and verification

The following are proposed implementation locations based on the file layout in `ARCHITECTURE.md`; inspect the actual code before changing interfaces.

| File | Proposed work |
|---|---|
| `lite/kp.py` | Retain backward row-vector convention; add optional affine residual support and depth features. |
| `lite/motion.py` | Reference compression cache, profiling, configurable hourglass and optional 128-pixel residual flow. |
| `lite/generator.py` | Optional FiLM-conditioned residual blocks and cached-background blending. |
| `lite/model.py` | Expose configurable upgrades, reference cache lifecycle and fixed-shape inference path. |
| `tools/check_geometry.py` | Add projected yaw/pitch, mixed precision and extreme-motion tests. |
| `tools/bench.py` | Add laptop module benchmarks, CUDA Graph correctness and latency percentiles. |
| Training/data modules (to implement) | Pair sampling, teacher caches, loss functions, temporal and channel-aware training. |
| Live-call integration | Selectable renderer, GPU-resident MuseTalk path, end-to-end timing and queue instrumentation. |

Additional checks:

- [ ] Existing 18 geometry tests still pass.
- [ ] Synthetic yaw/pitch/roll and scale projections validate backward sampling.
- [ ] FP16 output and warp accuracy remain acceptable relative to FP32.
- [ ] CUDA Graph replay updates motion and reference buffers correctly.
- [ ] Source encoder and new motion modules receive finite gradients and update during training.
- [ ] Tiny-dataset overfit demonstrates that the training pipeline can learn.
- [ ] Cache invalidation is correct when changing references or ending calls.
- [ ] Actual quantized and channel-reconstructed packets produce stable outputs.
- [ ] Exported inference excludes training-only networks and losses.

## 10. Implementation priority

| Priority | Upgrade |
|---|---|
| P0 | **Benchmark the complete pipeline on the RTX 2050 against the 20 FPS / 50 ms v2 requirement (6.7). Still unrun; every latency figure is extrapolated from a shared Quadro.** |
| P0 | Half-rate motion extraction: the motion extractor is 41% of the frame, the renderer 17%, and causal half rate costs +0.0023 DISTS (6.7 step 2). |
| P0 | Establish the training baseline and identity-disjoint validation sets. |
| P1 | GAGAvatar as an offline data engine for head poses HDTF does not contain (held-out HDTF stops at 16.9 deg yaw). Gated on the 3DGS rasterizer building (6.7 step 5). |
| P1 | Extended reference caching, CUDA Graphs and GPU-resident integration. |
| P1 | Motion-conditioned FiLM and learned local affine correction (ablate independently). |
| P1 | **Motion-fidelity objective (6.6): the trained model moves the eyes at 0.76–0.77x and the mouth at 0.58–0.72x of real motion, on two clips from different distributions. Measured on a trained model, not predicted — raised to P1 on 10 December 2026.** |
| P1 | Feature distillation, motion/identity supervision, temporal and quantization-aware training. |
| P2 | Profile and tune DenseMotion25D; add enhanced depth and cached background priors. |
| P2 | Channel-aware fine-tuning, TensorRT optimization and width selection. |
| P3 | Fine flow refinement, GAN, structural reparameterization or personalization only as justified. |
| P3 | Joint audio-conditioned rendering if MuseTalk remains the bottleneck. |

For ablations, begin with original LivePortrait and the current width-24 student. Compare FiLM, affine correction, enhanced supervision, temporal training and channel-aware training independently or in clearly documented cumulative stages. Use consistent data splits and comparable training budgets. Select the final model by the quality–latency–memory trade-off rather than the smallest FLOP count.

## 11. Final recommendation

Keep the current 2.5D motion and multi-scale feature warping architecture. Use width 24 as the initial deployment candidate, width 16 as the fallback, and width 32 as a quality-oriented alternative. Prioritize training-only quality improvements and GPU execution optimization before adding expensive rendering modules.

The immediate next step is to establish the actual full-call latency and VRAM budget on both RTX 2050 laptops. If the full system cannot sustain 15 FPS, identify whether MuseTalk, the sender's motion extractor, dense motion, GPU memory pressure or another stage is responsible before further shrinking the student.

The primary deliverable is a trained, payload-compatible renderer with demonstrated 15 FPS bidirectional semantic video communication on the target laptops. Neither reconstruction quality nor that deployment target has been verified yet.

## References and basis

- `ARCHITECTURE.md` — implemented model, server measurements, geometry checks and hardware/storage status (6 December 2026).
- `README.md` — original design, proposed training plan, datasets, evaluation and related work (26–27 November 2026).
- LivePortrait: <https://arxiv.org/abs/2407.03168>
- MobilePortrait: <https://arxiv.org/abs/2407.05712>
- SuperFace: <https://arxiv.org/abs/2403.17883>
- MuseTalk: <https://github.com/TMElyralab/MuseTalk>

External links are included for technical background. This plan consolidates the supplied project documents and discussion; it is not an independent reproduction of their measurements or a new literature review.
