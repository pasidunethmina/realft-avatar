# LiteRenderer: results to date

**Project:** SemCom-FYP, receiver-side semantic video codec
**Date of this report:** 11 December 2026
**Reference checkpoint:** `w32_stage2b`, step 25,000

A status report of measured outcomes. Every number is stated with the basis it was measured
on; where two bases disagree, both are given. Claims that are estimated rather than measured
are marked as such, and the one unverified claim that matters most is named in section 7.

---

## 1. What the system is

A talking-head video call that transmits **140 bytes per frame** instead of a video stream.
The sender extracts a semantic code of the speaker's face -- expression, head rotation,
translation, scale -- and the receiver re-renders the speaker's face from a single reference
image plus that code.

| | |
|---|---|
| payload | 70 fp16 values = **140 B/frame** (21x3 expression, 3 Euler angles, 3 translation, 1 scale) |
| receiver | **LiteRenderer**, 3.46 M parameters, 17.2 GFLOPs/frame at 256x256 |
| teacher | LivePortrait's warping network + SPADE generator, **100.9 M parameters, 1,234 GFLOPs** |
| compression of the model | **29x fewer parameters, 72x fewer FLOPs** |
| training data | HDTF, 424 clips, 403 train / 21 validation, split **by video** |

The receiver is a distilled student of LivePortrait, trained with L1, VGG perceptual loss,
teacher distillation and a region-weighted GAN on eyes and mouth.

---

## 2. Headline quality result: the student beats its teacher

21 held-out videos (unseen identities), 24 frames each. Lower is better except PSNR/SSIM.

| metric | **LiteRenderer 3.46 M** | LivePortrait 100.9 M | improvement |
|---|---|---|---|
| **DISTS** | **0.0829** | 0.0900 | **7.9% better** |
| **LPIPS** | **0.0899** | 0.1528 | **41.2% better** |
| VGG | 0.4627 | 0.6217 | 25.6% better |
| PSNR | 23.33 dB | 19.29 dB | +4.05 dB |
| SSIM | 0.760 | 0.609 | +0.151 |
| eyes: DISTS | **0.1066** | 0.1443 | 26.1% better |
| eyes: LPIPS | **0.0774** | 0.1923 | 59.8% better |
| mouth: DISTS | **0.1342** | 0.1755 | 23.5% better |
| mouth: LPIPS | **0.0967** | 0.2102 | 54.0% better |

DISTS and LPIPS are reported together throughout, and lead the reporting, because they are
the metrics that correlate with human judgement on this content: **DISTS 0.86 and LPIPS 0.85
against mean opinion score, versus SSIM 0.53 and PSNR 0.52** (GFVC survey, Table 5). PSNR and
SSIM are included for completeness and should not be used to rank these models.

**How a student beats its teacher.** Not by being a better model -- by inheriting the
teacher's geometry while avoiding its artifacts. LivePortrait's generator introduces
high-frequency texture that the perceptual metrics penalise; the student, trained to match
the teacher's *output* under a perceptual objective, learns the geometry and not the
artifacts. The honest framing for the thesis is **"comparable or better perceptual quality at
29x fewer parameters"**, not "a better model".

**One limitation measured and not hidden.** On an out-of-distribution phone video, the
whole-frame advantage held (LPIPS 0.1042 vs 0.1303) but the eye and mouth advantage did not.
Region quality on unseen capture conditions is weaker than on HDTF.

---

## 3. The sender: scheduling beat distillation

The receiver was never the bottleneck. Measured on a Quadro RTX 6000, the endpoint divides as:

| stage | ms | share |
|---|---|---|
| face crop + landmark tracking | 9.2 | 29% |
| **LivePortrait motion extractor** | **13.3** | **41%** |
| LiteRenderer | 5.3 | 17% |
| JPEG decode + encode | 3.7 | 12% |

So v2 work targeted the extractor. Two approaches were tried.

### 3.1 Distillation: a negative result

**LiteMotion**, a small student of the 28.1 M-parameter extractor. Three 60,000-step runs:
`wide` (3.08 M), `wide2` (corrected objective), `xl` (9.46 M). All three were **beaten on
both time and quality** by simply running the original extractor on fewer frames.

| sender | DISTS | cost vs analysing every frame |
|---|---|---|
| extractor every frame | 0.0638 | -- |
| extractor every 2nd frame | 0.0661 | **+0.0023** |
| extractor every 3rd frame | 0.0679 | +0.0041 |
| extractor every 4th frame | 0.0697 | +0.0059 |
| LiteMotion `wide` every frame | 0.0735 | **+0.0097** |
| LiteMotion `xl` every frame | 0.0747 | +0.0109 |

*(12 held-out videos x 40 consecutive frames, causal fill.)*

**Running the teacher's extractor on only every 4th frame is both faster and better than the
distilled student on every frame.** Three hypotheses for the gap were tested and all failed:
a corrected objective, a corrected validation metric, and 3x the capacity. The gap is
neither a supervision gap nor a capacity gap, and the most likely remaining explanations are
irreducible error in single-frame feed-forward regression, or the data limit of 51k pairs
from 403 clips.

### 3.2 One reusable architecture finding

Graph-captured latency of the motion students, same card:

| model | params | ms | vs the 28.1 M teacher |
|---|---|---|---|
| teacher extractor | 28.12 M | 4.27 | 1.0x |
| 1.56 M | 1.56 M | 0.41 | 10.4x |
| 3.08 M | 3.08 M | 0.50 | 8.5x |
| 9.46 M | 9.46 M | 0.69 | 6.2x |
| 23.16 M | 23.16 M | 1.17 | 3.6x |

**Capacity is nearly free: 3x the parameters costs +0.19 ms, and 7.5x costs +0.67 ms.** A
23.16 M model at 82% of the teacher's parameter count is still 3.6x faster, because the
teacher is many thin blocks and these are few wide ones. **Depth costs time; width is close
to free.** On this class of hardware a model should be sized by accuracy, not by parameter
count or FLOPs. The same result holds independently for the receiver's dense-motion network.

---

## 4. The requirement that reshaped the work: 20 FPS is a floor, not an average

The target is **20 FPS sustained on an RTX 2050 laptop GPU (4 GB)**, i.e. 50 ms per endpoint,
**at P95 and over a 15-minute call** -- not a median.

That distinction turned out to decide the design.

| sender configuration | mean FPS | **P95 FPS** |
|---|---|---|
| extractor inline, every frame (v1) | 14.4 | **11.9** |
| extractor inline, every 2nd frame | 19.5 | **12.6** |
| **extractor off the render thread** | 25.7 | **21.7** |

*(Full endpoint, 81 real frames through the live server including decode, crop and encode,
paced at 30 FPS. Quadro RTX 5000 under another user's load, so the absolute figures are not
a reference -- the relative result is.)*

**Scheduling improved the mean by 26% and the P95 by 4%.** That is the mechanism, not noise:
a schedule makes frame time *bimodal*, and P95 samples the expensive mode. An analysed frame
costs what it always did; the scheduler makes fewer frames expensive, not expensive frames
cheaper.

**Moving the same work off the render thread improved the P95 by 72%**, and is the first
configuration in this project to clear a 20 FPS floor at P95. It is sound because holding a
code already establishes that a slightly stale code is acceptable -- so the analysis need not
finish inside the frame that triggered it. One worker thread, its own CUDA stream, and a
one-slot mailbox that **drops** rather than queues, because a queued code is stale by the
time it is used.

### 4.1 And it is not free -- the cost, measured

Running off-thread means every frame renders with a code at least L frames old, including the
frames that triggered an analysis. DISTS cost against analysing every frame with zero lag:

| | every frame | every 2nd | every 3rd |
|---|---|---|---|
| **inline (lag 0)** | +0.0000 | **+0.0023** | +0.0041 |
| lag 1 frame | **+0.0042** | +0.0063 | +0.0075 |
| lag 2 frames | +0.0077 | **+0.0090** | +0.0099 |
| lag 3 frames | +0.0099 | +0.0109 | +0.0116 |

**Lag costs about twice what skipping does.** One frame of lag is dearer than skipping every
other frame. The lag is not a threading artifact -- being on a worker thread costs only
3-18% -- it is simply

    lag (frames) = ceil( extraction wall time / frame interval )

so on a quiet machine the extractor's ~13 ms against a 33 ms frame gives **lag 1 and
+0.0042**, which is the floor for any non-blocking design. The +0.0090 measured above is a
property of a contended shared GPU, not of the design.

**The engineering lever is therefore extraction wall time, not threading.**

### 4.3 Measured on three clips, including one with real head motion

Rate and lag are costs that scale with how fast the face moves, so the content they are
measured on decides the number. Until 11 Dec 2026 both available test sets were nearly
still, and this section said so. `matric_comparison.mp4` closed that gap:

| clip set | yaw span | per-frame pose change (median / P95) |
|---|---|---|
| HDTF held-out, 21 videos | 33.7 deg (-16.8 to +16.9) | -- |
| `my_video.mp4`, handheld phone, 160 frames | **1.5 deg** | 0.16 / 0.53 deg |
| **`matric_comparison.mp4`, 300 frames** | **87.3 deg** (-43.0 to +44.4) | **0.48 / 4.75 deg** |

The worst corner of the rate/lag surface (every 3rd frame, 2 frames of lag), against
each clip's own rate-1 lag-0 baseline:

| clip | baseline DISTS | worst-corner cost |
|---|---|---|
| HDTF held-out | 0.0638 | **+0.0099** |
| `my_video.mp4` | 0.0590 | +0.0004 |
| `matric_comparison.mp4` | 0.1106 | **+0.0015** |

**This refutes the prediction that stood in this section.** It said the HDTF figures
"may understate what an animated speaker costs" and that rate and lag costs should be
read as lower bounds. The clip with 2.6x HDTF's yaw span pays **a sixth** of HDTF's
staleness cost, not more.

**The reason is in the baseline column.** This clip's rate-1 lag-0 DISTS is 0.1106 --
73% worse than HDTF's 0.0638 -- because the model is already failing on the large head
rotations (section 4c). Once the frame-to-frame error is dominated by pose failure, a
stale motion code adds little on top of it. Staleness is cheap exactly where the model
is already weak, which is a fact about the error budget rather than good news.

**What this does and does not settle.** The HDTF worst-corner figure of +0.0099 is the
conservative one of the three and remains the number to quote; it is no longer a lower
bound. What is still missing is a clip that is *both* well within the model's pose range
*and* fast-moving -- an animated speaker who stays roughly frontal -- because that is the
case where staleness should cost the most and no clip isolates it.

### 4.2 The resulting trade

| configuration | P95 FPS | DISTS cost |
|---|---|---|
| inline, every 2nd frame | 12.6 | +0.0023 |
| off-thread, lag 1 (quiet machine) | -- | +0.0042 |
| off-thread, lag 2 (measured, loaded machine) | 21.7 | +0.0090 |

The first misses the floor; the last clears it but spends most of the quality margin over
LivePortrait. Which one ships depends on the RTX 2050 measurement (section 7).

### 4.4 CUDA graph replay -- the only free lever found

Every other speed lever in this project trades quality for time. This one does not: a
captured CUDA graph replays the same kernels on the same data, so the output is
**bit-identical** (`GraphedRenderer.verify()` returns a max absolute difference of exactly
0, and that is asserted rather than assumed).

It was worth trying because the renderer is launch-bound, not compute-bound: at batch 1
against batch 8, DenseMotion25D takes 1.50x the time for 8x the work, so **93% of its
time is launch overhead**. A graph records the launches once and replays them with a
single call, which attacks exactly that.

Renderer in isolation, interleaved A/B, 120 frames per arm, fp16:

| | median | P95 |
|---|---|---|
| eager | 5.61 ms | 7.38 ms |
| **graphed** | **1.99 ms** | **2.45 ms** |
| | **2.82x** | **3.01x** |

**It moves the P95 as much as the median** -- 3.01x against 2.82x. That is the property the
scheduler lacked: scheduling improved the mean 26% and the P95 4%, because it makes frame
time bimodal rather than cheaper. A graph lowers every frame by the same amount, which is
what a floor is accepted on.

### 4.5 And it exposed a second, free win

The server ran the **renderer in fp32** while only the teacher was halved. Eager that costs
nothing, because a launch-bound pipeline never reaches the arithmetic. Once the graph
removes the launch overhead the model becomes compute-bound enough for precision to pay:

| renderer | eager | graphed |
|---|---|---|
| fp32 | 5.25 ms | 2.92 ms |
| fp16 | 5.61 ms | **1.99 ms** |

**fp16 is no faster eager and 1.47x faster graphed.** The two changes are not additive and
only make sense together: fp32 eager (the old default) to fp16 graphed is **2.6x**.

Measured cost of the fp16 switch, 100 driving frames of `matric_comparison.mp4` against
ground truth: **+0.0003 DISTS**, eyes **-0.0001**, mouth +0.0001, mean pixel difference
0.24/255. Within noise, and checked before the switch rather than after.

### 4.6 What it is worth at the endpoint

The renderer is about a third of an endpoint frame, so a 2.8x there is not a 2.8x here.
Full endpoint -- JPEG decode, crop and track, motion (async, every 2nd frame), render,
JPEG encode -- interleaved, paced at 30 fps, 120 frames per arm:

| | median | P95 | **P95 FPS** | renderer stage |
|---|---|---|---|---|
| eager fp32 | 27.5 ms | 34.9-36.8 ms | 27.1-28.7 | 8.6-8.8 ms |
| **graphed fp16** | **21.5 ms** | **27.1-27.3 ms** | **36.6-37.0** | **2.6 ms** |

Ranges are two independent runs. **The graphed arm is markedly more stable** -- its P95
repeated at 27.05 and 27.33 ms while the eager arm moved by 2 ms between the same two
runs, which is consistent with launch-bound work being the part that suffers when the
card is shared.

**This is the first configuration to clear the 20 fps floor with real margin on this
server: 36.6 fps at P95 against a 20 fps requirement.** Three caveats: the card carried
light background load from a teammate's jobs, absolute numbers are not comparable across
runs for that reason (which is why both arms are interleaved within each run), and this
is a Quadro RTX 5000, not the RTX 2050 that the requirement is actually about.

Implemented in `lite/graph_renderer.py`, wired into `webapp/server.py` and on by default;
`--no-cuda-graph` restores the old path for debugging.

---

## 4b. Against GAGAvatar, at matched resolution

GAGAvatar is the 3D Gaussian head avatar this project's v2 plan uses as a teacher. It is the
natural external speed baseline, and the comparison has to be made at **512x512**, which is
what GAGAvatar emits -- so the stage-3 checkpoint (`w32_stage3`, upscale 2, 3.46 M params),
not the 256px deployment one.

**Both figures are now measured on the same card.** An earlier version of this section
said GAGAvatar could not be run on this server; that was wrong on both counts and is
recorded in section 6 as a corrected claim. Python 3.11 does exist here (uv-managed, not
a system interpreter), and the CUDA rasterizer was compiled -- it had simply never been
copied out of `build/lib.linux-x86_64-cpython-311/` into its package directory, so one
`PYTHONPATH` entry makes it importable.

Measured on **cuda:1, Quadro RTX 5000**, both arms within minutes of each other, same
device mask, same fp16 precision, 512x512, 120 frames after warm-up. The card carried
about 40% background load from a teammate's jobs in both arms.

| stage | median | mean | p95 |
|---|---|---|---|
| GAGAvatar: Gaussian splat -> 32ch 512px | 18.42 ms | 24.71 | 53.07 |
| GAGAvatar: StyleUNet refiner -> RGB 512px | 42.84 ms | 40.97 | 50.91 |
| **GAGAvatar: whole per-frame render** | **64.87 ms = 15.4 fps** | 67.49 | 105.08 |
| **LiteRenderer 512px (`w32_stage3`)** | **7.58 ms = 132.0 fps** | 7.37 | 7.70 |

**LiteRenderer is 8.6x faster per frame at the same resolution and precision.** The target
of 2x is met with a wide margin.

Three details that matter more than the ratio:

1. **The variance differs by more than the median does.** LiteRenderer's P95 is 7.70 ms
    against a 7.58 ms median -- a 2% spread. GAGAvatar's P95 is 105 ms against a 65 ms
    median, a 62% spread, because the splat's buffers are sized per frame from the
    projected Gaussians. For a **20 fps floor** (section 4) that distinction is the whole
    point: a 15.4 fps median with a 9.5 fps P95 fails a floor by much more than its mean
    suggests.
2. **Precision matters for this baseline and not for ours.** The teammate's adapter
    defaults to `fp16=False`. In fp32 GAGAvatar takes **84.48 ms (11.8 fps)**; the fp16
    figure above is the fair one, since LiteRenderer runs fp16 throughout.
3. **The renderer costs the same at 512 as at 256.** The extra head is one more upsample
    on a launch-bound pipeline, so resolution is close to free -- the same width-is-free
    result as sections 3.2 and 5.

**Renderer against renderer is the honest form**, since GAGAvatar's figure excludes crop,
tracking and codec entirely. For reference, LiteRenderer's full endpoint on this server is
40.6 ms mean / 50.6 ms P95 at 512 (24.6 / **19.8 fps**) and 31.7 / 39.7 ms at 256
(31.5 / **25.2 fps**) -- but 48% of that is CPU-side JPEG and face tracking that the
GAGAvatar number does not contain, so quoting our endpoint against their renderer would
understate us.

**What this comparison is not.** GAGAvatar builds a 3D Gaussian head and can render it from
viewpoints never observed; LiteRenderer warps a single 2D reference and cannot. The speed
ratio is a statement about cost per frame at one pose, not about capability -- which is
exactly why the v2 plan uses GAGAvatar as an offline data engine (section 8) rather than
treating it as a competitor to beat.

Cross-check on plausibility: the authors report 58 fps on an RTX 3090, which has roughly
2.5-3x this card's fp16 throughput. Scaling down gives about 20-23 fps, against 15.4
measured here under ~40% background load. The measurement is consistent with the
published figure.

### Reproducing the GAGAvatar arm

```
PYTHONPATH=/mnt/pasindu_drive/semface/third_party/\
diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311
CUDA_VISIBLE_DEVICES=1   # mask, do NOT pass device="cuda:1"
/mnt/pasindu_drive/semface/.venv-train/bin/python   # has torchvision; .venv does not
GAGAvatarRenderer(device="cuda:0", fp16=True)
```

**The device must be masked, not selected.** Passing `device="cuda:1"` inside a process
whose current CUDA device is 0 makes `_C.rasterize_gaussians` fail with `CUDA error: an
illegal memory access was encountered` -- the vendored 3DGS rasterizer assumes the current
device. This cost an hour and was misdiagnosed first as bad FLAME parameters.

### An endpoint optimisation, and one rejected

The rendered frame used to leave the GPU as float32 -- 3.1 MB at 512x512 -- and be converted
on the CPU. Rounding to uint8 on the device first makes that transfer 0.79 MB. At 512 the
endpoint P95 improved from **15.5 to 19.8 fps**, with the bytes on the wire unchanged.

**nvJPEG (GPU JPEG encoding) was tried and rejected.** Measured interleaved: it is 1.4x
faster at 512 but **2-3x slower at 256**, the deployment resolution, and it emits **about
twice the bytes** at the same nominal quality, because its quality scale is not libjpeg's.
Doubling the wire bytes is the wrong trade in a project whose contribution is bandwidth.

---

## 4c. How far the model generalises past its training poses

The v2 plan rests on a claim that had never been measured: that the model degrades on head
rotations HDTF does not contain. `matric_comparison.mp4` spans 87.3 degrees of yaw, so the
claim can now be tested **inside a single clip**, with identity, lighting, camera and
compression all held fixed and only the head turning. `tools/yaw_curve.py` renders every
frame from one reference and bins the per-frame metrics by distance from the reference pose.

400 frames, reference frame 118 (yaw -0.7 deg, eye openness at the clip median), rate 1 and
lag 0 so that pose distance is the only thing varying:

| &#124;yaw - reference&#124; | frames | DISTS | LPIPS | eyes DISTS | mouth DISTS |
|---|---|---|---|---|---|
| 0-5 deg | 316 | 0.0842 | 0.1233 | 0.1159 | 0.1167 |
| 5-10 deg | 13 | 0.1011 | 0.1346 | 0.1430 | 0.1687 |
| 10-17 deg | 8 | 0.1244 | 0.1753 | 0.1941 | 0.2085 |
| 17-25 deg | 8 | 0.1493 | 0.2175 | 0.2166 | 0.2173 |
| 25-35 deg | 14 | 0.1838 | 0.3031 | 0.2621 | 0.2323 |
| 35-50 deg | 41 | 0.2693 | 0.4681 | 0.3469 | 0.3190 |

**The error is monotone in pose distance across every bin and every metric**, and the
correlation with &#124;yaw - reference&#124; is **+0.913 for DISTS and +0.904 for LPIPS**.

Split at 16.9 degrees, which is where held-out HDTF's yaw range ends:

| | inside HDTF's range (337 frames) | outside (63 frames) | change |
|---|---|---|---|
| DISTS | 0.0858 | 0.2350 | **+174%** |
| LPIPS | 0.1250 | 0.3996 | **+220%** |
| eyes DISTS | 0.1188 | 0.3115 | +162% |
| mouth DISTS | 0.1208 | 0.2868 | +137% |

**Inside its training pose range the model is as good on this unseen phone clip as it is on
HDTF** (0.0858 against 0.0638, on harder capture conditions and an identity it has never
seen). Outside that range it roughly triples its error. The failure is specific to pose, not
to the clip.

This is the strongest available evidence for the v2 3D-supervision plan (section 8), and it
is the first time the motivation has been quantified rather than argued: GAGAvatar's value is
that it can render HDTF identities at yaw angles HDTF never filmed, and this measures exactly
how much that is worth.

Three honest limits:

1. **Only two bins are well populated** -- 316 frames at 0-5 degrees and 41 at 35-50. The
   four bins between them hold 8 to 14 frames each, so the middle of the curve is noisy. The
   two-way split and the correlation are the solid numbers; the per-bin figures are
   indicative.
2. **Part of the degradation is irreducible for a 2D warp.** At 45 degrees the ground truth
   shows a cheek and an ear that the frontal reference does not contain. No warping model can
   invent them, which is the architectural reason the v2 teacher is a 3D one.
3. **One clip, one identity.** The within-clip design removes the confounds that matter most,
   but the magnitude should not be quoted as a general figure until it is repeated on more
   subjects.

## 4d. v2: distilling the whole of GAGAvatar into one feed-forward network

**Status: first model trained, 11-12 Dec 2026.** Speed target met with margin; pose
robustness improved by roughly an order of magnitude; sharpness is the open problem.

### What was built, and how it differs from the teammate's work

The SemFace project distils GAGAvatar's **StyleUNet refiner** (`FastRefiner`), keeping the
Gaussian splat and the FLAME tracking at inference. This student replaces **both** stages:
reference image in once, FLAME-driven keypoints in per frame, RGB out. No rasterizer, no
Gaussians, no per-frame mesh.

| | file | what |
|---|---|---|
| data engine | `tools/gaga_data.py` | 275 identities x 300 renders = **82,500 frames, 2.3 GB, 68 min** |
| keypoints | `tools/gaga_keypoints.py` | posed FLAME vertices, 21 per frame |
| model | `lite/model3d.py` | `LiteRenderer3D`, presets s/m/l |
| training | `tools/train3d.py` | per-yaw-band validation |
| evaluation | `tools/eval3d.py` | DISTS/LPIPS per yaw band |

### Sizing: the budget allowed 8x more model than v1 uses

GAGAvatar is 64.87 ms/frame at 512 px on this server (section 4b), so a 2x target means a
32 ms budget. v1's shape costs 3.76 ms there. Measured, graphed, fp16, 512 px output:

| preset | params | per-frame params | graphed | vs GAGAvatar |
|---|---|---|---|---|
| s | 10.0 M | 8.7 M | 8.38 ms | 7.7x |
| **m** (trained) | **30.1 M** | 24.9 M | **11.26 ms** | **5.8x** |
| l | 59.9 M | 50.7 M | 21.10 ms | 3.1x |

Even `l` -- **17x v1's parameter count** -- clears the requirement. v1 was sized for a 4 GB
laptop inside a full endpoint; sizing this student the same way would have left most of the
budget unspent, and here quality is the hard part, not speed.

The capacity went where the failure is: **inpainting, not warping.** At 45 degrees the
reference does not contain the far cheek or ear, so they must be invented. v1's decoder has
two residual blocks at 64 px -- roughly a 36 px receptive field at output scale. `Generator3D`
adds a U-Net reaching 16 px for global context, and feeds the occlusion map in **as a
channel** rather than only multiplying by it, so the decoder is told where it must invent
instead of seeing zeros it cannot distinguish from genuinely dark pixels.

### The driving signal is geometric, not learned

Posed FLAME **vertices**, not the raw 112-value code: a mesh already is the correspondence,
so the warp is driven by geometry rather than by a learned mapping. 21 vertices chosen by
farthest-point sampling over FLAME's 5023-vertex template -- spread over the whole head on
purpose, because points on the sides carry the rotation information large-yaw warping needs.

Verified rather than assumed: undoing the rotation collapses keypoint variance **22x**
(0.108 -> 0.0048, the residual being expression), and yaw recovered from the stored rotation
matches intended yaw at **-0.9984** (the sign is the EMOCA-to-PyTorch3D convention).

### Training

Two-stage, 256 px first. The choice was measured, not assumed: GAGAvatar's 512 renders carry
only **1.82%** of their contrast as detail that 256 cannot represent, against **2.48%** for
real photographs -- the teacher is softer than a photo. Training at 512 throughout would
spend 4x the compute on under 2% of the signal. Measured throughput confirmed it: **20.7
img/s at 256 against 6.5 at 512.**

Preset `m`, 60,000 steps, batch 8, 7.3 hours, 76,800 samples over 256 identities.

### Result: pose sensitivity fell by about an order of magnitude

19 held-out identities, 1,200 frames, scored against the teacher's renders:

| &#124;yaw - reference&#124; | n | DISTS | LPIPS | eyes DISTS | mouth DISTS |
|---|---|---|---|---|---|
| 0-10 deg | 247 | 0.0906 | 0.0823 | 0.1174 | 0.1596 |
| 10-17 deg | 153 | 0.0975 | 0.0944 | 0.1294 | 0.1651 |
| 17-25 deg | 250 | 0.0995 | 0.0950 | 0.1340 | 0.1664 |
| 25-35 deg | 282 | 0.1100 | 0.1064 | 0.1385 | 0.1693 |
| 35+ deg | 268 | 0.1180 | 0.1133 | 0.1459 | 0.1742 |

Split at HDTF's limit of 16.9 degrees:

| | inside | outside | change | **v1 for comparison** |
|---|---|---|---|---|
| DISTS | 0.0932 | 0.1094 | **+17.3%** | **+173.9%** |
| LPIPS | 0.0869 | 0.1051 | **+21.0%** | **+219.7%** |
| eyes DISTS | 0.1220 | 0.1396 | +14.4% | +162.2% |
| mouth DISTS | 0.1617 | 0.1700 | +5.1% | +137.3% |

**The v1 comparison is indicative, not strict.** v1's figure is against photographs on real
video; this one is against the teacher's renders, which is an easier target -- no tracking
noise, and the same rendering process produced both. Both measure the same quantity, how
much worse the model gets outside HDTF's poses, but they are not the same test. The strict
version needs the student driven from a real tracked video and is not built yet.

### What it looks like, and the open problem

Qualitatively the student tracks the teacher through 43 degrees of yaw on unseen identities:
pose, expression, open mouth, glasses and hair all follow, and nothing is in the wrong place.

**It is however a visibly softer version of the teacher** -- glasses and hair lose definition,
teeth blur. DISTS 0.09-0.12 is a softness penalty rather than a structural failure. That is
the signature of L1 + VGG regressing to the conditional mean, the same mechanism behind v1's
motion damping (section 6, item 4), and **this run used `w_gan = 0`.** v1's stage 2b used a
region GAN for exactly this.

So the remaining work is sharpness, and three levers are untried: the adversarial term,
preset `l` (still 3.1x GAGAvatar), and stopping at the best checkpoint.

### A process failure worth recording

Validation bottomed at step ~18,000 (L1 0.0294) and then drifted to 0.0303 by step 60,000,
with the yaw spread widening from 22% to 45% -- the late phase overfitted toward the easy
frontal poses. **`tools/train3d.py` saved only `last.pt`, so the best weights were
overwritten and lost.** The script now writes `best.pt` whenever validation improves. v1's
trainer saved numbered checkpoints; this one was written fresh and did not, which is the
kind of regression that only shows up after seven hours of GPU.

### Limits that will not go away with more training

The student inherits the teacher's ceiling -- black backgrounds, a FLAME-limited mouth
interior, no tongue, smeared shoulders past 45 degrees. And it has **no geometry**: pose
behaviour is inherited from a 3D teacher, not possessed, so unlike GAGAvatar it can produce
a plausible but wrong profile. Viewpoint consistency has to be tested, not assumed.

---

## 4e. The softness is not softness: a diagnosis that redirected the work

**Date:** 12 December 2026. Arising from the GAN run of 4d, which did not work.

The visible defect in 4d -- an output that tracked the teacher's pose and
expression but looked blurred around glasses, hair and teeth -- was diagnosed as
regression to the conditional mean and attacked with an adversarial term. That
was wrong in two separate ways, and finding out why took six measurements. The
conclusion changes what should be built next, so it is recorded in full.

### The adversarial term never trained

`gaga3d_m256_gan` ran 24,300 of 35,000 steps before being stopped. The
discriminator's hinge loss sat at **3.73** throughout, against **4.00** for a
discriminator that cannot separate real from fake at all -- verified
empirically, an untrained discriminator scores 3.9995. Inferring the logits
from the losses gives a real/fake separation of **0.138**, where a working
PatchGAN reaches about 2.0.

Validation L1 did reach 0.0268 at step 19,500, better than the no-GAN run's
best of 0.0279 at step 38,000, and the yaw spread averaged 14% against 27%. But
with the critic provably near-inert, neither can be attributed to the GAN; one
run pair cannot separate that from run-to-run variation. `eval3d.py` on
`best.pt` confirmed the perceptual metrics did not move:

| | no-GAN | GAN |
|---|---|---|
| DISTS inside 17 deg | 0.0932 | 0.0942 |
| DISTS outside | 0.1094 | 0.1099 |
| LPIPS inside -> outside | +21.0% | +19.9% |

### Six hypotheses, five refuted

The student was frozen and the discriminator trained alone, so the target
distribution was fixed and only the critic was learning. 400 steps per arm:

| hypothesis | change | final margin |
|---|---|---|
| as shipped | -- | +0.154 |
| gradient clip 1.0 too tight | no clip | +0.161 |
| `lr_d` 1e-4 too low | 4x | +0.176 |
| fp16 instability | fp32 | +0.163 |
| width 32 too weak | width 64 | **+0.093** (worse) |
| spectral norm caps the logits | removed | +0.137 |
| hinge wrong for a bounded critic | BCE | **+0.059** (worse) |
| blind to sharpness by construction | stride-1 full-res stem | +0.113 |

Nothing moved patch accuracy off 50-54% against a 50% coin flip. The three
recommendations made before measuring -- raise `lr_d`, loosen the clip, widen
the discriminator -- were all wrong, and widening was actively harmful.

### What was actually wrong: it was outrun

Given 3,000 dedicated steps instead of 400, the critic climbs steadily and
never plateaus:

| step | 250 | 1,000 | 2,000 | 3,000 |
|---|---|---|---|---|
| margin | +0.054 | +0.163 | +0.249 | **+0.355** |
| patch accuracy | 52.0% | 55.1% | 57.0% | **59.4%** |

About **+0.1 margin per 1,000 steps**, so a useful critic needs roughly 10,000
dedicated steps. In training it received one step per generator step while a
30 M generator at the same learning rate kept moving the target. It was never
misconfigured; it was simply too slow to catch up.

A learning-rate sweep over 1,200 steps -- long enough to read a slope, which
400 is not -- shows the speed cannot be bought:

| | margin at 300 / 600 / 900 / 1,200 |
|---|---|
| lr 2e-4 | +0.098 +0.131 +0.157 **+0.192** |
| lr 1e-3 | +0.023 +0.080 +0.124 +0.138 |
| lr 3e-3 | +0.011 +0.028 +0.029 +0.054 |
| lr 1e-3, 2 critic steps | +0.092 +0.153 +0.193 **+0.234** |

Higher learning rates are **monotonically worse**. Only more steps help, and
per gradient step the 2e-4 single-step arm is still the most efficient
(1.6e-4 margin per step against 1.0e-4 for the two-step arm). The fix would be
a discriminator warmup of several thousand steps followed by `n_critic > 1`.

### But the prize is 7%, not the visible blur

Before spending those hours, the available gain was measured. High-frequency
energy relative to local contrast, 320 held-out frames over 19 unseen
identities:

| region | real photo | teacher | student | student/teacher | teacher/photo |
|---|---|---|---|---|---|
| whole | 3.25% | 2.38% | 2.22% | **93.1%** | 73.3% |
| eyes | 13.59% | 9.23% | 8.83% | **95.6%** | 68.0% |
| mouth | 17.19% | 14.13% | 13.30% | **94.2%** | 82.2% |

**The student is 7% softer than its teacher. The teacher is 27% softer than a
real photograph.** About 84% of the whole photo-to-student sharpness gap is
inherited and no adversarial term on the student can touch it. A perfectly
trained critic would be competing for the remaining 7%.

The reference photographs here are GAGAvatar's own inputs resized to 256. They
are the sharpest thing in the pipeline but not a ground-truth target, since no
photograph exists of these novel poses.

### The real defect: detail in the wrong place

Energy parity with a visibly different image only fits together one way, and
measuring correspondence confirms it. Correlating the student's
high-frequency map with the teacher's, pixel for pixel:

| | correlation |
|---|---|
| whole | **0.150** |
| eyes | 0.194 |
| mouth | 0.147 |
| *the teacher's own detail shifted 1 px* | *0.461* |
| *shifted 2 px* | *0.025* |
| *shifted 4 px* | *-0.008* |

High-frequency maps decorrelate extremely fast with misalignment, so the
anchors give the scale: **0.15 sits between a one- and a two-pixel error.** The
student has the right amount of detail and puts it one to two pixels out, which
is exactly what reads as smearing.

This is a correspondence problem, not a sharpness problem, and an adversarial
term on the output cannot fix it -- the output already has the right amount of
detail. Worse, a GAN would make a wrong correspondence *look* crisper.

### And the correspondence fails in the warp, not the generator

Warping the reference image by the model's own predicted flow separates the two
stages:

| stage | correlation with the teacher's detail |
|---|---|
| reference, unwarped | 0.008 |
| **warped reference, flow only** | **0.050** |
| student output | 0.150 |

The generator *triples* the correspondence the warp hands it, while mean
occlusion at 256 px is 0.895 -- it keeps the warp over about 90% of the frame.
So the generator is doing its job well and faithfully rendering a poor
correspondence.

The flow is predicted on a **64x64 grid** (`DenseMotion25D(grid_size=64)`) and
applied unchanged to the 256 px features in `Generator3D.forward`, via
`warp_with(pyramid["f256"], deformation)`. A flow sampled every 4 pixels and
bilinearly interpolated cannot express correspondence finer than its grid --
and the measured error is 1 to 2 pixels, exactly that scale. It is driven by
21 keypoints, which is also sparse for a whole head.

### What this means for the next run

The levers, in the order the measurements support:

1. **Predict the flow at higher resolution**, or add a residual flow head at
   128 or 256 px. This attacks the measured ceiling directly. Since
   DenseMotion25D is 93% launch overhead (section 4.4), a finer grid may cost
   far less than its 4x arithmetic suggests -- the same free-capacity result
   that held for the motion presets and the generator width.
2. **More keypoints.** 21 farthest-point samples over FLAME's 5,023 vertices is
   a coarse basis for a local-affine warp.
3. **Drop the adversarial term for now.** Its ceiling is 7% of a statistic that
   is already at parity, and it does not address placement.

One caveat on the metric. The teacher renders are stored as JPEG quality 92, so
part of their high-frequency content is compression noise that no model could
predict, and 0.150 is therefore a lower bound on true correspondence quality.
The 1-pixel anchor at 0.461 is computed on the same JPEG data and still scores
high, so the comparison between stages holds; only the absolute number is
pessimistic.

---

## 4f. The flow-refinement head: a negative result, and why

Section 4e located the defect in the warp: the flow is predicted on a 64x64
grid and applied to 256 px features, so correspondence cannot be expressed
finer than its 4.05 px cell spacing, and the measured error was 1-2 px.
`EdgeAwareUpsample` (`lite/flow_refine.py`) was built to fix that -- a learned,
edge-aware upsample of the flow, initialised to exact identity with a zero
gate, costing +0.5% latency.

It did not work.

### Scored against the no-refine baseline

`best.pt` (step 32,000 of 40,000), 19 unseen identities, 1,200 frames:

| metric | no-refine | edge | change |
|---|---|---|---|
| **HFCORR inside 17 deg** (placement) | 0.1501 | 0.1474 | within noise |
| HFCORR outside | 0.1273 | 0.1342 | within noise |
| DISTS inside / outside | 0.0932 / 0.1094 | 0.0929 / 0.1098 | within noise |
| **LPIPS inside** | 0.0869 | 0.0913 | **+5.1% worse** |
| **LPIPS outside** | 0.1051 | 0.1101 | **+4.8% worse** |
| pose sensitivity (in->out, DISTS) | +17.3% | +18.2% | unchanged |

Validation L1 was slightly *better* throughout (best 0.0272 vs 0.0279, and
10-12% ahead at matched steps mid-run). So the head reduced the quantity it
was trained on and made perceptual quality worse, while leaving the quantity
it was built to fix untouched. LPIPS is the only signal above threshold, and
it is consistent across both pose bands.

### It was not an untested architecture

The first explanation reached for was that `best.pt` is selected by lowest
validation L1, a metric 4e showed to be weak against placement, so the saved
checkpoint might simply be the wrong one. That was wrong, and worth recording
as wrong: the head was measured directly on held-out data and is emphatically
active.

| | measured |
|---|---|
| output layer weights (0 at init) | \|max\| 0.365 |
| **gate magnitude** (tanh, 0 at init, bounded 1) | **mean 0.979, max 1.000** |
| flow deviation from plain bilinear | **median 1.42 px, mean 2.30 px** |

The gate is saturated nearly everywhere. The experiment ran.

### The failure is too much freedom, not too little

The deviation is widespread rather than a boundary artifact, and a large part
of it exceeds the design intent:

| | |
|---|---|
| pixels moved > 1 px | **63.7%** |
| pixels moved > 4.05 px (one coarse cell) | **13.0%** |
| pixels moved > 8.10 px (the bound assumed at design time) | **3.2%** |
| p99 / p99.9 | 15.6 px / 42.8 px |

**The design bound was wrong.** The head forms a convex combination of the
nine neighbouring coarse-flow values, so its deviation was reasoned to be at
most about two cell spacings. That assumed the flow varies roughly one cell's
worth per cell. At a motion discontinuity -- the silhouette -- the flow jumps
much further, and the head is free to pull a pixel's flow all the way to a
distant neighbour's value. `ResidualFlow` clamps its output with
`max_shift_px`; `EdgeAwareUpsample` never consults it. Its deviation is
unbounded by construction.

So the head is making large, confident, mostly-wrong corrections rather than
the small careful ones it was designed for.

### What the loss can and cannot see

A global 1.5 px shift of a held-out target costs L1 0.0105 and VGG 0.785 --
15x the entire L1 improvement this run achieved (0.0007). So the objective is
not simply blind to misplacement.

*Caveat, and it matters:* a global shift displaces low frequencies and large
structures too, so this overstates sensitivity. A spatially-varying 1.5 px
jitter that moves only fine detail is a much weaker signal, and that is the
real case. The test bounds the question rather than settling it.

### What this says to do next

The head has ample capacity and freedom; what it lacks is any signal telling
it where the correspondence truly is. Two levers follow, in increasing order
of both cost and expected value:

1. **Clamp the edge head** with `max_shift_px`, as `ResidualFlow` already is.
   Hours. Tests the over-freedom reading directly.
2. **Supervise the flow from the teacher's geometry.** GAGAvatar is a 3D
   model, so the true correspondence is computable rather than guessable:
   project the same FLAME vertices under the source and driving poses, take
   the per-vertex 2D displacement, and rasterise it to a dense ground-truth
   flow. The warp is currently trained on pixels alone, with the geometry that
   produced them discarded. This supervises the exact stage 4e measured as
   weak (0.050 correlation at the warp against 0.150 at the output), and it is
   available only because the teacher is 3D.

Lever 2 is the better answer and the more defensible contribution. Lever 1 is
the cheap single-variable check that should precede it.

---

## 4g. The warp does not work: the teacher's geometry says so

Section 4f ended by proposing that the flow be supervised from the teacher's
geometry rather than inferred from pixels, since GAGAvatar is a 3D model and
the correspondence between two views is therefore computable. Building that
signal answered a bigger question than the one it was built for.

### Reading the correspondence out of the teacher

Without writing a rasteriser and without guessing the target projection: paint
every Gaussian with its own 2D position in the source view, then render under
the target camera. The splat's 32 channels are arbitrary, so the output image
*is* the dense backward flow, alpha-composited exactly as the appearance is. A
third channel carries 1.0, so the result can be divided by its own coverage,
and that coverage is the visibility mask.

Every Gaussian, not just the 5023 FLAME vertices: of GAGAvatar's 180,255
Gaussians the FLAME-attached ones average 0.0063 opacity against the plane
Gaussians' 0.0799. The appearance is almost entirely in the planes, and
painting only the vertices leaves the mask empty (measured coverage: 0.00).

### Proving it before trusting it

**Precision.** Positions painted in view X, rendered under view X itself, must
return the identity grid. Anything else is the pipeline's own error, measured
with no image involved. At full kernel size it is 0.72 px median -- as large as
the defect it would supervise -- because splatting averages overlapping
Gaussians over the kernel footprint. Shrinking the kernel for the position pass
fixes it:

| kernel scale | coverage | median | p90 |
|---|---|---|---|
| 1.00 | 0.51 | 0.72 px | 2.03 |
| 0.60 | 0.48 | 0.42 px | 1.03 |
| **0.35** | **0.37** | **0.30 px** | **0.68** |
| 0.20 | 0.11 | 0.23 px | 0.52 |

0.35 keeps 73% of the coverage at 0.30 px. Below it, coverage collapses.

**Orientation.** The hand-derived source projection is confirmed by how badly
every alternative does: against the model's flow, as stored scores 13.8 px
while flip-x is 63.7, swap-xy 78.0, flip-y 111.8 and flip-both 135.2.

**A first invalid control, recorded because it was nearly believed.** The
original check was colour agreement between corresponding points in two
renders, on the premise that Gaussian colours are view-independent. They are,
but the *output* is not: GAGAvatar's StyleUNet refiner is a whole-image CNN.
Colour agreement scored 0.117 against a shuffled control's 0.182 -- a 36%
separation that looks like weak confirmation and in fact measures nothing. The
same flatness showed up in the warped-image test, which removed ~40% of the
error at every pose magnitude including 0-5 deg, where a correct flow should
have removed nearly all of it. The self-test above is what separated the
pipeline's error from the renderer's view-dependence.

### What it then showed, which was not what was expected

Section 4f predicted the model's flow would sit 1-2 px from the truth, from
4e's high-frequency measurement. It sits **13.8 px** away. With baselines, per
pose band, on 19 unseen identities (median error over sampled points):

| yaw | learned warp | identity (no warp) | best single rigid shift |
|---|---|---|---|
| 0-8 deg | **7.34** | 8.64 | 7.75 |
| 8-17 deg | **9.85** | 10.23 | 8.54 |
| 17-30 deg | 13.49 | **12.08** | 8.63 |
| 30-90 deg | 18.73 | **16.33** | 11.00 |

**The learned warp beats doing nothing only below 17 deg, and past that it is
worse than not warping at all. One global translation beats it at every pose,
by 41% at large yaw.** The model trained on poses out to 45 deg, so this is not
a train/test gap: DenseMotion25D cannot represent a large head rotation, and
whatever large-pose ability the student has comes from the generator
synthesising, not from the warp.

### The prediction was wrong because 4e was over-read

"1-2 px" in 4e describes where the **output** puts its detail (HF correlation
0.150, between the 1 px and 2 px shift anchors). It was never a statement about
the flow. 4e's own stage split already said as much and it was not followed
through: the warped reference alone scores **0.050**, against 0.008 unwarped
and 0.150 at the output. A warp that lifts HF correlation from 0.008 to 0.050
is barely working, and the generator does the rest.

So the two measurements agree, and together they say something sharper than
either alone: **the warp is not slightly imprecise, it is broken, and the
generator compensates.** That is also why 4f failed -- a refinement head
correcting 1.4 px was polishing a flow that was never within 13 px of right.

### A second finding, from the reference camera

`ref.jpg` is a real photograph and its camera is the tracked
`transform_matrix`, head rotation included -- which the renders discard in
favour of the sampled `global_pose`. The reference is therefore not a canonical
frontal view: the same mesh point projects **5.4 px** from where a canonical
camera puts it, and warping with the correct camera scores 10% better.

`tools/gaga_keypoints.py` writes `kp_source` assuming canonical
(`global_pose = 0`), so the student is told its reference is frontal when it is
not, by up to ~12 deg and differently for every identity. Not corrected here --
it needs its own run to attribute -- but it is a systematic error in the input
the warp is asked to work from.

### Built

`tools/gaga_flow.py` stores, per frame, 2048 correspondences sampled uniformly
over the covered region, both coordinates normalised so they are
resolution-independent (1.0 GB for the set; dense 256x256 fp16 would be 21 GB
and the disk has 15). `tools/train3d.py` gains `--w-flow`, which reads the flow
the generator actually applies at full resolution and asks it to agree with
geometry, and validation now reports the flow error in pixels per yaw band --
the quantity the whole hypothesis turns on, and one L1 cannot see.

The headroom is large: 18.73 px today at high yaw, 11.00 for a global shift,
0.30 px for a perfect flow.

---

## 4h. Supervising the flow from the teacher's geometry: it works, and it costs

Section 4g established that the learned warp was not merely imprecise but
actively harmful past 17 degrees of yaw -- 18.73 px of flow error against
16.33 px for no warp at all -- and that the generator was compensating for it.
The fix follows from what the teacher is: GAGAvatar is a 3D model, so the true
correspondence between a source view and a driving view is computable, not
guessable.  Painting every Gaussian with its source-view position and rendering
under the driving camera makes the splat emit the dense backward flow directly.

The run: preset `m`, 256 px, `--w-flow 20`, `--flow-refine none`, 40,000 steps,
one variable against `gaga3d_m256`.  Best checkpoint at step 38,000.

### The geometry improved, substantially

Flow error against the teacher's own correspondence, 19 unseen identities,
measured through `train3d.validate()` for both arms so the two numbers are one
metric:

| yaw | baseline | flow-supervised | change | no warp at all |
|---|---|---|---|---|
| 0-17 deg | 8.35 px | **4.41 px** | -47% | 8.64 px |
| 17-30 deg | 13.21 px | **5.89 px** | -55% | 12.08 px |
| 30-90 deg | 18.99 px | **8.29 px** | -56% | 16.33 px |
| **overall** | **13.43 px** | **6.17 px** | **-54%** | -- |

The second comparison is the one that matters.  The warp now beats doing
nothing in every band, by 2x at high yaw.  The defect named in 4g is fixed.

Detail placement improved where the hypothesis predicted, and PSNR, SSIM and
validation L1 all improved with it:

| metric | baseline | flow | change |
|---|---|---|---|
| HFCORR outside 17 deg | 0.1273 | **0.1546** | **+21.5%** |
| HFCORR 25-35 deg | 0.1291 | 0.1562 | +21.0% |
| HFCORR 35-90 deg | 0.1122 | 0.1394 | +24.2% |
| pose sensitivity (DISTS in->out) | +17.3% | **+15.0%** | better |
| best validation L1 | 0.0279 | **0.0260** | -6.8% |
| PSNR 25-35 deg | 21.45 dB | 22.04 dB | +2.7% |

### And every perceptual metric got worse

| band | DISTS | LPIPS | eyes:DISTS | mouth:DISTS |
|---|---|---|---|---|
| 0-10 deg | +6.2% | +8.3% | +9.0% | +7.4% |
| 10-17 deg | +4.8% | +5.4% | +6.9% | +6.8% |
| 17-25 deg | +3.9% | +4.2% | +5.4% | +6.4% |
| 25-35 deg | +3.3% | +2.1% | +2.6% | +5.9% |
| 35-90 deg | +3.6% | +3.4% | +2.8% | +5.3% |

All worse, in all five bands, with HF energy down 1.5-2.8%.  The signature is
"more correctly placed, slightly blurrier": exactly the pattern that improves
L1, PSNR and SSIM while hurting learned perceptual metrics.

### Both effects are above the noise, and the noise is now measured

Every comparison in this project has quoted thresholds that were stated
assumptions, because no configuration had been trained twice.  Scoring this
run's own `last.pt` (40,000) against its `best.pt` (38,000) gives a within-run
estimate of how much each metric moves between nearby checkpoints of the same
model -- movement that is not a change in method:

| metric | mean abs change over 2,000 steps |
|---|---|
| DISTS | **0.8%** |
| LPIPS | **1.7%** |
| hfratio | 2.0% |
| HFCORR | **7.6%** |

So the DISTS regression (3.3-6.2%) is 4-7x that noise, the LPIPS regression
(2.1-8.3%) is 2-5x, and the HFCORR gain outside 17 degrees (+21.5%) is 2.8x.
All three are real.  HFCORR is far noisier than the others, which is worth
carrying forward: a 10% HFCORR difference means little on its own.

### A confound in the comparison, stated

The baseline eval is `gaga3d_m256/last.pt` at **60,000 steps**, which sits
**+8.8% off that run's own best** (0.0303 against 0.0279 at step 38,000).  Its
step-38,000 weights no longer exist; that run predates `best.pt` saving.  The
flow run is scored at its best.  The comparison is therefore tilted toward the
flow run, so the perceptual regression is more likely understated than
inflated.  A clean rerun of the baseline at 40,000 steps with best-checkpoint
saving would remove this, at about six hours.

### Two explanations tested and refuted

**"The flow term dominated the objective."**  It did not.  At the end of
training the term contributes 0.910 of a 6.91 objective -- **13%**, against 64%
for the region loss.  Lowering `w_flow` is a reasonable thing to try but it is
not correcting an imbalance.

**"The target is unreliable on the face, so the run fitted noise there."**  The
opposite.  The correspondence self-test, run separately inside and outside the
face box over 12 views:

| | inside face | outside |
|---|---|---|
| coverage | 0.95 | 0.36 |
| median self-test error | **0.635 px** | 0.896 px |

The target is *better* on the face than elsewhere, and nearly fully covered
there, while the model achieves 6.17 px -- ten times the target's own error.
The ground truth is not the limiting factor, and the supervision is already
face-weighted (50% of sampled points fall in a box covering ~20% of the frame).

So the perceptual cost is a genuine trade, not fitted noise and not a
misweighted objective.  Pinning the warp to the teacher's geometry removes a
degree of freedom the generator had been exploiting for appearance.

### What this means for the student

The run does what v2 exists to do -- it improves pose robustness, on the three
measures that speak to it -- and charges a few percent of perceptual quality
for it.  Whether that is a good trade is a judgement about the thesis, not a
measurement.  The obvious follow-up is to anneal `w_flow`: strong early so the
geometry is learned, decayed late so the generator can recover appearance.
That is standard practice for an auxiliary loss and is the cheapest route to
having both, but it is untested here and should not be assumed to work.

Artifacts: `tools/gaga_flow.py` (ground-truth precompute, 3 min/identity),
`--w-flow` and per-band `val_flow_px` in `tools/train3d.py`, flow tracking in
`tools/watch_run.py`, and
`/mnt/pasindu_drive/lite_runs/gaga3d_m256_flow/{STATUS.md,eval_best.json,eval_last40k.json}`.

---

## 4i. Annealing the flow weight: the trade is a frontier, not a trick

Section 4h left one question: flow supervision bought geometry and charged
perceptual quality, and the obvious escape was to anneal the weight -- hold it
high while the warp is learned, then release it so the generator can recover
appearance.  The schedule was taken from the data rather than guessed: the
constant run reached 6.49 px of flow error by step 18,000 and only 6.17 px by
40,000, so the constraint has done its work by the halfway point.

Run: identical to 4h but `--w-flow-end 2 --flow-hold 0.5`, a cosine fall from
20 to 2 over the second half.  One variable.  Cosine rather than linear so the
weight leaves and arrives with zero slope; a linear decay puts a kink in the
objective exactly where the interesting behaviour is.

### It recovered the quality

Against the constant-weight run:

| metric | constant | annealed | change |
|---|---|---|---|
| DISTS inside 17 deg | 0.0985 | **0.0917** | 6.9% better |
| LPIPS inside 17 deg | 0.0931 | **0.0836** | 10.2% better |
| DISTS outside 17 deg | 0.1133 | **0.1089** | 3.9% better |
| LPIPS outside 17 deg | 0.1085 | **0.1033** | 4.8% better |

Against the original unsupervised baseline it is now level or slightly ahead
on perceptual quality -- DISTS -0.5 to -3.0% and LPIPS -2.7 to -4.9% in four of
five bands -- while keeping most of the placement gain, HFCORR +14.7 to +25.6%
in those same four bands.  The perceptual cost named in 4h is gone.

### And it gave the geometry straight back

| step | `w_flow` | flow error | vs the floor at step 22,000 |
|---|---|---|---|
| 22,000 | 19.56 | 6.66 px | -- |
| 26,000 | 16.29 | 6.92 px | -0.1% |
| 28,000 | 13.78 | 6.74 px | -2.6% |
| 30,000 | 11.00 | 6.97 px | +0.6% |
| 32,000 | 8.22 | 7.27 px | **+5.0%** |
| 34,000 | 5.71 | 7.64 px | +10.3% |
| 36,000 | 3.72 | 7.99 px | +15.3% |
| 40,000 | 2.00 | **9.06 px** | **+30.9%** |

The flow error is flat while the weight stays above about 12, and climbs
steadily once it falls below.  **The warp does not keep the correspondence it
learned.  It is actively pulled away from it as soon as the constraint
relaxes.**  Pose sensitivity follows: +15.0% for the constant run, +17.3% for
the baseline, **+18.7%** for the annealed one -- the worst of the three.

### What that means

The correct geometric correspondence is **not** a minimum of the pixel and
perceptual objective.  If it were, the warp would stay there once the
constraint was lifted; instead it leaves immediately and monotonically.  The
generator can reach a lower perceptual loss through a warp that is
geometrically wrong, and it will, given the freedom.

So annealing does not escape the trade -- it slides along it.  Both the
perceptual recovery and the geometric loss arrive in the same window, as the
weight passes through roughly 12 down to 2.  The three runs are three
operating points on one frontier:

| | flow error | pose sensitivity | DISTS inside | LPIPS inside |
|---|---|---|---|---|
| no flow supervision | 13.43 px | +17.3% | 0.0932 | 0.0869 |
| constant `w_flow=20` | **6.17 px** | **+15.0%** | 0.0985 | 0.0931 |
| annealed 20 -> 2 | 9.06 px | +18.7% | **0.0917** | **0.0836** |

Nothing here is dominated and nothing dominates: the choice is a judgement
about what the student is for, not a measurement waiting to be taken.  For a
thesis whose claim is pose robustness, the constant run is the better model --
best geometry, best pose sensitivity, and a perceptual cost of a few percent.
For a demo judged by eye at modest yaw, the annealed one looks better.

One honest caveat: the annealed run's `best.pt` is at step 40,000, the final
step, where the weight is lowest and the geometry worst.  Validation L1 was
flat rather than clearly converged over the last 10,000 steps, so a longer run
might move these numbers, though not the mechanism -- the flow degradation is
monotone in the weight across eleven validations and is not a convergence
artefact.

Also unchanged: the yaw spread still widens, 25% early to 32% late, in a fifth
run and a third training regime.

---

## 4j. An inference pipeline for an arbitrary video, and a corrected claim

Sections 4d-4i evaluate the student against the teacher's own renders. Nothing
until now drove it from a real video the way a call actually would, end to
end. Two tools do that, reusing existing work on both sides rather than
building new tracking or rendering:

    video -> MediaPipe Face Landmarker (teammate's sender, tools/video_to_kp.py)
          -> 52 ARKit blendshapes + 6-dof pose
          -> ArkitToFlame, the teammate's fitted map (gagavatar_synth_v3d.npz)
          -> FLAME expression / jaw / eye / global pose
          -> FLAME(shape) -> 5023 vertices -> the 21 training keypoints
          -> rotated into camera space, the same path tools/gaga_keypoints.py
             uses, so training and inference cannot silently diverge
          -> LiteRenderer3D (tools/render_video3d.py)

`video_to_kp.py` runs in SemFace's py3.11 venv; `render_video3d.py` in
`lite-venv`. `render_video3d.py` reads `preset` and the trained resolution
from the checkpoint rather than defaulting them, continuing the practice in
section 6 rule 5.

### The reference can be a real person, not only a pre-tracked avatar

Two modes: `--avatar <id>` loads one of the 275 identities used in training
(also how a live call's reference works -- built once in the lobby). The new
one, `--track-ref video|<image>`, calls `GAGAvatarRenderer.track()` on a real
photo or the driving video's own first frame and uses **that person** as the
reference.

**A claim corrected while building this.** `tools/video_to_kp.py`'s own first
version, and what the user was told, both said reconstructing the person in
the driving video was not possible here because GAGAvatar_track was
unavailable. That was false: the submodule and its assets are present
(`third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track`) and
`GAGAvatarRenderer.build()`/`.track()` call it directly -- about 60 s
uncached, then cached by image hash. This is the same category of error as
section 6 item 7 (the earlier "GAGAvatar cannot run on this server" claim),
now logged as item 8: an unavailability claim needs to be tested, not
assumed, and this one was stated to the user before it was.

### Verified, not just rendered

Running the project's own tracker back over the student's output and
correlating it with the driving signal, on `matric_comparison.mp4` (87 deg of
yaw):

| | correlation, driving vs rendered | range |
|---|---|---|
| yaw | **r = +0.999** | driving -37..+36 deg, rendered -32..+30 |
| pitch | r = +0.952 | driving +5..+15 deg, rendered +4..+14 |
| yaw gain | **0.85** | (rendered degrees per driven degree) |

No sign error survived the five-stage chain, and the 0.85 gain is the same
under-rotation already measured for v1 ("motion damping", section 6 item 4) --
consistent rather than a new defect. On `my_video.mp4`, tracking the subject
live from the clip's own first frame and rendering as that person worked end
to end; qualitatively the render tracks the reference closely, which is
expected given that clip's yaw span is only ~4 deg at the sampled frames
(section 4.3: this clip is close to static).

### Speed, for reference, and what this does not establish

Student-only timing (no crop, tracking or codec stages), matric clip, 468
frames, `w_flow` checkpoint: **16.45 ms median, 17.08 ms P95 -- 61 fps.** On
`my_video.mp4`: 11.95 / 12.38 ms. Consistent with section 4d's graphed-fp16
figures; not a new measurement of the endpoint.

**What this pipeline does not yet give**, and is listed in `CLAUDE.md 9`: a
DISTS/LPIPS-scored comparison against photographs of the driving subject, the
way v1's pose-generalisation claim was tested (section 4c). Today's check
establishes that the signal chain is directionally and quantitatively
correct; it does not replace the strict metric comparison with photographs
that item 6 of the open-items list still calls for.

One limitation for the real-person mode specifically: the reference's shape
code is read from `GAGAvatar_track`'s own fit, so a reference image with a
poor track (occlusion, extreme pose, poor lighting) would inherit that error
with no fallback currently wired in. The mean-shape fallback measured as a
contingency (section 9 item 8 in `CLAUDE.md`) was not needed here but has not
been exercised either.

---

## 4k. Automatic reference preparation for real video

The first-frame cutout on `matric_comparison.mp4` retained a pale background
object beside the ear. The student carried it through the warp. An earlier
manual mask removed it by changing only the saved reference RGB. The v2
pipeline now ranks early reference frames and automatically applies a soft
MediaPipe background mask in the tracked crop. The driving tracker continues
to read the original frames. See `TRAINING.md` for the model and CLI options.

The automatic run selected frame **21 (0.88 s)**, rendered all **468 frames**,
and removed the visible patch at the extreme turns at frames 161 and 197.
It used the same 256 px constant-flow checkpoint as the original render.
The face flags, ARKit scores, poses and rotations matched the original drive
exactly. The new reference fit changed the FLAME keypoint coordinates.
Forcing frame 21 and turning the second mask off brought the patch back in
the tracked crop, isolating the effect of the mask from frame selection.

Two additional HDTF smoke tests rendered all 72 frames of each excerpt.
`CathyMcMorrisRodgers0_0.mp4` selected frame 48 and
`PatrickLeahy1_0.mp4` selected frame 32. The sampled renders retained the
visible hair and glasses. Both excerpts were near-frontal and serve as
sanity checks. Broad robustness across lighting, occlusion, multiple faces
and camera cuts remains unmeasured. A face-free video exited with a clear
error before writing a driving file.

Both versions were compared to the corresponding real frame on 122 matched
samples. MediaPipe outer eye corners set the translation, scale and roll of
a 192 px face crop. A shared soft oval reduced background influence. The bins
use absolute driving yaw. Lower scores are better.

| Absolute yaw | Frames | Original DISTS | Original LPIPS | Automatic DISTS | Automatic LPIPS |
|---|---:|---:|---:|---:|---:|
| 0–17° | 104 | 0.1242 | 0.1171 | 0.1223 | 0.1070 |
| 17–30° | 5 | 0.1392 | 0.1155 | 0.1374 | 0.1135 |
| 30° and above | 13 | 0.1763 | 0.1563 | 0.1761 | 0.1532 |

This is a paired test on one subject, with few samples at higher yaw. It
measures frame selection and matting together. The face-only metric largely
excludes the region where the patch appeared, so the before/after profile
frames are the direct check for this defect.

**Expression diagnostic.** Landmark aperture is the vertical opening divided
by the width of the corresponding feature. At 10.8 s, eye aperture was
0.440 in the source and 0.349 in the automatic render. At 13.0 s, the source
blink closed the eyes to 0.067, while the render measured 0.351. The driving
blink channels were 0.582 and 0.672. At 17.3 s, mouth aperture was 0.111 in
the source and 0.002 in the render. Driving `jawOpen` reached 0.201, and the
mapped jaw's x rotation rose to 0.079 rad from 0.017 rad at frame 0. These
samples show that some signal arrives before rendering. They leave open how
much is lost in the fitted map, the 21-keypoint representation and the
renderer. A controlled expression test should isolate those stages before
changing the training loss or the keypoint layout.

Artifacts in `/mnt/pasindu_drive/after_finetune` are
`v2_matric_self_auto.mp4` and `drive_matric_self_auto.npz`.

---

## 4l. v2.1 architecture and timing smoke tests

The medium network now supports separate expression FiLM, anatomical heatmaps,
eye and mouth refinement, and cached high-frequency reference detail. The full
configuration uses **30.34 M** parameters at 512 px, up from **30.15 M** for
the same-size baseline. The refinement runs on a 64 px feature map with soft
region masks. Training can add a localized eye and lip RGB loss with no change
to the inference graph. See TRAINING.md for the switches.

The 256 px smoke ran 30 optimization steps on four training identities. A
512 px warm start ran two steps and rendered all 468 driving frames. A second
two-step run exercised the localized RGB loss. On 96 paired teacher holdout
frames, the original 256 px flow checkpoint scored **0.09896 DISTS /
0.08680 LPIPS**. The step-20 256 px smoke checkpoint scored **0.10946 DISTS /
0.10429 LPIPS**. This short combined run establishes that the paths work.
It gives no evidence of a quality gain.

The following renderer timings are from 120 frames after 20 warm-up
frames, alternating arm order on one Quadro RTX 5000. All arms output
512 px. The students used fp16 autocast and CUDA Graph replay. GAGAvatar
used its native FLAME, splat and refiner path with fp16 enabled. Reference
setup, input tracking and output encoding were outside the timed region.

| Renderer | Median | P95 |
|---|---:|---:|
| GAGAvatar | 28.525 ms | 28.895 ms |
| v2, 512 head initialized from 256 | 8.621 ms | 8.662 ms |
| v2.1, all four options | 9.100 ms | 9.146 ms |

v2.1 reached **3.13×** GAGAvatar's median renderer FPS in this test.
The current clip and hardware produced a lower GAGAvatar latency than the
historical §4b run, so the ratio above uses the contemporaneous result.
The sustained RTX 2050 endpoint requirement remains unverified.
Temporal memory and multiview conditioning remain future experiments.

---

## 4m. Completed v2.1 medium run at 256 px

The full-data run finished 20,000 fine-tuning steps in 91.6 minutes. It
started from the v2 constant-flow checkpoint and enabled all four v2.1
modules and the training-only expression region loss. Step 20,000 had the
best validation L1 (0.0258), with 5.96 px mean flow error.

The 1,200-frame teacher holdout improved on both perceptual metrics in each
of the two yaw groups. Values are weighted by frame count.

| Absolute yaw | v2 DISTS | v2.1 DISTS | v2 LPIPS | v2.1 LPIPS |
|---|---:|---:|---:|---:|
| Within 17° | 0.0985 | 0.0940 | 0.0931 | 0.0856 |
| Beyond 17° | 0.1133 | 0.1094 | 0.1085 | 0.1037 |

The best checkpoint rendered all 468 frames of the original Matric clip
from the same preprocessed reference. The 256 px CUDA Graph renderer
measured 8.88 ms median and 8.93 ms P95 on the Quadro RTX 5000. These are
renderer-only timings for the trained 256 px checkpoint.

On the same 122 aligned real-video frames from §4k, results were mixed.
At the blink near 13.0 s, normalized eye aperture moved from 0.351 in v2
to 0.113 in v2.1, closer to the source at 0.067. At the open-mouth frame
near 17.3 s, aperture remained 0.003 in v2.1 versus 0.002 in v2 and 0.111
in the source.

| Absolute yaw | Frames | v2 DISTS | v2.1 DISTS | v2 LPIPS | v2.1 LPIPS |
|---|---:|---:|---:|---:|---:|
| 0–17° | 104 | 0.1223 | 0.1171 | 0.1070 | 0.1074 |
| 17–30° | 5 | 0.1374 | 0.1464 | 0.1135 | 0.1262 |
| 30° and above | 13 | 0.1761 | 0.1731 | 0.1532 | 0.1510 |

The checkpoint is `/mnt/pasindu_drive/lite_runs/gaga3d_v21_m256/best.pt`.
The trained preview is `/mnt/pasindu_drive/after_finetune/v2_1_matric_best.mp4`.

---

## 4n. v2.2 tracking experiment on the frozen v2.1 checkpoint

Both clips used identical reference pixels within each comparison. Both
had 100% detection, no scene cuts and no enhancement triggers. All 468
and 321 frames decoded in the comparison videos. MediaPipe in image mode
scored matched frames every fourth frame plus events 0, 161, 197, 259,
311 and 415 where available. The same clips informed tuning, so these
are development measurements. Lower is better for each column.

| Source | Tracking | Eye aperture MAE | Lip aperture MAE | DISTS | LPIPS |
|---|---|---:|---:|---:|---:|
| Matric (122) | v2.1 | .04489 | .01794 | .12425 | .11279 |
| Matric | v2.2 | .04242 | .01675 | .12447 | .11255 |
| my_video (85) | v2.1 | .06792 | .02172 | .13156 | .10437 |
| my_video | v2.2 | .06715 | .02042 | .13193 | .10431 |

A 0.15 rad jaw boost cap raised my_video mouth MAE to .02427. The selected
0.09 rad cap improved both clips on average. At Matric frame 311 the blink
went from .113 to .096 (source .067). At 415 the original FLAME projected
lip gap was already .157, rising to .390 with correction. The output gap
only changed from .003 to .007 (source .111). Projection and MediaPipe
use different landmarks. Investigate renderer response to controlled jaw
sweeps before increasing the gain again. Perceptual changes are mixed.

Server Quadro RTX 6000, 256 px, graph replay. Matric and my_video tracker
median/P95 in ms were 34.9/37.7 and 33.3/36.4, including inline measurement.
Estimated incremental processing (including amortized calibration) was
1.58/2.02 and 1.89/2.01 ms. Renderer alone took 6.64/6.67 and 6.67/8.11 ms.
These separate offline stages do not establish end-to-end or RTX 2050 FPS.

On the first 60 Matric frames resized to 360×488, compared to clean tracking
at that size, 23×23 Gaussian blur (sigma 4) gave 3.16 px mean error over
eight eye/lip landmarks, or 2.98 with enhancement. At 28% brightness it was
.460 vs .383 px. Mean second-difference magnitude increased from .168 to
.181 and .100 to .114 px/frame² respectively. No misses. Dark preprocessing
alone took 3.72 ms median. These synthetic tests cannot establish the benefit
on real motion blur. Both options remain independent and off by default.

Final previews are in `/mnt/pasindu_drive/after_finetune/` as
`matric_v22b_compare.mp4` and `my_v22b_compare.mp4`. Files without the
b suffix are the earlier stronger correction experiment.

---

## 4o. Native 512 px and mouth-weighted fine-tune

The 600-step probe warm-started v2.1 with the 512 px PixelShuffle head,
lip-region weighting and open-mouth sampling. Step 400 had the lowest
validation L1 at .0264, with 5.88 px flow error. The run took 3.2 minutes.
The first launch inherited nonzero GAN defaults and was stopped during setup.
The scored run used zero GAN weights.

The same v2.2 driving files and references were used in both arms.
DISTS and LPIPS are measured on aligned 192 px face crops. Lower is better.

| Source | Native render | Eye aperture MAE | Lip aperture MAE | DISTS | LPIPS |
|---|---:|---:|---:|---:|---:|
| Matric (122) | 256 | .04242 | .01675 | .12447 | .11255 |
| Matric | 512 | .03635 | .01404 | .10078 | .08489 |
| my_video (85) | 256 | .06715 | .02042 | .13193 | .10431 |
| my_video | 512 | .06974 | .02179 | .10834 | .08198 |

At 17.3 s in Matric, normalized rendered lip aperture rose from .007
to .067 (source .111). On my_video the average lip error increased 6.7%.
These comparisons change native resolution and fine-tuning together.
They measure the combined effect on two development clips.

Verified by decoding all 468 Matric frames at 720×976 and all 321
my_video frames at 720×1280. Source-size MP4s center the 512 px portrait
on the source-sized canvas, with resizing and padding. Three-way
comparisons retain 512 px per panel. The MP4s are silent.

On the Quadro RTX 6000, interleaving 120 timed renders per arm at
512×512 gave median/P95 of 6.42/6.46 ms for the CUDA Graph student and
34.72/45.55 ms for GAGAvatar. The median renderer throughput ratio was
5.4×. The v2.1 checkpoint with its RGB head repeated into PixelShuffle
took 6.36/6.40 ms in the same test. Source-size exports took 51.2 and
41.4 frames/s after keypoint extraction, including encoding. This
benchmark excludes live tracking and does not measure the RTX 2050.

The checkpoint is in `/mnt/pasindu_drive/lite_runs/gaga3d_v22_m512_mouth_nogan/best.pt`.
The source-size exports are `matric_v22_m512_source.mp4` and
`my_v22_m512_source.mp4` in `/mnt/pasindu_drive/after_finetune/`.
Replace `_source` with `_compare` for the three-way comparisons.

---

## 4p. v2.3 expression and detail experiments at 512 px

Four 120-step runs started from the same v2.2 checkpoint with a fixed
seed. The control kept the previous architecture and used uniform training
sampling. Each other arm changed one option. The balanced arm targeted
80/15/5 percent small, medium and large projected mouth openings within
each yaw band. Each new renderer path started with zero residuals.

| Run | Holdout DISTS | Holdout LPIPS | Matric mouth MAE | My video mouth MAE | Renderer median / P95 ms |
|---|---:|---:|---:|---:|---:|
| v2.2 starting checkpoint | .13246 | .11044 | .01404 | .02179 | 6.40 / 6.42 |
| Extra training control | .12328 | .11020 | .01353 | .02248 | 6.40 / 6.43 |
| Balanced expression | .12413 | .11046 | .01569 | .02357 | 6.40 / 6.43 |
| Facial patches | .12327 | .11020 | .01351 | .02197 | 6.92 / 6.94 |
| Native reference detail | .12320 | .11015 | .01380 | .02271 | 6.54 / 6.56 |

Holdout uses 114 yaw-stratified frames from 19 identities. Mouth MAE
uses 122 Matric and 85 my_video frames, with unchanged driving files.
Balanced sampling improved eye aperture MAE over the control on both
clips and raised lip aperture error. Facial patches reduced mouth error by about
2.3% on my_video versus the control. Their Matric
difference was below .00003. Both architecture changes were close to
the control on the teacher holdout. The starting checkpoint retained
better aligned DISTS and LPIPS on both real clips than any of the
short-run variants. These results support keeping v2.2 as the default.

The matched 512 px benchmark interleaved 120 timed renders per arm on the
Quadro RTX 6000. GAGAvatar took 40.42 ms median and 43.73 ms P95.
The facial patches cleared the renderer target at 5.84× GAGAvatar
median throughput. Tracking and encoding are outside that timing.

Checkpoints, comparisons and logs are in
`/mnt/pasindu_drive/lite_runs/gaga3d_v23_probe`. The three options are
available for future runs. Training and evaluation used shuffled
synthetic expressions, so temporal losses and real-image supervision
remain separate experiments.

---

## 4q. Mouth-only fine-tune

Two 500-step runs initialized from the native 512 px v2.2 checkpoint. One
trained an independent 96×96 mouth patch on an RGB loss centered on the
projected inner lips. It kept all existing weights and batch-normalization
buffers bit-identical. Step 100 had the lowest validation lip RGB error
(.03773). The control continued full-network training with the previous
flow and lip-weighted RGB losses. Step 400 had its lowest global validation
L1 (.0267). The runs used the same seed and number of training updates,
with different objectives and checkpoint selection criteria.

| Source | Frames | v2.2 lip aperture MAE | Mouth patch | Full fine-tune control |
|---|---:|---:|---:|---:|
| Matric | 119 | .01423 | .01469 | .01514 |
| my_video | 84 | .02189 | .02357 | .02035 |
| HDTF Casey | 40 | .02992 | .02994 | .02715 |
| HDTF Murphy | 40 | .06531 | .06509 | .05977 |

The HDTF excerpts use held-out identities, 160 source frames per clip,
and a common drive and reference for each comparison. At Matric frame 415
the source aperture was .111, v2.2 .067, mouth patch .064 and full fine-tune
.035. Wide-mouth MAE increased on both development clips with the mouth-only
patch. An eight-frame teacher spot check also found examples where the
teacher opened the mouth substantially wider than the real source. More
teacher RGB fitting alone may reinforce those discrepancies.

The matched server renderer benchmark interleaved 120 frames at native
512 px on the Quadro RTX 6000. Median/P95 was 6.35/6.39 ms for v2.2,
6.56/6.62 ms for the mouth patch, and 32.61/43.32 ms for GAGAvatar.
These timings exclude tracking and encoding.

The results do not support promoting either checkpoint as a general lip
motion upgrade. Real sequential footage with aligned inner-lip targets
would let the loss supervise closure and the opening trajectory directly.
Comparisons and logs are in `/mnt/pasindu_drive/lite_runs/gaga3d_lip_patch/eval`.

---

## 4r. Real consecutive speech supervision

The 600-step run used 1,432 consecutive pairs from eight local HDTF
speakers for training and 358 pairs from two other speakers for
validation. Real and rendered crops were normalized by inner lip corner
position, distance and roll. The loss combined mouth RGB L1 with
frame-to-frame RGB difference L1 at weight 0.5. Step 600 had the
lowest combined validation loss. Relative to step zero, validation
mouth RGB fell from .07653 to .07029 and frame-difference error from
.03300 to .02951. All 380 original checkpoint tensors stayed identical.
The only trained module was the 96×96 mouth patch.

| Test clip | Frames scored | v2.2 lip aperture MAE | Real-speech patch | v2.2 DISTS / LPIPS | Patch DISTS / LPIPS |
|---|---:|---:|---:|---:|---:|
| Matric | 119 | .01423 | .02027 | .09975 / .08391 | .10224 / .08573 |
| my_video | 84 | .02189 | .01940 | .10822 / .08198 | .10907 / .08436 |
| HDTF Casey | 40 | .02992 | .02503 | .08216 / .06052 | .08433 / .06126 |
| HDTF Murphy | 40 | .06531 | .05214 | .08620 / .07284 | .09209 / .07653 |

The patch reduced aperture error on three clips. It increased wide-opening
error on Matric and more often biased those openings toward closure. At
frame 415 the aperture was .111 in the source, .067 in v2.2 and .003 in the
real-speech patch. DISTS and LPIPS also worsened on all four test clips.
Keep v2.2 as the general-purpose checkpoint and evaluate the real-speech
patch per clip.

The run is in `/mnt/pasindu_drive/lite_runs/gaga3d_real_lips`.
`trained/best.pt` is the trained checkpoint. `eval` contains all four
comparison videos plus the original-size Matric and my_video exports
at 720×976 and 720×1280 respectively.

---

## 4s. The strict v1-vs-v2 pose comparison, assembled from data already on disk

Section 4d's headline -- v2 degrades +17.3% DISTS outside HDTF's yaw range, "an order of
magnitude" better than v1's +173.9% -- was flagged in that section and in `CLAUDE.md`'s
reporting rules as **indicative, not strict**: v1's figure is scored against real
photographs, v2's against the teacher's own renders, an easier target with no tracking
noise. Closing that gap needed scoring v2 against real photographs the way v1 was. That
measurement already exists, scattered across `compare_tracking.py`'s per-band output in
`gaga3d_v22_m512_mouth_nogan`'s and `gaga3d_real_lips`'s eval logs (sections 4o, 4r) -- it
had not been pulled together and compared against section 4c's table until now. No new
GPU time was spent; this is a re-reading of `matric.scores.log`.

Both figures are on **the same clip**, `matric_comparison.mp4`, scored against its own real
frames, so identity, lighting, camera and compression are identical between them:

| | inside 17 deg | outside 17 deg | change |
|---|---|---|---|
| v1 (section 4c), 337 / 63 frames | DISTS 0.0858, LPIPS 0.1250 | DISTS 0.2350, LPIPS 0.3996 | **+174% / +220%** |
| v2, native 512 px, 103 / 16 frames | DISTS 0.0909, LPIPS 0.0765 | DISTS 0.1567, LPIPS 0.1317 | **+72% / +72%** |

v2's outside-17 figure combines compare_tracking.py's 17-30 deg band (5 frames, DISTS
0.1428, LPIPS 0.1221) and its 30-90 deg band (11 frames, DISTS 0.1630, LPIPS 0.1361),
frame-weighted.

**This revises the headline, not just confirms it.** Against real photographs v2's
degradation is 2.4x smaller than v1's, not an order of magnitude smaller -- the teacher's-
renders figure in section 4d was a real result on an easier target, and should be read that
way from here on. **Inside 17 degrees the two models are not cleanly ordered**: v2's DISTS
is slightly worse (0.0909 vs 0.0858) while its LPIPS is clearly better (0.0765 vs 0.1250).
Quoting one metric alone would flatter whichever model that metric happens to favour --
exactly what `CLAUDE.md` section 4's rule on this exists to prevent.

What this is not: a fully matched protocol. v1 picked its reference frame by median eye
openness within the clip; v2's `tools/video_to_kp.py` picks by a sharpness-and-neutral-pose
score. Both aim at "a representative, near-frontal frame," but they are different criteria,
not the same one. The two pipelines also use different face-alignment crops before scoring
(`yaw_curve.py`'s versus `compare_tracking.py`'s), so the absolute DISTS/LPIPS scale may not
be perfectly shared even though both nominally score against the same real frames. And v2's
outside-17 bin has 16 frames, 5 of them in the 17-30 band -- the same thin-middle-bin caveat
section 4c raised about its own curve.

What is solid: same clip, same ground truth, same ~17 degree split point, no new inference
run. The direction and the rough size of the gap -- v2 is meaningfully but not overwhelmingly
more pose-robust than v1 against real footage -- survive those caveats; the exact multiplier
should not be quoted more precisely than "roughly 2-3x" until the protocols are matched.

---

## 4t. More keypoints (21 -> 42): a negative result, 13 Dec

`CLAUDE.md` section 9 item 4 flagged 21 farthest-point samples as a coarse basis
for a whole head's warp. Tested it: `tools/gaga_keypoints.py --n-kp 42 --force`
regenerated keypoints for all 275 identities (both splits), `train3d.py` and
`eval3d.py` gained a `--num-kp` argument (previously hardcoded to 21 with no CLI
path to change it), and the production checkpoint
(`gaga3d_v22_m512_mouth_nogan/best.pt`) was warm-started at `--num-kp 42`. Five
tensors that depend on keypoint count shape-mismatch against a 21-keypoint
checkpoint and were reinitialised rather than warm-started:
`dense_motion.hourglass.down_blocks.0.conv.{weight}`, `dense_motion.mask.{weight,bias}`,
`dense_motion.residual_flow.weight`, `dense_motion.occlusion.weight`. Everything
else -- the generator, the encoder, the mouth patch -- kept its trained weights.

Trained 4,000 steps (`gaga3d_v24_kp42_probe`), same loss weights and architecture
flags as the default checkpoint, no GAN. A first read at step 600 showed flow
error worse than baseline and validation L1 still falling steeply -- correctly
flagged at the time as likely an artifact of undertraining the five reinitialised
tensors, not a result (`CLAUDE.md` section 6 rule 4) -- so the run was extended to
4,000 before drawing a conclusion.

| metric | v2.2 (num_kp=21, default) | kp42 probe, step 4,000 | change |
|---|---|---|---|
| flow error, overall | 5.93 px | 6.81 px | 15% worse |
| flow error, 0-17 deg | 4.11 px | 4.65 px | 13% worse |
| flow error, 17-30 deg | 5.53 px | 6.30 px | 14% worse |
| flow error, 30-90 deg | 8.14 px | 9.46 px | 16% worse |
| DISTS inside 17 deg | 0.1343 | 0.1612 | 20.0% worse |
| LPIPS inside 17 deg | 0.1319 | 0.1990 | 50.9% worse |
| HFCORR inside 17 deg | 0.0431 | 0.0137 | 68.3% worse |
| DISTS outside 17 deg | 0.1442 | 0.1720 | 19.3% worse |
| LPIPS outside 17 deg | 0.1519 | 0.2113 | 39.1% worse |
| HFCORR outside 17 deg | 0.0425 | 0.0100 | 76.6% worse |

**Regressed on every metric, inside and outside 17 degrees.** The run had plateaued,
not stalled mid-fall: flow error oscillated in a 6.8-7.3 px band over the last
2,200 steps rather than trending toward baseline, and validation L1's last large
drop (0.0284 -> 0.0272) came at the very final checkpoint, so a small amount of
residual improvement cannot be ruled out, but the gap to baseline (5.93 px) did not
look like it was closing.

The HFCORR collapse is the sharper signal than DISTS/LPIPS -- per `CLAUDE.md`
section 6 rule 10, DISTS/LPIPS mix detail quantity with detail placement, and
HFCORR isolates placement. A 68-77% drop there means the 42-keypoint dense motion
module is placing detail markedly worse, not just rendering it softer. The most
likely explanation: five tensors were reinitialised from scratch and asked to learn
a correspondence over twice as many keypoint channels in the same 4,000-step budget
that the 21-keypoint module needed (per section 4g-4i's flow frontier work) far more
steps than this to reach 5.9 px in the first place -- this probe never gave the new
module a fair shot at reaching the same state, only a warm-started approximation of
one.

**What this does and does not show.** It does not show that more keypoints cannot
help -- the comparison is confounded by training budget, exactly as flagged before
extending to 4,000 steps, just less severely than at step 600. It does show that
naively increasing `--num-kp` and reinitialising the keypoint-dependent tensors is
not a cheap win: at this budget it is a clear regression, worst on the metric that
isolates placement. Pursuing more keypoints further would need either a training
budget comparable to the original flow module's, or a warm-start strategy that
does not reinitialise those five tensors from scratch (e.g. tiling or interpolating
the old 21-channel weights into 42 channels instead of discarding them) -- neither
attempted here. Given the disk and compute cost already spent on four other
architecture probes this week (section 4p) with the same "not promoted" outcome,
this is not recommended as the next thing to try without a specific reason to
expect the budget problem is fixable cheaply.

The regenerated 42-keypoint `params.npz` files and `kp_indices.json` were left in
place on `/mnt/pasindu_drive/gaga_data` after this probe (the previous 21-keypoint
`kp_indices.json` is backed up as `kp_indices_21.json.bak` in the same directory);
restore it before training anything else at `--num-kp 21`, since every other
checkpoint on disk, including the default, was trained against 21 keypoints and
will warm-start incorrectly against 42-keypoint data without `--num-kp 42` set
explicitly.

---

## 4u. Why the lips are poor: the warp never receives the lip motion, 13 Dec

Four lip-sync fine-tunes (4o-4r) each improved mouth-opening MAE on 3 of 4 clips and
made whole-face DISTS/LPIPS worse on all 4. All four changed the **generator**. This
asks the prior question none of them asked: does the lip motion reach the **warp**?

It does not. Measured with `tools/lip_signal_audit.py` on both designated test clips.

**The driving keypoints are nowhere near the lips.** Of the 21 farthest-point samples,
**zero** are within 20 mm of any lip landmark; the closest is 37 mm (vertex 3599, the
chin) and only 4 of 21 move with the jaw joint at all (FLAME skinning weight > 0.1).

This is not a tuning accident, it is what farthest-point sampling does: it maximises
spread over the whole 5023-vertex head, so it systematically under-samples a small,
high-motion region. Re-running the sampler confirms the mouth is starved at every
count:

| n_kp | within 20 mm of a lip | closest | jaw-coupled (w>0.1) |
|---|---|---|---|
| 21 (current) | 0 | 35.4 mm | 4 |
| 42 (the v2.4 probe) | 0 | 22.3 mm | 8 |
| 84 | 2 | 0.3 mm | 21 |
| 168 | 4 | 0.3 mm | 37 |

**This independently explains why section 4t's 42-keypoint probe did not help the
lips** -- doubling the samples still put nothing within 20 mm of a lip. Reaching the
mouth by farthest-point sampling alone needs ~84+ keypoints, i.e. 4x the motion-module
width for 2 lip points. It is the wrong instrument.

**How much motion is actually lost.** `DenseMotion25D` blends per-keypoint local
motion fields with learned spatial masks; it does not decode expression globally. So
a lip pixel's motion is a locally-weighted combination of nearby keypoint
displacements, and a keypoint 37 mm away contributes its own displacement, not an
inference about lip curling. Modelling that hypothesis class generously -- Gaussian
distance weights, sigma swept, best case kept -- gives the ceiling on lip accuracy
for a given keypoint set:

| keypoint set | matric_comparison | my_video |
|---|---|---|
| current 21 | **20%** of lip motion transportable | **18%** |
| 21 + 8 lip | 64% | 67% |
| 21 + 16 lip | **70%** | **75%** |
| 21 + 24 lip | 70% (saturated) | 75% (saturated) |

Residual at 21 keypoints is 3.41 mm mean / 16.11 mm on the worst frame
(matric_comparison), against lip motion of 4.25 mm mean / 44.23 mm max. **Roughly
four fifths of the lip motion cannot be transported by the current driving signal at
all**, and no amount of generator training recovers it, which is exactly the shape of
4o-4r's results: small aperture gains from a decoder guessing, whole-face cost from
the guessing.

Both clips agree, and the benefit saturates at 16 lip keypoints on both.

**A measurement that was degenerate, recorded so it is not re-made.** The first
version of this test fitted a *global* linear decode from the 21 keypoints to the lip
vertices on held-out frames. It reported 0.002 mm error -- apparently proving the
keypoints carry the lips perfectly. They do, information-theoretically: every vertex
is a function of the same 109-dim expression code, so 63 keypoint dimensions suffice
to invert it. That is irrelevant to a local warp, which has no mechanism to perform
that inversion. Per section 6 rule 7, the control has to be in the model's actual
hypothesis class, and the first one was not.

**What this does not establish.** That adding lip keypoints will improve DISTS/LPIPS.
It establishes that the input signal has ~4x headroom the renderer currently cannot
see, which is a necessary condition for the four previous attempts to have been
fixable at all, not a sufficient one. The 42-keypoint probe (4t) showed that changing
the keypoint count and reinitialising the five keypoint-shaped tensors costs more
than it gains at a 4,000-step budget; the intervention this finding motivates is
different in a specific way -- **append** lip keypoints so the existing 21 channels
keep their trained weights, and only the new channels initialise. The tail convs take
`[48 decoder channels, then (K+1) keypoint-grouped input channels]`
(`Hourglass.out_filters = block_expansion + in_features`), so that channel-preserving
copy is well-defined rather than a reinitialisation. Untested as of this entry.

---

## 4v. The fix: 16 lip keypoints, grown not reinitialised -- improved, 14 Dec

Section 4u diagnosed the cause; this tests the fix it motivated. `tools/gaga_keypoints.py`
gained `--kp-indices` to accept an explicit vertex set (farthest-point sampling cannot
produce one with lip coverage, section 4t/4u), and `tools/lip_signal_audit.py --emit`
built one: the current 21 base keypoints plus 16 more, farthest-point-sampled **inside
the 20 mm lip region only**. 16 was chosen because transportable lip motion saturates
there (70-75%, section 4u) -- 24 lip keypoints measured the same.

**The warm start is the part that had to be different from section 4t.** The kp42 probe
reinitialised its five keypoint-shaped tensors from scratch and the warp took the full
4,000-step budget just to approach its starting correspondence. This time the new
keypoint set **extends** the old one (`kp_indices.json` records the original 21 as a
`"base"` field, and a new `tools/train3d.py --grow-kp` flag checks it is still a prefix
before trusting it), so the trained tensors could be **grown, not discarded**:

- `DenseMotion25D` lays its hourglass input out group-major -- one `(compress+2)`-channel
  group per keypoint, background first -- and `Hourglass.out_filters` puts the fixed
  `block_expansion` channels before the keypoint-grouped input. So the trained tensor
  occupies a prefix of the grown one on **every** axis of every keypoint-shaped tensor,
  and a prefix copy is well-defined, not a guess.
- New input channels (`hourglass.down_blocks.0.conv`, `mask.weight`, `residual_flow.weight`,
  `occlusion.weight`) start at exactly zero: a zeroed input weight still receives a
  gradient (`input activation x upstream gradient`) and learns from step 1, through
  already-trained downstream paths.
- The new `mask.bias` entries start **below every trained one** (trained minimum minus
  3.0), so the new parts claim negligible softmax share at init rather than competing
  with parts that already know how to warp. Verified: 3.0% combined share from bias alone
  before any training.
- Verified directly before training: of 380 model tensors, **375 are bit-identical** to
  `gaga3d_v22_m512_mouth_nogan/best.pt`; the 5 keypoint-shaped ones grow with their
  trained region preserved exactly (checked tensor-equal on the copied slice). Params
  30.34 M -> 30.77 M (+1.4%), no latency-relevant change.

Trained `gaga3d_v25_lipkp`, same loss weights, size and step budget as section 4t
(4,000 steps, no GAN), so the two are a controlled comparison of **how** the keypoint
count changed, not a different experiment. The early log confirms what the design
predicted: flow error measured **6.5 px at step 50, 6.0 px by step 150** -- already at
v2.2's own converged 5.9-6.1 px, instead of the kp42 probe's 11.9 px start that took the
whole run to merely approach a worse number.

| metric | v2.2 (21 kp) | kp42 probe (4t) | **v2.5 (21+16 lip kp)** |
|---|---|---|---|
| DISTS inside 17 deg | 0.1343 | 0.1612 (20% worse) | **0.1137 (15.4% better)** |
| LPIPS inside 17 deg | 0.1319 | 0.1990 (51% worse) | 0.1303 (within noise) |
| HFCORR inside 17 deg | 0.0431 | 0.0137 (68% worse) | **0.0536 (24.4% better)** |
| DISTS outside 17 deg | 0.1442 | 0.1720 (19% worse) | **0.1267 (12.1% better)** |
| LPIPS outside 17 deg | 0.1519 | 0.2113 (39% worse) | 0.1511 (within noise) |
| HFCORR outside 17 deg | 0.0425 | 0.0100 (77% worse) | 0.0457 (within noise) |

**VERDICT: improved**, on every metric that moved past the stated noise thresholds, and
regressed on none. This is the opposite pattern from the kp42 probe on the identical
budget and loss weights -- confirming the cause was the *which* (lip coverage), not the
*how many* (keypoint count), exactly as section 4u argued.

**Mouth-region DISTS specifically** (`eval3d.py`'s `mouth:dists`, the box the lip-sync
fine-tunes 4o-4r also used) improved in every yaw band, not just the whole-face average:

| yaw band | v2.2 | v2.5 | change |
|---|---|---|---|
| 0-10 deg | 0.1819 | 0.1685 | 7.3% better |
| 10-17 deg | 0.1867 | 0.1744 | 6.6% better |
| 17-25 deg | 0.1879 | 0.1768 | 5.9% better |
| 25-35 deg | 0.1906 | 0.1795 | 5.8% better |
| 35-90 deg | 0.1937 | 0.1849 | 4.5% better |

This is the result 4o-4r were looking for and did not find: **whole-face and mouth-region
quality improved together**, rather than trading one for the other. The difference from
those four attempts is exactly what section 4u predicted -- they changed the generator
with a driving signal that could not reach the lips; this changes the driving signal.

**Visual check**, `matric_comparison.mp4` (rendered with `tools/render_video3d.py`,
`--side-by-side`, at 512 px native, both checkpoints from the same reference frame 21):
at frame 420 -- the widest mouth opening in the clip, ~17.5 s, the same moment
section 4o-4r's write-up flagged as the hardest -- both checkpoints show the mouth open
with teeth visible; the aggregate win is not concentrated in one dramatic frame. At
quieter frames (0, 100, 350) the lip *shape* differs more visibly: v2.5's lip curve and
corner position track the reference more closely, where v2.2 noticeably flattens the
mouth. Comparison files: `/mnt/pasindu_drive/after_finetune/v25_lipkp/matric_3way.mp4`
and `myvideo_3way.mp4` (reference | v2.2 | v2.5, both test clips, both checkpoints from
the same cached reference-frame track).

**Pose sensitivity got slightly worse in relative terms**: inside-to-outside DISTS
degradation is +11.5% for v2.5 against +7.3% for v2.2, even though both absolute numbers
improved. Worth tracking, not yet worth acting on -- the absolute quality is better in
both bands.

**Not yet checked**: a direct mouth-aperture MAE figure comparable to 4o-4r's own
numbers (they measured aperture error specifically; this entry has mouth-region DISTS,
a related but not identical quantity). Whole-face DISTS/LPIPS/HFCORR are what section 4
requires quoting together, and are the project's standing metrics; aperture MAE was
section 4o-4r's own addition and has not been re-run here.

**Recommendation.** Promote `gaga3d_v25_lipkp/best.pt` to the default checkpoint,
replacing `gaga3d_v22_m512_mouth_nogan/best.pt`. It improves on every metric the project
already tracks, costs no latency, and the one caveat (relative pose sensitivity) does not
reverse the absolute win in any band measured. The data directory must stay at the
37-keypoint set (`kp_indices.json`'s current state) for this checkpoint to be usable;
`tools/render_video3d.py` and `tools/eval3d.py` both now read `num_kp` from the
checkpoint and raise rather than silently mismatch (the same gap section 4t closed in
`train3d.py`, found again here in `render_video3d.py` and fixed the same way).

### v2.6 overnight lip experiments, 14 Dec 2026 (completed)

On the sampled frames of `my_video.mp4`, v2.5 reduced wide-opening
aperture MAE from 0.1079 to 0.0535 versus v2.2 (6 samples), but small-opening
MAE increased from 0.0150 to 0.0203 (61 samples). On Matric, small-opening
MAE improved from 0.0081 to 0.0075 (101 samples). These clip-specific results
motivate testing sampling before adding another renderer module.

Each 10,000-step trial starts independently from v2.5 best with seed 42,
batch 4, learning rate 5e-6, 37 keypoints and 512 px output. All keep the
same renderer. A continues the original open-mouth bias of 2. B replaces it
with 80/15/5 sampling across opening sizes within yaw bands. C keeps A's
sampling and adds a weight of 2 on RGB first-difference error around inner
lip landmarks. This spatial loss tests edge fidelity. Motion still needs
separate verification on video.

The suite lives in `~/lite_runs/gaga3d_v26_overnight/`. See `train.sh`,
`evaluate.sh`, per-run `STATUS.md` and the generated `REPORT.md`.
Checkpoints are selected by validation L1 every 500 steps. Compare lip
aperture MAE and bias on both clips, inspect the previews for motion and
eye regressions, and review holdout DISTS, LPIPS and HFCORR. Require at
least 2× GAGAvatar median renderer FPS at 512 px. The speed test excludes
tracking and encoding. No automatic checkpoint promotion.

All three trials finished. B reached its best validation L1 of 0.0264 at step 9,500.
It reduced small-opening MAE on my_video from 0.0203 to 0.0151 but increased
wide-opening MAE on Matric from 0.0468 to 0.0654. Its median renderer speedup
was 3.61×. See the suite report for per-band results.

### Full-frame camera composites, 14 Dec 2026

The offline prototype uses B's saved render. It fits a similarity transform using
12 landmarks, feathers inside both facial outlines and matches mean color.
Hair, shoulders and room come from each original camera frame. Missing faces,
poor input quality or poor alignment trigger passthrough. Both H.264 outputs
in `files/v2.6-background/` retained audio and original frame counts.

| Clip | Size | Blended | Two tracking passes | Blend | Total median / p95 |
|---|---|---|---|---|---|
| Matric | 720×976 | 468/468 | 62.36 ms | 4.24 ms | 66.81 / 71.61 ms |
| my_video | 720×1280 | 321/321 | 63.94 ms | 4.85 ms | 68.67 / 73.16 ms |

Times cover postprocessing on decoded frames. Rendering and encoding cost extra.
Sampled turns kept the room stationary relative to the source. The face appears
softer and gaze can diverge during turns. Hand occlusion and live transport
remain untested. See TRAINING.md for reproduction.

### Cached room image at the v2 receiver

The receiver composes a native 512 px render onto a single cached room JPEG.
Registration uses six normalized camera points and the corresponding projected
FLAME points. This removes both post-render detection passes. The sender
can save placement in its existing tracking pass with `--save-placement`.

| Clip | Blended frames | Composite median / p95 | Offline receiver export |
|---|---|---|---|
| Matric | 468/468 | 12.76 / 15.36 ms | 34.3 frames/s |
| my_video | 321/321 | 14.10 / 18.81 ms | 30.6 frames/s |

The export throughput includes the student (8.4 ms median at 512 px on
these runs), frame preparation and MP4 encoding. It excludes sender tracking,
network transport, and subsequent H.264 conversion. The room JPEGs are about
75 kB and 68 kB respectively. Six float16 point pairs take 24 bytes per frame
before framing, or 5.76 kbit/s at 30 fps, in addition to the motion stream.
This is a placement payload estimate. No call bandwidth was measured.

The clips used inpainted plates and a replicated bottom strip on the avatar
to cover the camera framing. Exposed inpainting and stretched torso texture
are visible. A room-only photo can avoid the inpainting artifact. Independent
shoulder motion, hand occlusion and browser transport still need validation.
The 2× GAGAvatar goal has not been verified for the composited path.

### Body plate: the real torso instead of a stretched strip, 14 Dec 2026

The stretched strip was the most visible fault: vertical streaks and a skin-coloured
bar down the shirt on `my_video`. `prepare_scene3d.py --keep-body` now removes only
hair and face (MediaPipe six-class model, classes 1 and 3, dilated by 1/40 of the
frame) and keeps the reference frame's real neck and clothes in the cached JPEG.
`render_video3d.py --body-plate` then fades the render out between 0.9 and 1.6
eye-to-mouth distances below the mouth and drops the strip. Two further fixes apply
in this mode only: the mask is eroded one step further, because a dark outline from
the black render background was visible against the room (the v2.6 receiver has the
same outline), and the render fades to zero near all four edges of its square crop.
The legacy path is unchanged.

Same drive, placement and checkpoint (v2.6 B) as the receiver above; only the plate
and compositing changed. Visual result on both clips: real shirt, collar and logo on
`my_video`, real shoulders on Matric, no outline, no crop edges. 321/321 and 468/468
frames blended, composite 12.4 / 16.0 ms and 11.7 / 14.5 ms median / p95. The plate
is still one JPEG per call (107 kB for `my_video`), so the per-frame payload is unchanged.
Outputs are in `files/v2.7-bodyplate/`.

**Still wrong:** (1) the torso is a still photograph and will not follow the caller
leaning or shrugging; (2) the painted-in area behind the original head is streaky
Telea fill at quarter resolution, visible beside the head on Matric's large turns
(bag and curtain colours smeared). **Negative result:** building that area from
background pixels seen in other frames (per-pixel median, static camera) recovered
only 3% (`my_video`, 11 s) and 2-5% (Matric, 3-20 s) of the hidden room: the callers
rotate their heads but barely translate, so the wall behind is never uncovered. The
code was removed. A room-only photo or a learned inpainter is what remains.

**Chosen: a room photo (`prepare_scene3d.py --room`), 14 Dec.** The plate becomes that
photo, scaled and centre-cropped to the camera frame, with the caller's body (soft
MediaPipe matte, head removed as above) taken from the reference frame. Nothing is
inpainted. An empty-room photo from the same camera position gives the real room; any
other image works as a virtual background. Checked on `my_video` with a synthetic grey
studio gradient (no empty-room photo exists for either test clip): clean behind the head,
body edges clean apart from a faint light rim on the shoulders where the original wall
survives the soft matte. 321/321 blended, composite 13.1 / 13.7 ms median / p95.
`files/v2.7-bodyplate/myvideo-studio-receiver.mp4`. **Not yet tested with a real
empty-room photo**, which is the case that matters for registration with the room.

---

## 4w. Real HDTF frames as targets (mixed supervision probe), 14 Dec

The teacher is 27% softer than a photograph and the student inherits ~84% of its
softness (section 3). This probe adds real frames as targets, as CLAUDE.md lists for
the case the inherited ceiling binds. One variable: v2.5's exact configuration, warm
start from `gaga3d_v25_lipkp/best.pt`, 3,000 steps (21.6 min, 9.3 img/s), 30% of
samples real.

**Data (`tools/real_data.py`).** 46 HDTF clips, one per speaker, 300 frames each,
stride 2: 40 training speakers, 6 held out. The held-out 6 appear only in v1's
validation list. v1's split is not identity-disjoint (several validation speakers
have training clips), so it was not reused as-is. Each clip is tracked by
`video_to_kp.py --track-ref video --save-placement` (37 keypoints). Each frame is
warped into the 512 px render frame by a similarity fitted on six landmarks, then
matted to black. A loss mask (hair, face and neck, dilated) restricts every pixel
loss to the head. The real samples carry no flow term. Median fit residual 0.7-3% of
the eye span.

**Placement had to come from the student, not from FLAME.** Warping to the projected
FLAME landmarks put the real face about 8% larger than, and offset from, where v2.5
draws it. The same landmarks sit exactly on the teacher's renders. On real-video
drives the student places the face differently, cause not identified. The builder
therefore detects the six landmarks on v2.5's own render of each frame and fits to
those. The render decides only where the face goes; every target pixel is real. The
remaining mismatch is real: v2.5 draws the head outline (hair, ears, jaw) smaller
relative to the eyes and mouth than the person's.

**Scoring (`tools/eval_real.py`).** Prediction and real target are both masked to the
head. `best.pt` (step 1,000) was selected on teacher validation, so it is unbiased on
real data. `best_real.pt` (step 2,500) was selected on the held-out speakers' masked
L1, so its numbers on those speakers are optimistic and are not quoted.

| real frames | v2.5 DISTS / LPIPS / mouth | probe `best.pt` | change |
|---|---|---|---|
| 6 unseen HDTF speakers, 897 frames, all < 17 deg | .1339 / .1108 / .2028 | .1288 / .1049 / .1760 | -3.8% / -5.3% / -13.2% |
| Matric + my_video, 789 frames | .1510 / .1519 / .1988 | .1478 / .1488 / .1967 | -2.1% / -2.0% / -1.1% |
| same, > 17 deg only, 59 frames | .1918 / .2116 / .2456 | .1887 / .2118 / .2429 | -1.6% / 0.0% / -1.1% |

Eyes DISTS on the unseen speakers: .1646 -> .1550 (-5.8%).

| teacher renders (eval3d, 1,200 frames) | v2.5 in / out 17 deg | probe in / out |
|---|---|---|
| DISTS | .1137 / .1267 | .1137 / .1259 |
| LPIPS | .1303 / .1511 | .1319 / .1520 |
| mouth DISTS | .1708 / .1804 | .1694 / .1814 |
| HFCORR | .0536 / .0457 | .0492 / .0537 |

`best_real.pt` (step 2,500) on teacher renders: DISTS .1137 / .1277, LPIPS .1320 / .1535
in / out 17 deg, i.e. +0.8% / +1.6% outside 17 deg against v2.5. The later checkpoint
drifts slightly on turned heads, so `best.pt` is the one to carry forward.

**Reading.** Real targets help on real people the model never saw, most at the mouth
(-13%), without a measurable cost on the teacher's pose-varied renders (within +-1.2%).
On the project's own two phone clips the gain is small (-1% to -2%), below what one
unrepeated run can establish (section 6 rule 9). The watcher's "flow not learning"
flag is expected: the warm start already had v2.5's converged flow (~6 px) and kept it.

**Not yet done:** a longer run, a higher real fraction, repeat-run variance, and real
data closer to phone footage. All HDTF frames fall under 17 deg, so real supervision
says nothing about turned heads; the teacher still covers those. Checkpoints:
`/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/`. Side-by-side videos (real |
v2.5 | probe, head mask applied): `/home/pasindu/real_data/testclips/compare/`.

---

## v2.9 receiver and controlled real-data experiments

The receiver previews combine the v2.7 body plate with v2.8 `best.pt`
(step 1,000). The corrected three-way videos use the same checkpoint.
All files are in `files/v2.9/`.

| Clip | Resolution | Frames blended | CPU composite median | CUDA composite median |
|---|---|---:|---:|---:|
| Matric | 720×976 | 468/468 | 11.16 ms | 2.41 ms |
| my_video | 720×1280 | 321/321 | 11.72 ms | 3.27 ms |

CUDA export times include frame download. In a separate interleaved run on
the Quadro RTX 6000 using Matric motion, medians / p95 were 6.76 / 6.79 ms
for the portrait renderer, 8.44 / 8.65 ms with the CUDA body plate and BGR
download, and 26.90 / 29.71 ms for the GAGAvatar portrait renderer. The
measured receiver speedup was 3.19×. The test excludes camera tracking,
transport and encoding. The optional shoulder warp was outside this benchmark.

The moving torso preview uses two clothing patches in a sender reference,
a cached premultiplied torso and a synthetic room. A low-confidence match
decays toward the reference position. Each pair of displacement vectors
uses 8 bytes per frame as float16. The one-clip export blended 321/321 frames.
It tests small shoulder shifts under a fixed camera. Larger body motion,
independent neck deformation and occlusions are open.

Controlled fine-tunes in `~/lite_runs/gaga3d_v29_controlled/` use a common
step-1,000 warm start, seed 42, LR 5e-6, 4,000 steps per run, and validation
every 250 steps. A uses 30% real frames, B uses 50%, and C uses 50% with
2× sampling weight for teacher frames with absolute yaw of at least 17°.
The suite evaluates teacher-selected checkpoints against v2.8 and v2.5 on
held-out HDTF and phone footage. Teacher evaluation is saved per run.

The suite finished at 17:58 Sri Lanka time on 14 Dec. Relative to v2.8
step 1,000, lower scores indicate improvement.

| Run | Held-out HDTF head DISTS | Phone head DISTS | Phone mouth DISTS | Phone head DISTS over 17° |
|---|---:|---:|---:|---:|
| A, 30% real | +0.2% | +2.3% | +1.4% | +1.9% |
| B, 50% real | −1.7% | +1.1% | +0.5% | +2.1% |
| C, 50% real with yaw weighting | −1.9% | +1.3% | +0.5% | +1.8% |

HDTF evaluation covered 897 frames from six speakers, all within 17° of
frontal. The two phone clips covered 789 frames, including 59 above 17°.
C reduced mouth DISTS by 0.7% on those 59 frames, while head LPIPS
increased by 1.4%. Keep v2.8 step 1,000 for the receiver based on these
results. The suite directory contains `heldout.json` and `phone.json`.

---
 
## Portrait motion and low-yaw PSNR, 14 Dec 2026

Compared v2.8 step 1,000, its optional reference-detail blend, the static and
motion-warped reference, and GAGAvatar on 789 source frames. PSNR is mean
per-frame RGB PSNR inside the same real head mask, using the existing aligned
crops. Crop alignment came from v2.5-render landmarks, making model placement
and illumination part of this score. These values do not establish an
alignment-independent PSNR ceiling.

| Clip, absolute yaw 0–5° | Frames | v2.8 | Reference detail | Warp | Static | GAGAvatar |
|---|---:|---:|---:|---:|---:|---:|
| Matric | 392 | 22.38 | 22.38 | 21.80 | 20.89 | 22.19 |
| my_video | 321 | 18.91 | 18.91 | 18.51 | 18.52 | 18.74 |

Matric v2.8 scored 22.18, 20.69, 19.08 and 18.19 dB in the remaining bands
5–10°, 10–17°, 17–30° and above 30°. See the JSON for counts and all arms.
Detail transfer had no practical PSNR benefit. It adds about 0.42 ms to
v2.8 in the interleaved RTX 5000 test (9.57 to 9.99 ms median). GAGAvatar
measured 29.14 ms median, or 2.92× the detail variant's frame time.
The timing covers rendering, with camera tracking and encoding outside the loop.

| Clip | Mouth correlation, FLAME / v2.8 | Left eye amplitude, FLAME / v2.8 | Right eye amplitude, FLAME / v2.8 |
|---|---:|---:|---:|
| Matric | 0.939 / 0.851 | 103% / 55% | 95% / 67% |
| my_video | 0.884 / 0.853 | 75% / 21% | 67% / 49% |

Amplitude is the standard deviation of the aperture trace divided by the same
quantity on the original footage. FLAME and MediaPipe use different aperture
landmarks. The gap suggests checking eyelid motion preservation after FLAME.
Matric mouth motion was also damped after FLAME. The other phone clip already
lost some lip amplitude at the FLAME stage. Eye-closure F1 is frame-based and
uses 60% of the original eye aperture's 80th percentile as its threshold.
Gaze, lip-contour error and audio synchronization were outside this audit.
The clips and JSON are in `files/v3.0-motion/`.

Keep the standard v2.8 render for now. The optional Charbonnier, MS-SSIM,
high-frequency and reference-consistency training losses passed a two-step
smoke test with backward and validation. This test provides no quality
comparison. Temporal supervision and landmark representation changes are open.

## v3.1 portrait experiments and alignment audit, 14 Dec 2026

A, B and C finished on GPU 1. All three started independently from v2.8
step 1,000. The receiver uses that baseline. The experiments rendered
portraits with background compositing disabled.

| Clip, absolute yaw below 5° | Frames | Raw masked PSNR | Affine fit | Affine and colour fit |
|---|---:|---:|---:|---:|
| Matric | 392 | 22.38 dB | 23.56 dB | 23.72 dB |
| my_video | 321 | 18.91 dB | 21.42 dB | 21.65 dB |

All eligible frames converged. The fit uses the actual target frame and is
diagnostic only. Alignment explains more of the gap than a subsequent RGB
gain and offset fit on both clips. The alignment test cannot distinguish
crop bias from pose, scale or reconstruction errors. After both fits,
eye and mouth MSE was 242 versus 291 elsewhere inside the Matric mask,
and 300 versus 481 on my_video. Increasing local loss alone may have
limited impact on overall PSNR. See `tools/psnr_breakdown.py` and
`files/v3.0-motion/*-psnr-breakdown.json`.

The 53-point plus temporal smoke test completed two optimizer steps,
validation, a 321-frame 512×512 render and motion scoring. The 16 added
controls use approximate FLAME geometry. Checking four lid points in the
landmark projection convention gave median errors of 1.99 and 2.11 px
on Matric and my_video. Both eyes' vertical gap traces correlated above
0.999 with the stored FLAME traces. This checks input geometry only.
The generated eyes still need independent motion scoring.

All runs were scored using the exported teacher-validation `best.pt`.
The held-out 0–10° band contains 857 frames from the 897-frame HDTF set.
The two phone clips contribute 321 and 392 frames below 5°.

| Run | Export step | my_video PSNR <5° | Matric PSNR <5° | Mean blink F1 change | Median render speed vs GAGAvatar |
|---|---:|---:|---:|---:|---:|
| v2.8 baseline | 1,000 | 18.908 dB | 22.385 dB | — | 3.06× |
| A_blink | 250 | 18.896 dB | 22.281 dB | +0.096 | 3.05× |
| B_eyes | 1,750 | 19.006 dB | 22.446 dB | −0.016 | 2.93× |
| C_temporal | 250 | 18.941 dB | 22.383 dB | +0.043 | 3.06× |

A gave the largest mean improvement in eye and mouth amplitude accuracy.
On Matric its right-eye blink F1 rose from 0.476 to 0.796, while the
left eye moved from 0.301 to 0.297. Every candidate had left-eye blink F1
of 0 on my_video. Mouth aperture correlation on my_video rose from
0.853 to 0.888 with A and 0.885 with C. The changes on Matric were smaller
(0.851 baseline, 0.854 A and 0.857 C). B bought about 0.06–0.10 dB at
low yaw but showed little aggregate motion improvement. The 0–10° HDTF
DISTS, LPIPS and local-region scores stayed within 1.5% of baseline for
all three arms.

The combined run did not start. A missed the 0.10 dB per-clip PSNR limit
by 0.0035 dB on Matric. B and C fell short of the minimum motion gains.
Treat A as the motion candidate for a wider comparison. The close PSNR
margin and the asymmetry between eyes make two clips too few to select
a replacement. The matched speed benchmark excludes tracking and
encoding. See `files/v3.1-motion/` for the MP4s, per-clip scores, held-out
metrics and selection log.

## v3.2 SemFace sender evaluation

The experiment compares raw v3d, raw v3c, calibrated v3c and calibrated v3c
with learned lip correction using fixed v2.8 and A checkpoints. Each clip uses
one reference and one head pose trace. JonKyl_0 and JimRisch_0 extend the
comparison to HDTF validation footage. A separate blurred JimRisch pass tests
tracking degradation against the same clean scoring targets.

For my_video, the regenerated v3d drive matched the existing reference RGB,
reference keypoints, pose rotations and blendshapes exactly. The maximum
difference in driven 3D keypoints was below 1e-6. The learned correction
modified only its 28 designated mouth blendshape channels. Its update and
inference cost 0.043 ms median and 0.079 ms at P95 on the initial clip, with
face tracking excluded.

The calibrated and corrected drive helped v2.8 on my_video, where mouth
correlation rose from 0.859 to 0.884 and aperture error fell from 0.0163
to 0.0155. On the four clean clips, mean mouth correlation fell from 0.853
to 0.835 on v2.8 and from 0.860 to 0.832 on A. Mean mouth aperture error
rose from 0.0317 to 0.0454 on v2.8 and from 0.0297 to 0.0454 on A.
The correction also raised aperture error on the blurred JimRisch repeat.
The full corrected drive cost about 0.16 dB below 5° on clean JimRisch for
both checkpoints. Keep the current v3d drive as the default.

On my_video the image-left eye aperture amplitude ratio was 1.11 from
the source tracker, 0.75 in the v3d FLAME drive, 0.20 after v2.8 and 0.28
after A. The geometry and tracker use different landmark definitions.
The large drop after FLAME remained with the corrected drive. Both
checkpoints took 9.50–9.59 ms median across two matched benchmark runs
on the RTX 5000. GAGAvatar varied from 28.82 to 40.38 ms. The conservative
measured speedup is 3.03×, excluding tracking and encoding.

See the [paired results](files/v3.2-semface/RESULTS.md) and
[experiment setup](files/v3.2-semface/README.md).

## v3.3 matched motion fine-tunes

The v3.2 re-tracking results show that image-left aperture variation drops
between FLAME and the v2.8 render on three of four clean clips. Ratios to
the aligned source move from 0.75 to 0.20 on my_video, 1.03 to 0.56 on
Matric, 0.70 to 0.51 on JimRisch and 0.74 to 0.79 on JonKyl. This motivated
a separate eye trial alongside the control and mouth runs.

All three runs finished 2,000 steps from the same v2.8 initialization.
The four clean clips contribute equally to the means. The blurred repeat
is included in the worst low-yaw PSNR change relative to v2.8.

| Checkpoint | Lip correlation | Aperture MAE | Near-closed MAE | Blink F1 left / right | Worst PSNR change |
|---|---:|---:|---:|---:|---:|
| v2.8 | .8534 | .0317 | .0155 | .246 / .586 | 0 |
| v3.1 A | .8598 | .0297 | .0125 | .300 / .675 | −.104 dB |
| Control | .8470 | .0322 | .0159 | .257 / .571 | −.051 dB |
| Mouth | .8570 | .0316 | .0117 | .277 / .659 | −.061 dB |
| Eyes | .8534 | .0314 | .0172 | .248 / .623 | −.106 dB |

The mouth trial reduced near-closed error by about 26% versus the control,
mostly on JimRisch. Opening and closing velocity errors were slightly higher
than control. On JonKyl, full aperture error rose from .0600 to .0690.
On Matric, best correlation shifted from two to three frames of lag, the
edge of the lag search. On blurred JimRisch, aperture error fell from .0340
to .0282. The eyes trial still missed all image-left closures on my_video.
Keep v2.8 as the general default and the mouth checkpoint for review.

Two matched RTX 5000 runs measured the mouth model at 3.46× and 2.45×
GAGAvatar render speed. The shared GPU produced variable timings. All
models use the same student architecture and exceeded 2× in both runs.
See [per-clip scores](files/v3.3-motion/RESULTS.md) and
[15 renders](files/v3.3-motion/videos/).

## v3.4 expression conditioning

The short GPU warm-start with all three options completed three training
steps and validation. All new output projections and reference-gate
weights received nonzero updates. Before training, the combined module
produced an exact match to the base decoder in the FP32 parity check.
The updated checkpoint rendered all 321 my_video frames at 512 px with
CUDA graph replay. This render ran alongside training, so its timing
does not establish a matched speed ratio.

The high-resolution trial started on GPU 1 and is visible on port 8777.
Reference gating and regional branches are queued. See the
[experiment setup](TRAINING.md#v34-expression-conditioning) for the
fixed sampling and loss settings and the conditions for the combined run.

## v3.5 same-checkpoint branch ablation, 15 Dec 2026

The v3.4 checkpoint at step 3,000 was replayed with its trained residuals
disabled or selectively enabled. All comparisons use the same drives and
reference images. Lower mouth aperture MAE is better.

| Clip | Off | Mouth only | Eyes only | All |
|---|---:|---:|---:|---:|
| my_video2 | .01990 | .01967 | .01984 | .01961 |
| Matric | .01636 | .01645 | .01647 | .01651 |
| Jon Kyl | .06495 | .06452 | .06489 | .06464 |
| Jim Risch | .02740 | .02743 | .02760 | .02744 |
| Jim Risch blur | .02923 | .02862 | .02907 | .02847 |

On my_video2, PSNR stayed at roughly 23.495 dB for every mode, compared
with 23.672 dB for v2.8. Switching off the branches preserved most of
the aperture gain and did not recover the PSNR loss. The trained shared
decoder remained active in every ablation. The matched 3,000-step
control scored .01943 aperture MAE and 23.492 dB on my_video2, very close
to .01961 and 23.495 dB with all trained branches. Across the four
clean clips, mean aperture MAE was .03199 for the matched control and
.03205 for the trained branches. This control reproduced the observed
gain and PSNR loss on the replacement clip. The geometry
loss passed GPU training, validation and a direct image-gradient check.
The mouth-only and geometry trials are covered in TRAINING.md.

[Per-clip scores](files/v3.5-motion/scores/) and
[ablation videos](files/v3.5-motion/videos/) are available.

### Final v3.5 evaluation

Training and scoring completed at 01:22 Sri Lanka time on 15 Dec 2026.
Across the four clean clips, mouth aperture MAE was .03323 for v2.8,
.03221 for the matched control, .03215 for the mouth-only branch and
.03491 for the landmark-supervised trial. The final render of my_video2
gave .01912 for the control, .02017 for the mouth-only branch and
.02694 for the landmark-supervised trial. The geometry trial slightly
improved the mean closing error but had a longer training budget and
higher mean aperture error than the control.

The control, mouth and geometry runs lost between .178 and .211 dB
in the worst low-yaw case relative to v2.8. All passed the speed
threshold in the matched run. GAGAvatar timing varied across runs
on the shared GPU, so these ratios are specific to this benchmark.
No candidate qualified for the expanded-data run. Keep v2.8 as the
default. See [the final comparison](files/v3.5-motion/RESULTS.md).

### v3.5 saved-checkpoint follow-up

On `my_video2.mp4`, the v3.5 control checkpoints at 1,750 and 2,500
steps met the 0.10 dB budget for 0–5° yaw and increased lip aperture
error by 4.7% and 16.7% versus v2.8, respectively. The 3,000-step
checkpoint reduced lip error by 15.0% and lost 0.180 dB. The regional
scoring traced almost all of that clip's added squared error to the
mask outside the target lip and eye boxes. Across four clean clips,
changes in that region accounted for most of both the PSNR gains and
the losses. See the [checkpoint and regional results](files/v3.5-motion/RESULTS.md).

### v3.6 local lip transfer screen, 15 Dec 2026

The experiment used cached 512×512 v2.8 and v3.5 control step-3,000
renders. Driving FLAME lip landmarks positioned and rotated an elliptical
mask on each frame. A smooth transition over the outer 32% blended the
donor mouth into v2.8. The target photographs were used only for scoring.
Both arms were encoded losslessly with FFV1. All 1,521 decoded frames
per arm matched their intended pixels exactly. Baseline aperture scores
matched the previous evaluation. The MP4 previews show v2.8 on the left
and the blend on the right.

| Comparison | v2.8 aperture MAE | Blend aperture MAE | Error change | Masked PSNR change, 0–5° |
|---|---:|---:|---:|---:|
| [my_video2](files/v3.6-motion/my_video2-comparison.mp4) | .022503 | .021498 | −4.47% | +0.0002 dB |
| [Matric](files/v3.6-motion/matric_comparison-comparison.mp4) | .016382 | .016370 | −0.07% | −0.0018 dB |
| [JonKyl](files/v3.6-motion/JonKyl_0-comparison.mp4) | .063607 | .061813 | −2.82% | +0.0023 dB |
| [JimRisch](files/v3.6-motion/JimRisch_0-comparison.mp4) | .030428 | .031238 | +2.66% | −0.0063 dB |

The equal-clip mean aperture MAE fell from .033230 to .032730 (1.51%).
Mean opening, closing and near-closed errors fell 1.01%, 0.11% and 3.13%.
Mean blink F1 was .484 → .484 left and .699 → .708 right. Low-yaw eye
region MSE was identical. A whole-face tracker can shift its estimates
when the mouth changes, so the right-eye score alone cannot establish
better eye motion. The same caveat applies to interpreting the original
15% full-frame gain as transferable lip motion.

The blend passed the 0.10 dB budget and missed the 10% motion target.
Keep v2.8. The screen tested an offline composite. A learned module and
its speed remain untested. No new training was launched.

Reproduce with [screen.py](files/v3.6-motion/screen.py) in the SemFace
training environment with the GL library path used in check_intermediate.sh,
then [verify.py](files/v3.6-motion/verify.py) in lite-venv and
[report.py](files/v3.6-motion/report.py) using Python 3.

### v4.0 expanded comparison and v4.1 direct expression, 15 Dec 2026

The benchmark covers 20 clips, with 6,321 rendered frames per model.
Quality uses the aligned frame subset. The real-data fine-tuning split
excludes the 18 benchmark HDTF speakers. Exposure during synthetic
training and SemFace training is unknown. The two other clips are
my_video2 and matric_comparison. All three models use the same stored
drive, source frame and scoring targets for a clip. The v4.1 input also
includes 52 tracked expression coefficients. Right-eye F1 uses 19 paired
clips because JebHensarling had undefined F1 for both Lightweight models.

| Receiver | DISTS | LPIPS | 0–5° PSNR | Lip MAE | Blink F1 L/R | FPS | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2.8 | .13193 | .12193 | 20.800 | .04632 | .514 / .569 | 101.38 | 10.115 |
| v4.1 step 450 | .13503 | .12483 | 20.824 | .04708 | .594 / .624 | 100.77 | 10.180 |
| SemFace student_base | .12854 | .11709 | 20.071 | .05401 | .625 / .614 | 109.06 | 9.428 |

Keep v2.8 as the default. The adapter improved blink detection and
preserved the 0.10 dB budget on every clip. Lip MAE fell from .01850 to
.01662 on my_video2 but rose 1.6% across the suite. DISTS and LPIPS also
increased. These scores use lossless FFV1 exports. Earlier MP4 scores
include different compression effects.

Timing rotates all three receivers through 1,521 frames on the original
four clips at 512×512 on the Quadro RTX 5000. The largest Lightweight
stage spans the generator input through local refinement at 64×64
(3.60 ms median on v2.8), followed by motion (2.21 ms). SemFace used
5.90 ms for FLAME and splatting and 3.17 ms for refinement. Timing begins
at prepared host inputs and ends at GPU RGB. See the
[full comparison](files/semface-comparison/v41/RESULTS.md) and
[reproduction instructions](files/semface-comparison/README.md).

### v4.2 eye conditioning, geometry-guided flow and context optimization

Two 600-step trials trained only the added layers. Eye-only conditioning
selected step 450. The geometry stage started from that checkpoint and
selected step 600. Both used 36 training speakers and four internal
validation speakers. The four-clip screen used the original comparison
clips, with 1,521 frames rendered per variant at 512×512.

| Model | DISTS | LPIPS | 0–5° PSNR | Lip MAE | Blink F1 L/R |
|---|---:|---:|---:|---:|---:|
| v2.8 | .13269 | .11248 | 21.352 | .03142 | .495 / .660 |
| v4.1 | .13678 | .11582 | 21.371 | .03013 | .568 / .726 |
| Eye-only | .13543 | .11461 | 21.366 | .03139 | .558 / .667 |
| Eye-only plus flow | .13549 | .11458 | 21.371 | .03128 | .542 / .664 |
| Flow with optimized context | .13549 | .11458 | 21.371 | .03126 | .538 / .674 |
| SemFace | .12579 | .10281 | 20.594 | .03318 | .726 / .680 |

The staged approach improved left blink F1 over v2.8 but lost some
of v4.1's blink gains. Geometry changed the mean lip error by less than
1% relative to the eye-only model. On my_video2, optimized flow gave
.01963 versus .01850 for v2.8 and .00980 for SemFace. Both perceptual
metrics regressed against v2.8. The four-clip screen ended the trial
before the 20-clip expansion. Keep v2.8 as the default.

On the shared RTX 5000 the fast context option increased throughput
from 64.16 to 68.71 FPS on identical weights (+7.1%). P95 latency fell
from 25.38 to 24.88 ms. Other GPU work produced large timing tails,
especially for SemFace (46.82 ms P95 versus 9.43 ms in the v4.1 test).
An idle-GPU repeat is needed to establish relative speed. The mean
absolute RGB change was .0000147 on a 0–1 scale.
See [per-clip results and timings](files/semface-comparison/v42/RESULTS.md).

---

## 5. A deployment fault worth reporting on its own

The landmark tracker is **86% of the crop stage** -- one 114 MB ONNX transformer, 585 nodes.
Its ONNX Runtime CUDA provider requires `libcublasLt.so.13`, which **is not on the system
library path**: it ships inside the PyTorch wheel. Import torch before onnxruntime and the
GPU provider loads; import onnxruntime alone and it falls back to CPU **silently**, where the
model costs **82.8 ms instead of 4.9 -- a 17x regression whose only symptom is a slow call.**

The live server works today only because it happens to import torch first. A startup check
now raises instead of degrading. **If this triggers on the target laptop, the endpoint is
~95 ms and every performance estimate in this report is void.**

---

## 6. Negative and corrective results

Recorded because they cost GPU time and would otherwise be repeated.

1. **Distillation of the motion extractor does not pay** (section 3.1). Three runs, three
   refuted hypotheses.
2. **A region-weighted GAN fine-tune plateaued** at 2.8% improvement in 25,000 steps.
3. **CUDA graph capture does not help the landmark network.** An isolated benchmark said
   1.71x; an interleaved A/B in the real pipeline said **1.12x median, 1.02x at P95**.
4. **Per-frame perceptual metrics cannot see motion damping.** The model moves the eyes at
   0.76-0.77x and the mouth at 0.58-0.72x of the real amplitude, because L1, VGG and
   distillation are all minimised by the conditional mean. Per-frame DISTS rewards this
   hedging. A separate motion-amplitude measurement was added to catch it.
5. **An L1 on frame-to-frame differences does not cure damping** -- it is still an L1, so it
   is still minimised by the conditional mean of the difference. What charges for damping is
   a term asymmetric in magnitude.
6. **Reference-frame choice dominates eye rendering.** A frame picker that maximised eye
   openness chose the widest-eyed frame in a clip and baked a stare into all 260 rendered
   frames; eye LPIPS improved **36%** from nothing but choosing a median-openness reference.
7. **"GAGAvatar cannot run on this server" was wrong** (section 4b). Both reasons given were
   false: Python 3.11 exists here under uv, and the rasterizer was already compiled -- the
   `.so` had merely never been copied into its package directory. The real obstacle was a
   one-line device-masking detail, misdiagnosed first as bad FLAME parameters. **An
   unavailability claim is a measurement like any other and needs the same evidence**; this
   one stood in the report for several hours and would have gone into the thesis.
8. **"GAGAvatar_track is not available on this machine" was also wrong** (section 4j). The
   submodule and its assets are present; `GAGAvatarRenderer.track()`/`.build()` call it
   directly, at a one-time cost of about 60 s per image, cached afterwards. This claim was
   written into `tools/video_to_kp.py`'s own docstring and stated to the user before being
   tested -- the same lesson as item 7, recurring: state what a thing cannot do only after
   trying it.

### Two measurement lessons, each paid for three times

- **Sequential arms on a shared GPU are not comparable.** Later arms inherit warmed
  autotuning caches and see different load. One such experiment produced an impossible
  result -- a contended arm faster than an uncontended one. All comparisons are now
  interleaved in short adjacent blocks.
- **Both arms must synchronise at the same granularity.** `torch.cuda.synchronize(device)`
  is device-wide and charges the caller for every other stream's work.

---

## 7. The one claim that is not measured

**Every latency figure in this report comes from a shared Quadro workstation GPU. The RTX
2050 target has never been benchmarked.**

Scaling each stage by the resource that limits it -- launch overhead by clock (1.5x), compute
by throughput (3.1x), bandwidth by bandwidth (6.0x) -- gives a blended factor of **2.12x** and
an estimate of **~20 FPS for v1 and ~25 FPS with the scheduler, accuracy about +-20%.**

That is an extrapolation. The benchmark package is prepared and takes about ten minutes on
the laptop. Two risks are not in the model: **Windows' driver adds per-launch overhead, and
74-93% of this pipeline is per-launch overhead**, so the operating system matters more than
the GPU here; and a 30-45 W part throttles within minutes, which bites a P95 floor harder
than a median.

---

## 8. State of the work

| component | status |
|---|---|
| LiteRenderer v1 (receiver) | trained, evaluated, **complete** |
| 512 output head | trained, earns its keep only at 512 |
| Live web demo, two-pane | **working** |
| Off-thread motion extraction | **built, measured** |
| Motion scheduler | built, measured, superseded by the above |
| LiteMotion distillation | three runs, **dropped with reasons** |
| RTX 2050 benchmark | **not run -- the blocking item** |
| TensorRT | not installed; the untested lever on the dominant stage |
| 3D supervision (v2) | **built and measured** -- data engine, student, flow ground truth |
| Flow supervision from teacher geometry | **three runs; a measured frontier, sections 4h and 4i** |
| Inference pipeline, arbitrary video -> v2 student | **built, pose-verified, and scored against photographs by yaw band (sections 4j, 4s)** |
| Native 512 px v2 student | **done (13 Dec, Codex)** -- `gaga3d_v22_m512_mouth_nogan/best.pt` is the current default checkpoint, section 4o |
| Lip-sync fine-tuning (v2) | **four variants tried, none promoted** -- improves mouth MAE on 3/4 clips, worsens DISTS/LPIPS on 4/4, sections 4o-4r |

### Next, in order

1. **Benchmark the RTX 2050.** Nothing else is worth tuning until the real numbers exist.
   Call `check_landmark_device()` at startup there: a silent CPU fallback in the landmark
   session is 17x and would invalidate everything (section 5).
2. **Pick an operating point on the flow frontier (sections 4h, 4i).** Three runs now
   sit on one curve: no supervision (13.43 px flow error, +17.3% pose sensitivity),
   constant `w_flow=20` (6.17 px, +15.0%, a few percent of perceptual quality), and
   annealed 20->2 (9.06 px, +18.7%, best perceptual). Annealing was tried and does not
   escape the trade; it slides along it. For a pose-robustness claim the constant run
   is the better model. **This is a judgement, not a missing measurement.**
   *If a run is spent here,* the one worth doing is a floor at 12 rather than 2 -- the
   geometry is flat above that weight and degrades below it -- but the expected gain
   over constant 20 is small.
   *Also unresolved:* the unsupervised baseline is a drifted 60,000-step checkpoint, so
   a clean 40,000-step rerun would make the comparison exact.
   *Superseded:* the flow-refinement head (section 4f, a measured negative result) and
   the adversarial term (section 4e, never trained).
3. **Install TensorRT** and apply it to the motion extractor. It reduces lag directly, which
   is the only way the off-thread design becomes cheap rather than a trade. Needs sudo.
4. **Address motion damping** through the objective, as a controlled ablation.
5. **Record a clip that is frontal *and* fast-moving.** Section 4.3 now has a high-rotation
   clip and a static one, but nothing isolates fast motion inside the model's pose range,
   which is where staleness should cost the most.
6. **Score the v2 inference pipeline (section 4j) against photographs -- partially done
   (section 4s).** DISTS/LPIPS per yaw band on `matric_comparison.mp4` now exists:
   v2 degrades +72% DISTS/LPIPS outside 17 deg against real photographs, versus v1's
   +174%/+220% -- roughly 2-3x better, not the "order of magnitude" the teacher's-renders
   figure in section 4d suggested. **Not yet done:** a matched protocol (same reference-
   frame criterion, same alignment crop) and a second identity -- one clip, one subject,
   is not a general figure.
7. **Free disk space.** 7.1 GB free of 469 GB (99% full) as of 13 Dec 22:00 -- this blocks
   any new checkpoint-producing run. `gaga3d_v23_probe/` (2.8 GB, section 4p) is superseded
   by its own conclusion and the clearest candidate; ask the user before deleting it.

**Still unexplained after five runs:** the validation yaw spread widens over training --
21% early to 29% late in the flow run, and the same pattern with the GAN, without it, and
with the flow-refinement head. Four architectures, one pathology. It survived the fix that
was most likely to cure it (correct correspondence), so a bad warp is not the cause.
Mean spread is 26.0% with a per-validation standard deviation of 5.6% over 20 points, so
the trend is about 2.5 sigma: real, but smaller than it looks on any single reading.

**Done since this list was written:** CUDA graph replay on the renderer (section 4.4), which
was item 3 -- 2.82x on the median and 3.01x at P95 with bit-identical output -- the fp16
renderer switch it exposed (section 4.5), the 3D-supervised student (section 4d), which cut
pose sensitivity from +173.9% to +17.3% DISTS outside HDTF's yaw range at 5.8x GAGAvatar's
frame rate, the diagnosis that redirected item 2 (section 4e), flow supervision from the
teacher's geometry and its annealed variant (sections 4g-4i), an inference pipeline
driving the student from an arbitrary video -- including the real person in it, via a
corrected claim about GAGAvatar_track's availability (section 4j) -- and, assembled from
that pipeline's own logs with no new run, the strict v1-vs-v2 pose comparison against real
photographs that section 4d's headline had flagged as still missing (section 4s).

**Tooling:** `tools/watch_run.py` watches a run unattended, flags plateau, a widening yaw
spread, an inert adversarial term and GPU contention, then scores `best.pt` and diffs it
against a named baseline when the run ends. It writes `STATUS.md` into the run directory,
so a run no longer has to be checked by hand.

## Wide-yaw benchmark and sparse Gaussian pilot

The side-view benchmark scores 137 real frames with absolute yaw of at
least 17° across Matric and my_video2. Of those, 94 reach 30° and the
maximum tracked turn is about 37°. The same reference and drive feed each
receiver. Signed yaw bands and matched soft masks are used throughout.
The separate ±90° sweeps are visual stress tests with synthetic pose.

| Model | Matric DISTS / LPIPS | my_video2 DISTS / LPIPS |
|---|---:|---:|
| Lightweight v2.8 | .18596 / .20867 | .16922 / .14901 |
| v4.3 personalized basis | .18831 / .21037 | .17014 / .15070 |
| Full GAGAvatar | .17057 / .20317 | .15529 / .13303 |
| SemFace | .18025 / .20637 | .16604 / .13497 |
| Sparse 50k with SemFace refiner | .18015 / .20606 | .16403 / .13512 |

Full GAGAvatar leads both metrics on both clips. Pruning stays close to
full-density SemFace while removing 39–41% of its visible and retained
splats. The personalized basis pilot selected step 300, at validation
loss .14662 versus .15135 before training, and increased both held-out
side-view perceptual errors. Keep v2.8 as the main Lightweight checkpoint.

In both sweeps, v2.8 drifts toward a frontal-looking output at ±90°.
The Gaussian variants maintain side silhouettes, with visible softening
and smearing at the ears, hair and neck. Pruning operates on GAGAvatar's
existing geometry. It provides a budget baseline for a later full-head
model. Ear identity, UV completion and multi-view registration remain
open. The sweep cannot verify actual anatomy that the reference never saw.

[Benchmark documentation and rerun](files/profile-benchmark/README.md) ·
[Per-direction metrics](files/profile-benchmark/RESULTS.md) ·
[Matric sweep](files/profile-benchmark/matric_comparison/sweep.png) ·
[my_video2 sweep](files/profile-benchmark/my_video2/sweep.png)

## Multi-view benchmark on real camera views (Ava-256), 16 Dec 2026

Ava-256 (Meta, CC BY-NC 4.0, evaluation only, not redistributed) films each frame
from many synchronised cameras. Every receiver gets the same frontal reference and
the motion tracked on the frontal camera; for a side camera the tracked head
rotation is pre-multiplied by that camera's rotation, measured in the head frame
from the dataset's calibration and head pose. The render is scored against the
real frame that camera recorded at the same instant, so every yaw band has a true
photographic target. Two people, 40 frames from spoken sentences each, 14 and 18
cameras from -100 to +89 degrees, 1,280 scored frames. Real frames are mapped into
the render frame by a scale and translation fitted on head silhouettes above the
chin line (IoU 0.82-0.93); the fit uses GAGAvatar's silhouette, which can only
favour GAGAvatar. Masked to hair, skin, lips and teeth above the chin line.

| abs yaw | n | GAGAvatar | v2.8 | SemFace | Sparse 50k |
|---|---:|---:|---:|---:|---:|
| 0-10 | 200 | .1481 / .2004 | .1931 / .2418 | .1490 / .2024 | .1556 / .2050 |
| 10-25 | 160 | .1678 / .2347 | .2126 / .2935 | .1718 / .2405 | .1743 / .2394 |
| 25-40 | 160 | .1844 / .2613 | .2374 / .3280 | .1868 / .2559 | .1906 / .2595 |
| 40-55 | 200 | .2243 / .3412 | .2663 / .4078 | .2210 / .3377 | .2216 / .3426 |
| 55-70 | 160 | .2462 / .3736 | .2909 / .4945 | .2411 / .3608 | .2403 / .3705 |
| 70-95 | 360 | .2608 / .4113 | .3104 / .5346 | .2551 / .3885 | .2592 / .3991 |

DISTS / LPIPS, lower is better. v2.8 is worst in every band: about 30% higher
DISTS than GAGAvatar frontally and 19% higher at 70-95 degrees, with LPIPS 21-30%
higher. The frontal gap is new: on HDTF and phone clips v2.8 was close to SemFace
(section v4.0); this studio data, with close crops and unseen identities, exposes a
larger distillation gap. SemFace matches GAGAvatar frontally and is slightly better
past 40 degrees, the band where both keep the true 3D geometry. Two identities
only: treat these as a pilot, not a general figure. Code, renders and the visual
sheet: `files/multiview-bench/` (prepare.py, render.py, score.py, run.sh,
scores.json, sheet.jpg).

### v5.0: training the 2D student on 45-90 degree teacher renders, 16 Dec 2026

One change against v2.8: 150 extra teacher renders per identity at 45-90 degrees
(`tools/gaga_data.py --yaw-bands 45:65,65:90`, on the home disk), mixed with the
original 0-45 set; v2.8 warm start and settings, 6,000 steps, validation on 320
fixed frames across all holdout identities (`--val-frames`, new). Run:
`~/lite_runs/gaga3d_v50_wideyaw`, script `files/v5.0-wideyaw/run.sh`.

Against the teacher's renders (eval3d, 512 px): 0-45 degrees got worse in every
band, DISTS +4.2 to +4.8% and LPIPS +3.0 to +5.3%; 45-60 DISTS +0.6% / LPIPS -15.9%;
60-90 DISTS -15.9% / LPIPS -53.1%. Validation flow error rose from about 6 to 9 px.

Against real Ava-256 camera frames (table above, same protocol), v5.0 vs v2.8:
LPIPS -7.3% / -8.3% at 55-70 / 70-95 degrees and -1.3 to -1.6% at 25-55, but DISTS
+0.0 to +4.2% in every band and LPIPS unchanged frontally. Most of the teacher-render
gain at wide yaw does not transfer to real frames, and v5.0 stays 17-23% behind
GAGAvatar on DISTS in every band. Not promoted; v2.8 remains the default. Reading:
the 2D warp trades frontal quality for wide-yaw quality at fixed capacity, and its
real-frame ceiling sits well below the 3D receivers.

## v6.0 full-splat refiner baseline on Ava-256 (16 Dec 2026)

SemFace's refiner training script, run unchanged via `tools/train_splat_refiner.py --sparse-budget 0`,
20k steps, batch 8, seed 0 (`files/v6.0-splat-refiner/`). Teacher-val (EMA): seen 29.39 dB, unseen 27.09 dB.
Scored with `files/v6.0-splat-refiner/score_arm.sh full` (DISTS / LPIPS, lower is better):

| \|yaw\| | GAGAvatar | SemFace | ours_full | sparse (SemFace refiner) |
|---|---|---|---|---|
| 0-10  | .1481/.2004 | .1490/.2024 | .1688/.2215 | .1556/.2050 |
| 10-25 | .1678/.2347 | .1718/.2405 | .1820/.2566 | .1743/.2394 |
| 25-40 | .1844/.2613 | .1868/.2559 | .2001/.2762 | .1906/.2595 |
| 40-55 | .2243/.3412 | .2210/.3377 | .2254/.3642 | .2216/.3426 |
| 55-70 | .2462/.3736 | .2411/.3608 | .2476/.3972 | .2403/.3705 |
| 70-95 | .2608/.4113 | .2551/.3885 | .2706/.4473 | .2592/.3991 |

Not a faithful copy of SemFace: the script's default preset is `base` (1.52 M params, 4 levels), but
SemFace's shipped `student_base.pt` is preset `base5` (3.10 M, 5 levels; STATUS.md's "1.5 M" is out of date)
and was trained on different identities for longer. ours_full is 4-13% worse DISTS than SemFace.
The full-vs-sparse pair (both `base`) is still a controlled comparison.

Bug found and fixed on the way: the sparse arm cached sparse avatars by `id(avatar)`, but SemFace's
AvatarBank returns a fresh Avatar per call, so the cache leaked GPU memory (OOM at step ~140) and could
have paired one person's sparse input with another's target. Now only the pruning index is cached, per
bank entry, on the CPU (`files/v6.0-splat-refiner/train_splat_refiner.py.idcache_bug` is the old copy).
The sparse arm was restarted at 11:46 with that fix and the replay buffer on CPU.

## Multi-view benchmark, proper test set: 12 Ava-256 people (16 Dec 2026)

Test people: `~/ava256/test_ids.txt` (the original 2 + 10 drawn with numpy default_rng(0) from the
people not downloaded for training; Ava-256's datasheet recommends withholding 12 for avatar driving).
New people fetched with `~/ava256/slim_fetch.py` (only the tested frames; verified byte-identical
to the full download on AAN112). 6,505 of 6,840 frames scored (rest: silhouette IoU < 0.6).
`files/multiview-bench/add_people.sh`; scores in `files/multiview-bench/scores.json`.

DISTS vs GAGAvatar, % change [95% CI, bootstrap over the 12 people, paired frames]; negative = better:

| \|yaw\| | v2.8 student | ours_full (v6.0, 1.5 M) | SemFace (3.1 M) | sparse 50k + SemFace refiner |
|---|---|---|---|---|
| 0-10  | +25.7 [+18.9,+33.0] | +8.6 [+4.7,+13.0] | +0.8 [-1.1,+2.9] | +2.8 [+0.7,+5.2] |
| 10-25 | +24.4 [+16.4,+35.0] | +6.8 [+3.9,+10.8] | +1.3 [-0.0,+3.0] | +3.0 [+1.5,+5.1] |
| 25-40 | +28.1 [+24.6,+32.2] | +7.6 [+4.9,+10.5] | +1.8 [+0.3,+3.6] | +3.3 [+1.3,+5.6] |
| 40-55 | +23.5 [+19.1,+28.4] | +5.5 [+1.1,+10.9] | +1.5 [-1.0,+4.3] | +2.3 [-0.4,+5.2] |
| 55-70 | +22.8 [+16.5,+28.9] | +7.7 [+2.6,+12.0] | +3.2 [-0.5,+6.1] | +3.3 [-0.4,+6.7] |
| 70-95 | +18.8 [+14.7,+23.1] | +8.6 [+3.4,+14.1] | +2.4 [-1.8,+6.6] | +3.1 [-0.5,+6.9] |

**Correction:** on the first 2 people SemFace looked slightly better than GAGAvatar past 40 degrees.
On 12 people it is not: it is 1-3% worse in every band, and no band shows it better (all CIs
include or exceed 0). Nothing yet beats GAGAvatar on real frames at any angle. (lite_v50 was rendered
for the original 2 people only, so it has no CI in `scores.json`; ignore that column.)

**v6.0 sparse arm (16 Dec, 12 people):** ours_sparse50k (our 1.5 M refiner trained on the 50k
sparse splat against the full-splat teacher) scores the same as ours_full within the CI in every band
(+7.0 to +8.9% DISTS vs GAGAvatar, against +5.5 to +8.6%). Training on the sparse splat removes the
pruning penalty for our refiner; the remaining gap is the refiner itself (1.5 M vs SemFace's 3.1 M),
which v6.1 (preset base5) tests.

## v6.1: the same two arms at SemFace's refiner size (preset base5, 3.10 M), 12 people (17 Dec 2026)

`files/v6.0-splat-refiner/rest_v61.sh`. Teacher-val (EMA): full_b5 seen 31.53 / unseen 28.71 dB
(v6.0: 29.39 / 27.09); sparse50k_b5 30.87 / 27.22 dB. DISTS vs GAGAvatar, % [95% CI over 12 people]:

| \|yaw\| | ours_full_b5 | ours_sparse50k_b5 | SemFace | sparse + SemFace refiner |
|---|---|---|---|---|
| 0-10  | +4.7 [+1.7,+8.1] | +6.4 [+3.7,+9.5] | +0.8 [-1.1,+2.9] | +2.8 [+0.7,+5.2] |
| 10-25 | +4.9 [+2.6,+8.1] | +6.7 [+4.5,+9.9] | +1.3 [-0.0,+3.0] | +3.0 [+1.5,+5.1] |
| 25-40 | +5.6 [+3.0,+8.4] | +6.8 [+4.2,+9.5] | +1.8 [+0.3,+3.6] | +3.3 [+1.3,+5.6] |
| 40-55 | +4.3 [+0.2,+8.9] | +4.7 [+1.5,+8.4] | +1.5 [-1.0,+4.3] | +2.3 [-0.4,+5.2] |
| 55-70 | +7.5 [+2.5,+11.6] | +7.2 [+3.1,+11.1] | +3.2 [-0.5,+6.1] | +3.3 [-0.4,+6.7] |
| 70-95 | +7.8 [+2.7,+13.1] | +6.9 [+2.3,+12.3] | +2.4 [-1.8,+6.6] | +3.1 [-0.5,+6.9] |

The bigger refiner helps (full: about 2 points better than v6.0 frontally) but still trails SemFace's
own 3.1 M refiner by about 3-5 points. Same size, same recipe, so the rest is SemFace's training run:
different identities (FFHQ + HDTF, 36 avatars) and longer training. Also: a much higher teacher-val
PSNR (31.5 vs SemFace's reported 29.7 seen) did NOT give better real-frame scores, so teacher PSNR is
not a proxy for the benchmark. Conclusion: re-training a copy-only refiner does not beat SemFace's;
the strongest available starting point is SemFace's own refiner on the sparse splat (+2.3 to +3.3%).

## Receiver speed: GAGAvatar vs SemFace vs the sparse splat (17 Dec 2026)

`files/speed-benchmark/time_arms.py`, Quadro RTX 6000 (GPU 0, idle at start and end), fp16,
512 px, AAN112's drive, 300 frames per arm after 30 warm-up, arms interleaved and rotated every
frame, sync around each stage. Receiver only (sender tracking excluded). Full splat 123,022
Gaussians, sparse 50,000. Quality column = DISTS vs GAGAvatar on the 12-person benchmark.

| arm | splat ms | refiner ms | total median | P95 | speed-up (P95) | DISTS vs GAGAvatar |
|---|---|---|---|---|---|---|
| GAGAvatar | 5.85 | 22.88 | 28.73 | 30.77 | 1.00x | - |
| SemFace (full splat + base5) | 6.26 | 3.48 | 9.73 | 10.27 | 3.00x | +0.8 to +3.2% |
| sparse 50k + SemFace refiner | 4.73 | 3.40 | 8.15 | 8.83 | 3.49x | +2.3 to +3.3% |
| sparse 50k + our v6.1 refiner | 4.66 | 3.37 | 8.04 | 8.67 | 3.55x | +4.7 to +7.2% |
| full splat, no refiner | 6.01 | 0 | 6.01 | 6.35 | 4.85x | not measured |
| sparse splat, no refiner | 4.55 | 0 | 4.55 | 4.98 | 6.18x | not measured |

2x is already exceeded by every refined arm. The sparse splat saves about 1.5 ms of splat time
(+0.5x). Without a refiner the ceiling is about 5-6x, but the raw splat's quality is untested.
Not yet measured on the RTX 2050, where the teacher refiner is a larger share (78 of ~93 ms,
SemFace STATUS.md), so speed-ups there should be larger.

## View refresh, best-case (oracle) test, 12 people (17 Dec 2026)

**Question:** if the receiver gets ONE real photo of a side view, rebuilds the
avatar from it, and renders that view, how much better is it than GAGAvatar
built from the frontal photo?

**Setup** (`files/multiview-bench/refresh_oracle.py`, `refresh_then_score.sh`,
`scores_refresh.json`): for each person and each side camera with |yaw| >= 25,
the avatar is rebuilt from that camera's neutral frame (`meta['ref_frame']`,
a different moment from the 40 test frames, same session and lighting).
Two arms: `refresh_gaga` (full GAGAvatar) and `refresh_sparse` (50k sparse
splat + SemFace's `student_base` refiner, the light receiver). 114 cameras,
113 rendered; 1 tracking failure (UIQ957 cam 401046, yaw +86, no face found).
AAN112 has 6 refreshed cameras, the others 9-10. Refresh renders get their own
silhouette/landmark alignment (`refresh_lm.npy`), as every other model does.

DISTS % vs GAGAvatar (frontal reference), 95% CI over 12 people; LPIPS % from
the band means (score.py bootstraps DISTS only):

| yaw | refresh_gaga DISTS | refresh_sparse DISTS | refresh_gaga LPIPS | refresh_sparse LPIPS |
|---|---|---|---|---|
| 25-40 | **-6.8** [-11.7, -1.2] | -4.7 [-9.3, +0.4] (not shown) | +1.1 | +2.1 |
| 40-55 | **-13.6** [-20.2, -7.5] | **-10.4** [-15.7, -5.2] | -2.2 | -1.5 |
| 55-70 | **-13.2** [-23.7, -1.4] | **-11.0** [-20.2, -0.1] | -1.7 | -2.2 |
| 70-95 | **-18.5** [-27.7, -6.9] | **-14.7** [-23.3, -2.4] | -12.3 | -12.4 |

**Reading:**
- First result in this project that beats GAGAvatar on real frames with a CI
  that excludes 0: both arms, DISTS, 40-95 degrees. The light receiver keeps
  most of the gain (-11 to -15% vs -13 to -19%).
- LPIPS agrees clearly only at 70-95 (-12%); at 25-70 it is within about 2%.
- **Below the bar set before the run** (20-30% DISTS at 55-95): measured 11-19%.
- **This is an upper bound.** The refresh photo comes from the exact test
  camera, in the same session and lighting. A real call gets a photo near the
  needed angle, not at it, and only a few of them. Next question: how fast the
  gain decays as the refresh angle moves away from the viewing angle.

## View refresh: how fast the gain fades with angle, 12 people (17 Dec 2026)

`files/multiview-bench/refresh_fade.py` (+ `refresh_fade_report.py`, output
`refresh_fade_report.txt/.json`): the avatar rebuilt from side camera R's neutral
photo is rendered at every other camera C 5-50 degrees away (|yaw_C| >= 10), 20 of
the 40 frames, scored with the refresh renders' own alignment, paired per frame with
GAGAvatar (frontal photo) at C. 526 pairs; 44 had no frame passing IoU 0.6 (mostly
profiles). Angle = angle between the two cameras' view directions (yaw and pitch).

DISTS % vs GAGAvatar [95% CI over people], viewing |yaw| 40-95, light receiver =
50k sparse splat + SemFace's refiner:

| refresh-to-view angle | GAGAvatar + refresh | light + refresh | LPIPS (both) |
|---|---|---|---|
| 0 (oracle) | -15.6 [-23.9, -6.8] | -12.4 [-19.7, -4.2] | -4 |
| 5-15 | -12.7 [-22.6, -1.1] | -9.3 [-17.8, +1.7] | 0 |
| 15-25 | -12.3 [-18.7, -4.3] | -9.9 [-15.3, -2.8] | -3 |
| 25-35 | -9.7 [-14.2, -4.4] | -6.4 [-10.6, -1.4] | -3 |
| 35-50 | -7.5 [-12.2, -1.7] | -4.1 [-8.4, +1.4] (not shown) | -5 to -6 |

At viewing |yaw| 10-40 a refresh from another side camera does NOT help: the frontal
photo is already close (15-25 deg away: -1.1 / +1.4, not shown; 35-50: +10 / +17, worse).

**Reading:** the gain fades slowly for side views. One refresh photo still gives about
-10% DISTS (light receiver) up to 25 degrees away and about -6% up to 35. So one
refresh per side at roughly 55-60 degrees covers 40-90 degrees: about two photos per
call. Decision: go ahead with step 2 (the closed-loop refresh), keeping the frontal
avatar for |yaw| < 40 and switching to (or fusing) the nearest refresh beyond that.
LPIPS gains are small (-3 to -6%) except at the oracle; DISTS carries the result.

## View refresh: rate-quality from the scored frames (17 Dec 2026)

`files/multiview-bench/refresh_policy.py` (no new rendering; `refresh_policy.json`).
A call sends k refresh photos at fixed angles (nearest camera with a refresh, within 15
degrees); each view uses the avatar whose photo is nearest in angle (frontal or refresh).
Light receiver = 50k sparse splat + SemFace's refiner. 2,777 paired frames (even frames),
12 people. DISTS % vs GAGAvatar (frontal photo) [95% CI over people], then LPIPS %:

| refreshes | 10-40 | 40-55 | 55-70 | 70-95 | 40-95 |
|---|---|---|---|---|---|
| 0 | +3.5 [+1.8, +5.4] / +0.7 | +3.1 [+0.2, +5.8] / +1.1 | +4.1 [-0.3, +7.5] / +1.1 | +5.7 [+1.7, +8.8] / +2.5 | +4.5 [+1.2, +7.1] / +1.7 |
| 1 (+55) | +3.1 / +1.8 | -1.0 / +1.2 | -3.0 / +1.2 | -5.7 [-8.7, -1.6] / -8.1 | -3.5 [-6.3, -0.1] / -2.8 |
| **2 (+-55)** | +3.9 / +3.4 | **-7.8** [-13.6, -1.8] / +1.6 | **-9.5** [-17.1, -0.7] / -0.5 | **-14.5** [-17.9, -9.6] / -10.0 | **-11.1** [-16.2, -5.1] / -3.9 |
| 4 (+-45, +-75) | +3.0 / +3.5 | -11.1 / -0.5 | -10.5 / -1.2 | -15.4 / -11.8 | -12.8 [-19.4, -5.1] / -5.6 |
| 6 | +2.0 / +5.2 | -9.3 / +2.8 | -10.2 / +1.2 | -13.4 / -7.9 | -11.3 [-18.7, -2.2] / -2.2 |

- **Two refresh photos turn the light receiver from 4.5% worse than GAGAvatar at 40-95
  degrees into 11% better (DISTS, CI excludes 0).** LPIPS: -3.9% (-10% at 70-95).
- Returns diminish after 2; 6 is no better than 4 (nearest-angle switching then uses
  30-37 degree refreshes for 10-40 degree views, which hurts: a refresh should only be
  used beyond ~40 degrees).
- Cost: a 512 px head crop at JPEG q85 is 23 KB median (p90 31 KB, 96 side views).
  Two refreshes = ~46 KB once per call, about 8 s of the ~224 B/frame motion stream.
- Still open: 10-40 degrees stays +3% worse (refresh does not help there; step 3,
  real-frame fine-tuning, targets it), and switching avatars between frames may pop
  (step 2 fusion / temporal check).

## View refresh by FUSION: one avatar, 2 refresh photos, 12 people (17 Dec 2026)

`files/multiview-bench/fused_render.py` (+ `fused_then_score.sh`, `scores_fused.json`,
`fused_sparse_log.json`). One avatar per call: the frontal photo's avatar plus refresh photos
from the cameras nearest -55 and +55 degrees (neutral frame). Per viewing angle, source weights
w = softmax(-(angle - bias_front)/tau), tau 5, front bias 20 (set a priori from the fade table,
which is on the test people: to be re-checked on training people). Anchored Gaussians: weighted
mean over sources; static Gaussians: union, opacity x w, top 45k by weighted opacity -> the same
50k budget as the light receiver. Shape, camera and FLAME from the frontal avatar, so the
framing is unchanged and **scoring uses the benchmark's normal alignment, fitted on GAGAvatar**
(not the refresh arms' own fit). Refiner: SemFace's `student_base` (not retrained).

| yaw | fused_sparse DISTS vs GAGAvatar [95% CI] | LPIPS vs GAGAvatar | light receiver, no refresh (`sparse`) |
|---|---|---|---|
| 0-10 | +3.3 [+1.0, +6.0] | 0.0% | +2.8 |
| 10-25 | +3.3 [+1.8, +5.4] | +0.3% | +3.0 |
| 25-40 | **+6.7 [+2.7, +11.1]** (worse) | +2.0% | +3.3 |
| 40-55 | **-9.8 [-14.4, -4.8]** | -7.8% | +2.3 |
| 55-70 | **-16.9 [-22.2, -11.2]** | -14.3% | +3.3 |
| 70-95 | **-17.7 [-20.3, -14.0]** | -18.5% | +3.1 |

- **The light receiver now beats GAGAvatar at 40-95 degrees on both DISTS and LPIPS, CIs
  excluding 0**, at the same 50k Gaussian budget, for ~46 KB of refresh photos per call.
  Better than switching avatars (policy table: -7.8/-9.5/-14.5 DISTS, LPIPS +1.6/-0.5/-10).
- **Regression at 25-40 (+6.7 vs +3.3 without refresh):** the blend zone. Visible as a dark
  smear on the cheek when two sources mix (AAN112, -29 degrees, weights 0.72/0.28). To fix:
  tune the transition on TRAINING people, and/or train the refiner on fused features.
- 0-25 should equal `sparse` (weights are pure frontal there); they differ by 0.77/255 mean
  per pixel (forehead-smoothing state and top-k tie order), i.e. ~0.5% DISTS: the noise floor
  of this comparison.
- Not yet checked: temporal popping across the transition, and fused render speed (fusion is
  per view change, top-k over ~230k).

## Real-frame fine-tune of the light refiner (r1), 12 test people (17 Dec 2026)

`tools/prep_realft.py` + `tools/train_realft.py`, run `~/lite_runs/realft/r1/best.pt`. Init: SemFace's
`student_base` (base5, 3.1 M). 12 TRAINING people (none in `test_ids.txt`), 80 speech frames x ~14
cameras, ~12.7k pairs. Loss: LPIPS-VGG + L1 vs the real crop (ECC-accepted alignments only) + 0.5 x
teacher (GAGAvatar render). 12k steps, batch 4, lr 1e-4 cosine, 89.8 min. Scored by the standard
benchmark (`scores_realft.json`, `realft_score.log`): 6505 of 6840 frames.

**Validation said -12.7% DISTS / -11.8% LPIPS vs GAGAvatar (held-out training people AJR151, BLY735).
The test set says about 0% DISTS / -2% LPIPS. The validation figure did NOT transfer; do not quote it.**

% vs GAGAvatar [95% CI over 12 people], DISTS / LPIPS:

| yaw | `sparse` (before) | `ours_realft` (no refresh) | `fused_sparse` (2 refreshes) | `fused_realft` (2 refreshes) |
|---|---|---|---|---|
| 0-10 | +2.8 [+0.7,+5.2] / +0.4 | +2.7 [-0.4,+5.9] / **-1.6 [-2.6,-0.2]** | +3.3 / 0.0 | +3.9 [+0.6,+7.4] / -1.6 [-2.8,0.0] |
| 10-25 | +3.0 [+1.4,+5.0] / +0.7 | +1.3 [-1.6,+4.0] / **-1.8 [-3.5,-0.4]** | +3.3 / +0.3 | +2.0 [-1.0,+4.9] / -1.6 [-3.2,-0.1] |
| 25-40 | +3.3 [+1.1,+5.6] / +0.3 | +0.3 [-1.9,+2.5] / **-2.5 [-4.0,-1.0]** | +6.7 [+2.7,+11.1] / +2.0 | +2.8 [-0.1,+5.8] / -2.1 [-4.1,-0.1] |
| 40-55 | +2.3 [-0.5,+5.3] / +0.3 | -0.8 [-3.0,+1.2] / **-1.2 [-2.3,0.0]** | -9.8 / -7.8 | **-10.7 [-16.9,-4.5] / -7.4 [-12.3,-2.9]** |
| 55-70 | +3.3 [-0.5,+6.6] / +0.5 | -0.6 [-3.7,+2.9] / **-1.9 [-3.5,-0.3]** | -16.9 / -14.3 | **-16.7 [-23.6,-8.5] / -14.4 [-19.5,-9.4]** |
| 70-95 | +3.1 [-0.6,+6.7] / -0.6 | -0.9 [-2.9,+1.7] / -2.6 [-5.9,+0.1] | -17.7 / -18.5 | **-18.6 [-21.5,-15.0] / -17.0 [-22.0,-11.3]** |

- **Without refresh:** real-frame fine-tuning moves the light receiver from about 3% worse DISTS to
  level with GAGAvatar (CI crosses 0 in every band: parity, not "better"). LPIPS is slightly
  better, -1.2 to -2.6%, with the CI excluding 0 in 5 of 6 bands. A small, real gain.
- **With refresh:** about the same as before at 40-95 (the refresh dominates). The 25-40 blend
  zone regression shrinks from +6.7 [+2.7,+11.1] to +2.8 [-0.1,+5.8] DISTS, and LPIPS there turns
  slightly better (-2.1).
- **Why validation was optimistic (hypotheses, untested):** (1) validation scored only ECC-aligned
  pairs, while the benchmark uses silhouette alignment only, so finer detail gains are partly
  lost to misalignment at test time; (2) validation used GAGAvatar renders saved as JPEG q95,
  which slightly flatters the student; (3) the 2 validation people are from the training
  capture pool and may share lighting setups with the training people more than the test people do.
- Still to check: whether the gain carries over outside Ava-256 (studio colour/lighting bias).

### Re-score with close (ECC) alignment: hypothesis (1) mostly refuted (17 Dec 2026)

`score.py --ecc --arms ...` (new options; ECC refinement copied from `prep_realft.py`, fitted to
GAGAvatar's render). `scores_realft_ecc.json`, `realft_ecc_score.log`. ECC accepted 2320 of 6505
frames (706/554/391/214/211/244 per band, so mostly frontal).

% vs GAGAvatar [95% CI over 12 people], DISTS / LPIPS:

| yaw | all frames: `sparse` | all frames: `ours_realft` | ECC-accepted only: `sparse` | ECC-accepted only: `ours_realft` |
|---|---|---|---|---|
| 0-10 | +3.4 / +2.5 | +1.4 [-2.0,+4.6] / -2.4 [-4.9,+0.3] | +5.9 / +8.4 | +1.0 [-4.0,+5.7] / -3.7 [-9.1,+2.6] |
| 10-25 | +3.0 / +2.2 | -0.2 [-4.1,+3.7] / **-2.4 [-5.0,-0.4]** | +4.7 / +6.7 | -2.2 [-7.4,+4.1] / -4.4 [-10.0,+0.8] |
| 25-40 | +3.1 / +1.4 | -0.7 [-2.7,+1.4] / **-3.0 [-4.6,-1.4]** | +5.2 / +6.0 | -1.5 [-5.0,+1.2] / **-4.1 [-7.3,-0.9]** |
| 40-55 | +2.4 / +1.0 | -1.1 [-3.3,+1.0] / **-1.3 [-2.4,0.0]** | +7.1 / +12.0 | -3.0 [-10.4,0.0] / **-3.7 [-5.5,-2.7]** |
| 55-70 | +2.5 / +1.4 | -1.5 [-4.8,+2.2] / **-2.0 [-3.5,-0.5]** | +5.7 / +12.5 | **-5.4 [-7.7,-2.9]** / -2.2 [-4.9,+2.6] |
| 70-95 | +3.0 / -0.2 | -1.1 [-3.0,+1.4] / **-2.8 [-6.1,-0.2]** | +9.4 / +11.7 | -0.8 [-4.3,+1.1] / **-1.7 [-2.7,-1.1]** |

- **Close alignment does not bring back the validation's -13%.** Against GAGAvatar the fine-tuned
  light receiver stays at DISTS parity (CI crosses 0 in 5 of 6 bands even on accepted frames)
  and LPIPS -1 to -4%.
- **It does show the fine-tune's gain over its starting point is larger than the standard score
  suggests:** on accepted frames, `sparse` -> `ours_realft` moves 5-10 points DISTS and 6-14 LPIPS;
  on the standard score it moves about 3-4 points DISTS and 2-4 LPIPS.
- Fused arms on accepted frames (not tabled) read -25 to -33% DISTS at 40-95; that subset is small
  (211-244 frames per band) and selected by how well GAGAvatar's render matched, so do not quote it.
- **So the validation-to-test gap is mainly the PEOPLE, not the alignment:** the 2 validation people
  already started at +8.7% (vs about +3% on the test people) and the fine-tune mostly closed a gap
  specific to them. Remaining suspects: only 12 training people (generalisation), validation
  people sharing capture conditions with the training people, the JPEG GAGAvatar reference in validation.

## Real-frame fine-tune with 31 training people (r2): no gain over 12 (18 Dec 2026)

+19 TRAINING people (`~/ava256/train_ids.txt`, 256_ids.csv rows 16+ in file order skipping test
people; CPA784 skipped, no speech frames), fetched slim (`slim_fetch.py --frames 80`, 21-59 MB each)
and prepped by `prep_realft.py`. Same recipe and settings as r1 (one variable: people 12 -> 31).
`~/lite_runs/realft/r2/best.pt`, 33 min. Validation (AJR151, BLY735): -16.0% DISTS / -16.5% LPIPS
vs GAGAvatar (r1: -12.7 / -11.8). Scored by the standard benchmark: `scores_realft2.json`.
SemFace numbers joined from `scores_realft.json` (same frames; GAGAvatar scores identical, diff 0.0).

% [95% CI over 12 test people], DISTS / LPIPS:

| yaw | r2 vs r1 | `ours_realft2` vs GAGAvatar | `fused_realft2` vs GAGAvatar | `ours_realft2` vs SemFace | `fused_realft2` vs SemFace |
|---|---|---|---|---|---|
| 0-10 | +0.3 [-1.3,+1.9] / +0.1 | +3.0 [-1.0,+7.1] / -1.6 [-3.2,+0.1] | +3.5 / -1.7 | +2.3 [-1.1,+5.4] / **-2.2 [-3.7,-0.7]** | +2.7 / **-2.3** |
| 10-25 | +1.0 [0.0,+2.2] / +0.5 | +2.3 [-1.1,+5.8] / **-1.4 [-2.8,-0.2]** | +2.8 / -1.3 | +1.0 / **-2.3 [-4.3,-0.7]** | +1.5 / **-2.3** |
| 25-40 | +0.5 / +0.4 | +0.7 / **-2.1 [-4.1,-0.2]** | +2.8 [-0.9,+6.5] / -1.6 | -1.0 / -1.7 [-3.4,0.0] | +1.0 / -1.2 |
| 40-55 | +0.9 / +0.5 | +0.1 / -0.7 | **-9.6 [-15.6,-3.7] / -7.6 [-12.5,-3.1]** | -1.4 / +0.1 | **-11.0 [-17.8,-4.6] / -6.8** |
| 55-70 | +0.6 / +0.3 | 0.0 / **-1.7 [-3.3,-0.4]** | **-15.2 [-22.7,-5.8] / -13.9** | -3.1 [-6.8,+0.6] / -0.9 | **-17.7 [-26.1,-8.9] / -13.3** |
| 70-95 | -0.4 / -1.0 | -1.3 / **-3.6 [-6.6,-0.9]** | **-18.2 [-21.5,-14.2] / -17.1** | -3.6 [-7.2,+0.2] / -1.6 | **-20.1 [-25.1,-14.8] / -15.4** |

- **2.6x the training people changed nothing on the test set** (r2 vs r1 within about 1% in every
  band; 10-25 DISTS +1.0 [0.0,+2.2] is borderline worse). Validation improved again (-12.7 -> -16.0)
  and again did not transfer: **the held-out-training-people validation does not predict the test
  set; stop using it to pick models.**
- So the front-view DISTS gap is **not data-limited** at this recipe. Without refresh the light
  receiver sits at DISTS parity with GAGAvatar and SemFace, LPIPS about 2% better.
- Hypotheses (untested): the 50k splat's features cap what a 3 M refiner can recover; GAGAvatar's
  one-shot reconstruction error (identity/geometry from one frontal photo) dominates the front-view
  error and no refiner fixes it; the validation people share capture conditions with training.

## Non-Ava check on the two designated videos: the real-frame fine-tune does NOT carry over cleanly (18 Dec 2026)

`files/multiview-bench/video_check.sh` / `video_check.py`: self-reenactment on `my_video.mp4` (static,
321 frames) and `matric_comparison.mp4` (head turn, 468 frames). Frame 0 = reference, the video
drives every arm (`render.py` on a one-camera pseudo-bench in `~/ava256/video_check/`), each render
is scored against the real frame at the same instant. Alignment as `tools/compare_tracking.py`
(MediaPipe eye landmarks -> 192 px similarity crop, elliptical mask). First 25 frames skipped,
every 2nd frame. ONE person: the CI is a block bootstrap over time (30-frame blocks), not over people.
Log: `files/multiview-bench/video_check.log`.

% vs GAGAvatar, DISTS / LPIPS [95% CI over time blocks]:

| clip, |yaw| | `sparse` (SemFace refiner) | `semface` | `ours_realft` (r1) | `ours_realft2` (r2) |
|---|---|---|---|---|
| my_video, 0-10 (148 fr) | +2.5 [+0.7,+4.0] / +8.4 | +2.9 / +7.9 | **+8.0 [+3.7,+13.4]** / -0.4 | **+7.8 [+2.7,+13.8]** / +0.5 |
| matric, 0-10 (186 fr) | +0.8 / +12.5 | +0.2 / +14.0 | +6.9 [+2.8,+11.5] / -7.1 | +2.4 [-1.6,+6.6] / -11.7 |
| matric, 25-40 (25 fr) | +7.9 / +9.4 | +7.8 / +9.4 | +7.3 / +15.4 | +14.0 / +22.4 |

(matric 10-25 has 11 frames: not reported. MediaPipe found faces in every sampled frame, but
the clip has few frames past 25 degrees after sampling.)

- **The fine-tuned refiners are 5-8% WORSE DISTS than GAGAvatar on ordinary video, where the
  un-tuned light receiver is about 1-3% worse.** LPIPS improves near frontal, but both metrics
  get worse at 25-40 on matric.
- **Cause found by looking (`zoom`, 512 px): the fine-tune paints a fine grid/hatch texture over
  face and hair, at 512 px, on Ava AND on ordinary video, plus a greenish halo at the silhouette
  and lighter colour on the user's video.** `train_realft.py` computes EVERY loss after area-
  downsampling to 256 px (real crop 256; teacher term `F.interpolate(..., 256, mode="area")`), so
  a pattern near the 512 px Nyquist frequency is invisible to the loss (a null space of the
  downsampling) and the refiner was free to produce it. `score.py` also scores at 256 px, which
  is why the benchmark did not flag it.
- **Correction to the r1/r2 sections above:** their "LPIPS about 2% better than GAGAvatar" was
  measured on 256 px crops that average the grid out. It is not a clean improvement and must not
  be quoted without this caveat. The view-refresh (fusion) result is independent of this refiner:
  `fused_sparse` (SemFace's untouched refiner) already beat GAGAvatar at 40-95 on both metrics.

## r3: teacher term at full 512 px removes the grid; the light receiver BEATS GAGAvatar at every angle (18 Dec 2026)

> **Corrected 20 Dec:** r3 still paints a faint pixel-level checkerboard, which adds about 2 points of DISTS to our margins. See "Retraining on calibrated drives did NOT help" at the end.

One variable vs r2: `train_realft.py --teacher-res 512` (teacher L1 + LPIPS-VGG on the full 512 render
instead of after area-downsampling to 256). Same 31 training people, 12k steps, batch 4.
`~/lite_runs/realft/r3/best.pt`. New scoring option `score.py --size 512` (head crop kept at render
resolution, so patterns near the 512 px Nyquist frequency are scored). Chain: `realft3_chain.sh`.
Files: `scores_realft3_256.json`, `scores_realft3_512.json`, `video_check3.log`.

12 TEST people, NO view refresh (50k Gaussians + 3.1 M refiner). % vs GAGAvatar [95% CI over people], DISTS / LPIPS:

| yaw | r3 @256 | r3 @512 | r2 @512 (grid) | SemFace @512 | `sparse` @512 |
|---|---|---|---|---|---|
| 0-10 | **-3.7 [-6.0,-1.4]** / -1.0 [-2.4,+0.3] | **-4.4 [-6.8,-2.5] / -1.3 [-2.4,-0.1]** | +31.7 / +15.0 | +2.0 / +1.6 | +2.8 / +1.4 |
| 10-25 | **-3.0 / -1.7** | **-4.7 [-6.6,-3.2] / -1.8 [-2.5,-1.0]** | +30.2 / +16.8 | +2.5 / +1.2 | +3.1 / +1.0 |
| 25-40 | **-5.1 / -3.3** | **-6.0 [-7.6,-4.1] / -3.1 [-4.3,-1.9]** | +32.3 / +19.5 | +2.8 / +0.5 | +4.2 / +1.0 |
| 40-55 | **-4.4 / -2.1** | **-5.5 [-7.0,-4.2] / -2.5 [-3.7,-1.2]** | +33.1 / +21.8 | +4.0 / +0.1 | +4.9 / +0.8 |
| 55-70 | **-4.1 / -2.9** | **-4.3 [-6.7,-2.0] / -2.1 [-3.2,-1.0]** | +40.2 / +28.1 | +5.5 / 0.0 | +6.0 / +1.3 |
| 70-95 | **-4.8 / -4.6** | **-4.8 [-7.1,-2.4] / -4.8 [-7.9,-2.0]** | +37.1 / +26.5 | +5.4 / -2.4 | +6.3 / -1.0 |

- **At 512 px, r3 beats GAGAvatar on BOTH metrics in EVERY yaw band, every CI excluding 0**, with no
  refresh photos, at about 3.5x GAGAvatar's speed (sparse 50k + 3.1 M refiner, the `sparse` speed row).
- **The 512 px scoring confirms the grid diagnosis:** r2 jumps from about parity at 256 to +30-40% DISTS
  at 512. Earlier "level with GAGAvatar at the front" (r1/r2 sections) and "not data-limited / limited by
  the one-shot reconstruction" (r2 section) are REFUTED: the front-view gain was being cancelled by the
  grid artifact, not by a capacity or reconstruction limit.
- **Outside Ava-256** (`video_check3.log`, one person per clip, CI over time): `my_video` -3.7 [-6.1,-0.9]
  DISTS / +4.4 [+2.0,+6.7] LPIPS; `matric_comparison` all frames +0.7 [-2.3,+3.9] / +0.9 [-2.3,+4.1]
  (SemFace's refiner there: +2.4 / +11.2). So outside the studio it is about level with GAGAvatar, not
  better; the Ava-256 gain is partly in-domain. The grid is gone visually on both (`zoom3`).
- Standing rule from here: **score at 512 as well as 256** for any refiner change.

## View refresh on r3 (`fused_realft3`), 12 test people: ahead of GAGAvatar in every band (18 Dec 2026)

Fusion setting tuned on 6 TRAINING people refiner r1 never saw (`blend_tune.sh`, `blend_tune_report.txt`),
by a rule fixed beforehand: tau 2, front-bias 20 (close to switching, very little blending). Replaces
tau 5 / bias 20, which had been chosen from test-set data. 2 refresh photos (~46 KB per call), 50k budget.
% vs GAGAvatar [95% CI over people] at 512 px (`scores_fused3_512.json`; 256 px in `_256`; table: `ci_report.py`):

| yaw | r3, no refresh: DISTS / LPIPS | r3 + 2 refresh photos: DISTS / LPIPS |
|---|---|---|
| 0-10 | -4.4 [-6.8,-2.5] / -1.3 [-2.4,-0.1] | -4.2 [-6.9,-2.1] / -1.4 [-2.5,-0.3] |
| 10-25 | -4.7 [-6.6,-3.2] / -1.8 [-2.5,-1.0] | -4.4 [-6.4,-2.8] / -1.8 [-2.5,-1.0] |
| 25-40 | -6.0 [-7.6,-4.1] / -3.1 [-4.3,-1.9] | -5.5 [-7.1,-3.7] / -3.3 [-4.8,-1.8] |
| 40-55 | -5.5 [-7.0,-4.2] / -2.5 [-3.7,-1.2] | -11.1 [-15.9,-5.8] / -6.7 [-9.7,-3.6] |
| 55-70 | -4.3 [-6.7,-2.0] / -2.1 [-3.2,-1.0] | -14.8 [-21.0,-6.7] / -11.6 [-14.9,-8.0] |
| 70-95 | -4.8 [-7.1,-2.4] / -4.8 [-7.9,-2.0] | -17.3 [-20.9,-13.0] / -17.0 [-21.2,-12.4] |

- The 25-40 blend-zone regression (+6.7 DISTS with `fused_sparse`) is gone: refresh now costs ~0.5 there.
- Per person, r3 is better than GAGAvatar on DISTS for 11 of 12 (UIQ957: +0.7, and +3.9 with refresh).
- **Benchmark flaw found:** PSV686 (dark hair and beard) has the real frame fitted at ~60% of the right
  scale; the silhouette IoU there is 0.61-0.63, just above the 0.6 cut. Same target for every arm, but the
  scores are not meaningful. The result survives: without PSV686 every CI above still excludes 0; with IoU >= 0.85
  only (2,654 frames, 6-9 people per band) DISTS CIs all exclude 0 (refresh at 40-95: -18 to -23), LPIPS at 0-10
  becomes "not shown". To fix before the paper: a better fit, or a stricter IoU cut set in advance.
- **Test-set reuse:** many arms (r1, r2, r3, fusion settings) have been scored on these 12 people. r3's
  change was motivated by the artifact, not by a test score, but the paper needs a one-time confirmation
  on NEW people never scored before.
- Not measured: speed of the fused receiver, popping at the near-hard switch (tau 2 makes it more likely).
- Invalid first tuning run (`*_try0`): no refresh photo was used. `fused_render.py` ran the tracker under
  `inference_mode` and swallowed the error. Test-set fusion runs were unaffected (24 of 24 photos used).

### LAM (SIGGRAPH 2025) on the same benchmark: PROVISIONAL, do not quote yet

`lam_render.py`, `lam_chain.sh`, `scores_lam.json`, 256 px. Code Apache-2.0, weights CC BY-NC 4.0. LAM's own
tracker on every frame. DISTS vs GAGAvatar +7.9 / +11.4 / +11.8 / +10.7 / +14.9 / +11.5 % over the six bands
(all CIs exclude 0); LPIPS +2 to +16%. **Our setup probably handicaps LAM:** (1) it is rendered on
black although its reference is prepared on white, leaving a pale fringe and grey blobs; (2) it is aligned through
GAGAvatar's silhouette, not to the real frame (mean IoU 0.76-0.85, worst 0.50); (3) the install was not checked
against LAM's own sample output. Fix all three before comparing.

## ALIGNMENT DEFECT: every Ava-256 score above this line used a poor alignment (18 Dec 2026)

`score.py`'s silhouette fit was misplacing the real face, not only for PSV686 (~60% of its size) but also
for an ordinary person (BUS250: eyes off by tens of pixels, seen in an overlay). `realign.py` replaces it: eye and mouth
corners triangulated from the calibrated cameras, projected into every view, one scale per person. On the 3 people checked,
7 of 8 cameras agree within 6 px and overlays line up, profiles included.
**Treat all earlier real-frame numbers (v6.0 through `fused_realft3`, and LAM) as provisional** until
re-scored with `--align geo` (`scores_geo_512.json`, `scores_geo_256.json`). Training targets (`prep_realft.py`) started from the same fit:
only ECC-accepted samples supervised pixels, but they were not checked against this alignment.

### Re-scored with the correct alignment: the result holds (12 old test people, 18 Dec 2026)

`--align geo`, 512 px, 6,840 frames, none dropped. % vs GAGAvatar, DISTS / LPIPS, negative = better. For both of our
arms every 95% CI excludes 0.

| Yaw | r3, one photo | r3 + 2 refresh photos | same, refresh cameras not scored |
|---|---|---|---|
| 0-10 | -7.6 / -9.7 | -7.1 / -9.3 | -7.1 / -9.3 |
| 10-25 | -6.4 / -5.8 | -5.6 / -5.0 | -5.6 / -5.0 |
| 25-40 | -9.0 / -7.7 | -7.3 / -7.4 | -7.3 / -7.4 |
| 40-55 | -7.4 / -5.4 | -19.1 / -18.2 | -13.6 / -15.7 |
| 55-70 | -6.1 / -4.7 | -20.7 / -18.3 | -20.9 / -19.5 |
| 70-95 | -5.4 / -6.2 | -17.2 / -18.5 | -17.2 / -18.5 |

- SemFace: DISTS +3.2 to +6.5 (worse, CIs exclude 0); LPIPS -3.5 to +3.3 (mostly not shown).
- Refresh gets 3 photos against GAGAvatar's 1, so the one-photo column is the like-for-like comparison.
- The refresh photos come from two of the scored cameras (a neutral frame, never a scored one). The last column removes
  those cameras: the 40-55 gain shrinks, every CI still excludes 0.
- At 256 px, LPIPS at 10-25 is "not shown": r3 -5.0 [-10.2, +0.5], refresh -3.8 [-8.8, +1.6].
- r3 was chosen over r2 after these 12 people exposed r2's grid, so they are no longer a clean test. The confirmation is
  the 12 new people (`FINAL_PROTOCOL.md`, `final_score.log`).

## FINAL CONFIRMATION: 12 new people, scored once (19 Dec 2026)

> **Corrected later on 19 Dec:** measured with a head-tracking tilt that handicaps GAGAvatar near the front. See "CORRECTION: our head tracking tilted GAGAvatar" at the end.

Protocol fixed beforehand (`FINAL_PROTOCOL.md`). 6,440 frames, none dropped, `scores_final_512.json` / `_256.json`, full tables in
`final_score.log`. 512 px, % vs GAGAvatar against REAL frames, DISTS / LPIPS, negative = better.

| Yaw | SemFace | r3, one photo | r3 + 2 refresh photos | refresh, its cameras not scored |
|---|---|---|---|---|
| 0-10 | +8.3 / +7.7 | -5.1 / -9.0 | -4.8 / -8.8 | -4.8 / -8.8 |
| 10-25 | +6.4 / +5.9 | -8.5 / -8.6 | -8.2 / -8.3 | -8.2 / -8.3 |
| 25-40 | +6.5 / +4.9 | -8.4 / -5.9 | -6.5 / -5.6 | -6.5 / -5.6 |
| 40-55 | +4.7 / +3.5 | -8.1 / -3.1 | -22.6 / -19.0 | -19.8 / -13.2 |
| 55-70 | +4.9 / +3.2 | -9.3 / **-2.1 (not shown)** | -24.3 / -16.8 | -25.9 / -19.0 |
| 70-95 | +6.9 / +4.1 | -8.6 / **-1.6 (not shown)** | -20.7 / -14.8 | -20.7 / -14.8 |

- Every other CI in the table excludes 0. At 256 px every primary CI excludes 0 for both of our arms.
- One photo, LPIPS at 512: 55-70 CI [-3.9, +0.0], 70-95 [-3.1, +0.3]. Do not claim these two.
- Averaged over all of a person's frames: refresh beats GAGAvatar for 12 of 12 people on both metrics; one photo for 11 of 12 (FXN596 +1.3 / +1.5).
- Refresh uses 3 photos, GAGAvatar 1. One photo is the like-for-like comparison. **Not yet run: GAGAvatar given the same 3 photos.**
- Looked at full-size (`final_out/sheet_*.jpg`, 3 people): no grid. Refresh recovers the real hair, ear and neck colour. One-photo still
  shows blotchy skin and hair on FXN596's side views. In two of the three frontal samples the real mouth is open and all four models
  show it nearly closed. Lip accuracy is not measured here.
- Scope: studio capture (Ava-256). On the two ordinary videos r3 was only about level with GAGAvatar.
- These 12 people are now spent: never use them to choose a model.

## GAGAvatar given the same three photos (19 Dec 2026): the side-view gain comes from the photos

> **Corrected later on 19 Dec:** measured with a head-tracking tilt that handicaps GAGAvatar near the front. See "CORRECTION: our head tracking tilted GAGAvatar" at the end.

Rules fixed first (`FINAL_PROTOCOL.md`, 19 Dec addendum). `fused_gaga` = GAGAvatar's full splat and own StyleUNet, same 24 refresh photos, same fusion,
own tuning (front-bias 10 / 20 / 30 gave -12.2 / -12.6 / -12.5 on the 6 tuning people; 20 picked). Final 12 people, 512 px, 6,440 frames,
`scores_gaga3_512.json`. Re-scoring reproduced our first scores exactly. DISTS / LPIPS %, negative = better.

| Yaw | 3-photo GAGAvatar vs 1-photo GAGAvatar | ours (3 photos) vs 3-photo GAGAvatar | same, refresh cameras not scored |
|---|---|---|---|
| 0-10 | +0.3 / +0.8 | **-5.1 / -9.5** | -5.1 / -9.5 |
| 10-25 | +0.6 / +1.8 | **-8.7 / -9.9** | -8.7 / -9.9 |
| 25-40 | +0.8 / +0.7 | **-7.3 / -6.2** | -7.3 / -6.2 |
| 40-55 | -25.0 / -18.2 | **+3.2** [+1.0, +5.6] / -1.0 ns | +0.0 ns / **-3.0** |
| 55-70 | -24.6 / -15.9 | +0.5 ns / -1.0 ns | +0.4 ns / +0.2 ns |
| 70-95 | -15.4 / -13.7 | **-6.3** / -1.2 ns | **-6.3** / -1.2 ns |

Bold = CI excludes 0; ns = not shown. Over all of a person's frames, ours is better for 11 of 12 people on each metric.

- **Corrects the reading of the final confirmation:** the 15-24% gain past 40 degrees is NOT our model being better than GAGAvatar.
  Almost all of it is the extra photos, and GAGAvatar gains as much from them.
- What our model adds at equal photos: 5-10% better up to 40 degrees, about level from 40 to 70 (DISTS 3% worse at 40-55),
  better on DISTS only past 70.
- The fusion is therefore a general method: it needs no training and helps GAGAvatar itself by 15-25% DISTS at side views.

### Speed with side photos (`files/speed-benchmark/time_fused.py`, Quadro RTX 5000 idle, 300 interleaved frames, head sweeping +-80 degrees)

| arm | MGR740 median / P95 ms | FXN596 median / P95 ms | speed-up (P95) |
|---|---|---|---|
| GAGAvatar, 1 photo | 27.66 / 28.41 | 28.80 / 29.59 | 1.00x |
| GAGAvatar, 3 photos | 27.75 / 28.67 | 29.23 / 30.36 | 0.97-0.99x |
| SemFace | 8.88 / 9.47 | 9.96 / 10.70 | 2.8-3.0x |
| ours, 1 photo | 8.01 / 8.44 | 7.53 / 8.33 | 3.4-3.6x |
| ours, 3 photos | 7.92 / 8.36 | 7.48 / 8.29 | 3.4-3.6x |
| ours, 3 photos, splat re-fused every frame (worst case) | 9.22 / 9.79 | 8.76 / 9.68 | 2.9-3.1x |

Receiver only. fp16; the 64.87 ms GAGAvatar figure quoted earlier for this card came from a different setup, so do not mix them. RTX 2050 still untested.

### LAM: install verified, and the 18 Dec LAM scores are invalid (19 Dec 2026)

- LAM's official script on its own samples (`status.png`, `barbara.jpg`, motion Look_In_My_Eyes) now matches its README teaser by eye
  (`~/lam_eval/official_check.jpg`).
- **Our 18 Dec runs had LAM's iris detector off** (`detect_iris_landmarks` defaults to False in the tracker class; the official runner passes True,
  and its package `face-detection-tflite` was missing). All cached tracks must be redone, about 17 min per person.
- Corrects flaw (1) above: rendering on white and compositing to black is the same image (the rasteriser blends linearly), so the black
  background was not a setup error. Still to fix: align LAM by its own FLAME eye/mouth corners, not by GAGAvatar's silhouette.
- Local patches: `fdlite` np.math -> math; tracker writes iris.json as floats; the runner saves frames as .npy (moviepy fails here).

### LAM on the 12 final people, done fairly (19 Dec 2026; `lam_chain.sh`, `lam_final.log`, `scores_lam_{512,256}.json`)

> **Corrected later on 19 Dec:** measured with a head-tracking tilt that handicaps GAGAvatar near the front. See "CORRECTION: our head tracking tilted GAGAvatar" at the end.

Iris detector on; LAM aligned by its own FLAME eye/mouth corners inside its camera (no resampling); side views orbit the camera, because
LAM does not turn its splats with the head. 12 of 12 people tracked, no iris misses, 6,440 frames, none dropped. One photo for every model.
LAM's error relative to the other model (DISTS / LPIPS, 512 px, + = LAM worse; bold = 95% CI over people excludes 0):

| yaw | LAM vs GAGAvatar | LAM vs ours (r3, one photo) |
|---|---|---|
| 0-10 | +2.1 / +6.3 (not shown) | **+7.7 / +16.8** |
| 10-25 | +1.3 (ns) / **+10.6** | **+10.7 / +21.0** |
| 25-40 | **+5.2 / +13.1** | **+14.8 / +20.3** |
| 40-55 | +2.3 (ns) / **+15.4** | **+11.3 / +19.1** |
| 55-70 | **+5.4 / +21.2** | **+16.2 / +23.8** |
| 70-95 | **+7.1 / +22.2** | **+17.1 / +24.2** |

- Ours beats LAM for 12 of 12 people on both metrics. At 256 px the gaps are larger (+16-25 / +30-40 vs ours).
- LAM tears past about 45 degrees, on its own sample photos too (`~/lam_eval/sample_orbit.jpg`). Frontal LAM is sharp and gets the mouth opening
  closer than ours (gap error 0.014 vs 0.025 eye-widths, `pose_check.py`).
- Caveats: LAM is driven by its own tracker, ours by MediaPipe + a fitted map; dark studio photos on a black background give LAM a light halo at the
  hair edge (its matting composites the photo on white); LAM is judged on studio footage it was not trained for, as GAGAvatar is, while
  ours was fine-tuned on other people from the same studio.

### CORRECTION: our head tracking tilted GAGAvatar 6 degrees up (19 Dec 2026; `pose_check.py`, `tilt_test.sh`, `tilt_final.sh`, `tilt_final.py`)

> **Corrected 20 Dec:** r3 still paints a faint pixel-level checkerboard, which adds about 2 points of DISTS to our margins. See "Retraining on calibrated drives did NOT help" at the end.

The MediaPipe drive points the head too far up: mean signed pitch error against the real frames on the final 12 (|yaw| <= 30) is 6.2 degrees for
GAGAvatar, 2.9 for ours (it learned part of the correction in training), 1.3 for LAM with its own tracker. **Every "vs GAGAvatar" table above was
measured with this tilt and overstates our frontal win.** A constant correction was picked per model on the 6 tuning people (rules in
`FINAL_PROTOCOL.md` before rendering): GAGAvatar +9 (+6 nearly tied, so both are reported), SemFace +9, ours +3.

Final 12, 512 px, one photo each, 6,440 frames, % (DISTS / LPIPS), bold = CI excludes 0:

| yaw | GAGAvatar +6 vs uncorrected | ours +3 vs GAGAvatar +6 (the harder baseline) | ours +3 vs GAGAvatar +9 | ours +3 vs SemFace +9 |
|---|---|---|---|---|
| 0-10 | **-6.1 / -11.0** | -0.7 / -2.0 (ns) | -2.7 (ns) / **-6.1** | **-10.2 / -13.3** |
| 10-25 | **-5.0 / -10.3** | **-5.5 / -3.9** | **-5.9 / -5.1** | **-12.2 / -11.6** |
| 25-40 | **-2.9** / -2.7 (ns) | **-6.5 / -4.7** | **-6.9 / -5.9** | **-11.9 / -9.8** |
| 40-55 | -1.3 / +0.5 (ns) | **-8.4 / -3.9** | **-8.3 / -5.4** | **-12.7 / -8.2** |
| 55-70 | 0.0 / +1.9 (ns) | **-10.0 / -3.3** | **-10.6 / -4.5** | **-14.3 / -6.9** |
| 70-95 | +0.5 / +2.0 (ns) | **-9.4 / -2.9** | **-10.3 / -4.2** | **-15.4 / -7.0** |

- **What survives against both baselines:** ours is better from 10 to 95 degrees on both metrics. At 0-10 degrees it is level (not shown).
  All frames: -7.7 / -3.4 vs GAGAvatar +6, better for 11 and 10 of 12 people.
- LAM vs the corrected models: LAM is worse than GAGAvatar +6 by 4-9% DISTS (40-55 not shown) and 15-23% LPIPS, and worse than ours +3 by
  10-18% / 20-28%, 0 of 12 people better.
- Not redone with the correction: the three-photo tables (ours and GAGAvatar) and 256 px. Do not quote the three-photo numbers as final.
- Still open: the tilt differs per person (0.5 to 13 degrees), so one constant leaves about 3 degrees. The cause is in our tracking or its
  mapping, and r3 was trained with tilted drives, so fixing it at the source and retraining may help our model too (untested).

### Head tilt: cause found, per-person fix from the enrolment photo (19 Dec 2026, 6 TUNING people only; `ref_calib.py`, `render.py --calib photo`, `calib_test.sh`, `calib_report.py`)

**Cause.** MediaPipe and FLAME put "facing straight" at different pitch angles, by an amount that depends on the face. GAGAvatar's own tracker and MediaPipe,
run on the same enrolment photo, differ by 11.1, 12.8, 7.9, 4.4, 1.8 and 2.6 degrees; the tilt seen earlier in GAGAvatar's renders was 12.1, 13.0, 9.3, 6.7,
4.5 and 3.7 (correlation 0.99). The offset is stable within a person (photo vs 5 speech frames: correlation 0.999, sd 0.3-1.0 degrees). It is not
the expression map, and an off-centre face explains only part (cropping MediaPipe's input to the face lowers the link to 0.91).

**Fix.** R_flame = R_mediapipe @ C, with C measured once on the enrolment photo. No training, no driving-video data, no per-frame cost beyond one 3x3 product.
Nothing was fitted to the tuning people. Pitch error against real frames, signed / absolute: GAGAvatar 8.2 / 8.2 -> 1.6 / 2.3; SemFace 1.8 / 2.2 after;
ours (r3) 4.3 / 4.4 -> -2.0 / 2.3.

512 px, 3,360 frames, % DISTS / LPIPS, bold = CI over the 6 people excludes 0:

| yaw | GAGAvatar photo vs uncorrected | GAGAvatar photo vs constant +6 | ours photo vs GAGAvatar photo | ours photo vs SemFace photo |
|---|---|---|---|---|
| 0-10 | **-13.4 / -23.2** | -3.6 (ns) / **-11.4** | -2.5 / -3.3 (ns) | **-13.4 / -12.2** |
| 10-25 | **-8.1 / -16.6** | -2.5 (ns) / **-5.9** | **-11.7 / -11.0** | **-18.2 / -17.0** |
| 25-40 | **-3.6** / -5.1 (ns) | **-2.4 / -3.4** | **-12.5 / -10.5** | **-18.2 / -14.6** |
| 40-55 | -2.3 / -0.6 (ns) | **-2.1 / -3.0** | **-16.5 / -9.7** | **-21.2 / -13.1** |
| 55-70 | -2.1 / 0.0 (ns) | -2.2 / -1.8 (ns) | **-16.8 / -7.2** | **-19.5 / -11.1** |
| 70-95 | -0.2 / +1.6 (ns) | -0.6 / -1.1 (ns) | **-17.1 / -7.7** | **-20.7 / -11.2** |

- The photo fix beats every constant for GAGAvatar over all frames (vs +6: -1.8 / -3.2; vs +9: -1.9 / -4.8, all CIs exclude 0).
- **Ours does not clearly gain from it:** r3 with the photo fix vs r3 uncorrected is -1.9 / -0.3 (ns), better for 2 of 6 people. r3 was trained on tilted drives and
  learned to undo part of the tilt, so it now over-corrects by 2 degrees. This is the case for retraining on calibrated drives (untested).
- Adding 2 degrees on top of the photo fix does not help GAGAvatar (LPIPS +1.8, CI excludes 0), so no extra constant is used.
- **Mistake found later the same day: the 6 tuning people are in r3's TRAINING set** (`~/ava256/train_ids.txt`), so every "ours" number on them is measured on
  faces r3 was trained on and is too good; the two "ours photo vs" columns above are NOT evidence. The GAGAvatar and SemFace columns are unaffected (neither was
  trained on these people). The final 12 share nobody with training, so the final tables stand; but the settings picked for ours on these 6 (constant +3, front-bias 20,
  tau 2) were picked on training faces. From here the 6 are held out when models are compared on them.
- **These are tuning people and r3's margins here are larger than on the final 12, so do not quote this table as the result.** The final-12 tables used a constant
  correction; a photo-calibrated GAGAvatar is a stronger baseline, so those margins may shrink. Not yet re-scored.
- The teammate's SemFace sender uses the same MediaPipe mapping, so the fix applies there too.

### Retraining on calibrated drives did NOT help; our refiner still paints a faint checkerboard (20 Dec 2026; `r4_chain.sh`, `r4_chain2.sh`, `r4h_report.py`, `r4h_sharp.py`, `score_nogrid.py`, `nogrid_report.py`)

**Retrain, rule fixed beforehand (`FINAL_PROTOCOL.md`).** `r3h` (old drives) and `r4h` (photo-calibrated drives), same 23 training people, seed and settings, the 6 tuning
people left out of both. On those 6, 512 px, 3,360 frames, photo calibration for every model: r4h vs r3h is **+4.3% DISTS (worse for 6 of 6), 0.0% LPIPS (ns)**.
r4h fails; r3 stays. Head pitch error is the same (1.6 vs 1.7 degrees). One seed per recipe.

- The calibration itself still helps without retraining: r3h photo vs uncorrected is **-7.2 / -13.7** at 0-10 and **-6.7 / -13.1** at 10-25 (DISTS / LPIPS), not shown past 25.
- Unbiased margins on these 6 (r3h never saw them): vs GAGAvatar, both calibrated, -1.6 / +1.8 (ns) at 0-10, then **-9.5 to -13.6** DISTS at every angle;
  LPIPS **-5.6 / -4.5 / -2.8** for 10-55 and level past 55. The larger margins of r3 on these people (previous section) came partly from having trained on them.
- Data: 12 training people were re-downloaded (their raw files had been deleted) with exactly the earlier frames (`~/ava256/slim_fetch_same.py`; a frame check in
  `prep_realft.py --src` stopped a first attempt that had other frames). With calibrated drives 52% of real frames pass the photometric alignment check, up from 44% (first 18 people).

**The checkerboard.** Seen at pixel level on skin in r3, r3h and (weaker) r4h, not in GAGAvatar. Share of detail energy in the top eighth of frequencies:
GAGAvatar 2%, r3h 11-25%, r4h 5-13%. **This corrects the r3 section above ("removes the grid") and "no grid" in the final confirmation: it was reduced, not removed.**
Removing only those frequencies from every render (`score_nogrid.py`) costs GAGAvatar 0.1% DISTS, r4h 1.3%, r3h 2.0%, so DISTS was rewarding the pattern. With it removed:

- r4h is still worse than r3h (+3.5% DISTS, 6 of 6), so the pattern does not explain the failed retrain.
- Final 12, constant corrections (ours +3 vs GAGAvatar +6), all frames: -7.7 / -3.4 becomes **-5.6 / -2.8** (better for 11 and 10 of 12 people). Bands: 0-10 level;
  DISTS **-3.2 / -4.6 / -6.4 / -8.2 / -6.8** from 10 outwards; LPIPS shown for 25-40 (-3.9), 55-70 (-2.8) and 70-95 (-2.7), not shown for 10-25 and 40-55.

### CURRENT one-photo result on the 12 final people (20 Dec 2026; replaces every earlier one-photo table; `final_photo.sh`, `final_photo_report.py`)

Frozen r3. Head pose corrected per person from the enrolment photo for GAGAvatar, SemFace and ours; the finest frequencies (our checkerboard) removed from every render.
512 px, 6,440 frames, real Ava-256 cameras, people no model here trained on. % DISTS / LPIPS, bold = per-person 95% CI excludes 0. Rule in `FINAL_PROTOCOL.md`.

| yaw | ours vs GAGAvatar (HEADLINE) | ours filtered vs GAGAvatar as rendered | raw vs raw (not to be quoted) | ours vs SemFace |
|---|---|---|---|---|
| 0-10 | +0.6 / +0.3 (ns) | +0.9 / +1.3 (ns) | -1.1 / -0.7 (ns) | **-8.3 / -7.6** |
| 10-25 | **-4.6 / -3.9** | **-4.3** / -3.1 (ns) | **-6.8 / -5.3** | **-11.3 / -10.8** |
| 25-40 | **-5.6 / -3.9** | **-5.4 / -3.4** | **-7.4 / -4.6** | **-11.2 / -8.1** |
| 40-55 | **-7.7 / -2.6** | **-7.6** / -2.2 (ns) | **-9.5 / -3.3** | **-12.1 / -5.7** |
| 55-70 | **-8.2** / -1.7 (ns) | **-8.2** / -1.5 (ns) | **-10.1 / -2.1** | **-12.6 / -4.4** |
| 70-95 | **-7.2** / -1.8 (ns) | **-7.3** / -1.7 (ns) | **-9.7** / -2.1 (ns) | **-12.9 / -5.1** |
| all | **-6.3 / -2.2** (11 and 10 of 12 people) | **-6.2 / -1.9** (11, 9) | **-8.3 / -2.8** | **-11.9 / -6.3** (12, 12) |

- **By the rule (both metrics), ours beats GAGAvatar from 10 to 55 degrees, is level straight on, and past 55 wins on DISTS only.**
- LAM (own tracker, as rendered) vs ours filtered: +9 to +15 DISTS, +18 to +31 LPIPS, better for 0 of 12 people.
- Photo calibration on unseen people: GAGAvatar's pitch error is +0.4 signed, 2.2 absolute (was 6.2 uncorrected). Against the constant +6, which was tuned, it is level on
  DISTS and better on LPIPS at 0-25 (-4.4 / -3.1). r3 over-corrects by 2.5 degrees because it learned the tilt.
- Limits: studio footage, 12 people, one training seed, r3 was fine-tuned on other people from the same studio. The filter is a scoring step and not yet in the receiver.
- Not redone: the three-photo tables, 256 px, ordinary videos.

### r5h: the checkerboard blocked in training (20 Dec 2026; `r5h_chain.sh`, `r5h_report.py`, `r5h_report.txt`, `r5h_zoom.py`, `r5h_zoom.png`)

**Cause.** The real-frame loss shrank a ~376 px head crop to 256, so detail above 0.34 cycles/px folded into visible texture and was rewarded. `train_realft.py --antialias --w-hf 2`
low-passes the render before that loss and before validation, and adds an L1 to GAGAvatar's finest frequencies. Otherwise r3h's recipe; 6 tuning people held out; step 4000 chosen, as in r3h.

**Pre-set rule (`FINAL_PROTOCOL.md`): (a) FAILS, (b) passes, so r5h does not pass as a whole.** 6 unseen people, 3,360 frames, photo calibration, 512 px, DISTS / LPIPS:

- (a) Removing the finest frequencies still costs r5h **+0.8%** DISTS (limit 0.3; r3h 2.0, GAGAvatar 0.1), and its amplitude above 0.47 is **1.48x** GAGAvatar's (limit 1.2; r3h 3.95).
- (b) r5h as rendered vs r3h filtered: **+1.0 / -0.8** (limit +1 / +1; DISTS only just inside, CI +0.2 to +1.6). Both filtered: +1.8 DISTS, LPIPS level.
- r5h vs GAGAvatar, both AS RENDERED, all angles: **-7.5 / -1.6** (better for 6 and 5 of 6). Bands from 0-10: -0.5 (ns) / -7.2 / -8.1 / -10.7 / -8.8 / -7.4 DISTS;
  +0.6 (ns) / -5.6 / -4.3 / -2.9 / 0.0 (ns) / +0.1 (ns) LPIPS. The shape of the result is the same as r3's. Tuning people: not the headline.

**Added after the result, so diagnosis and not a pass:** the rule measured all fine detail, not the checkerboard itself. Amplitude of the alternating-pixel pattern on smooth skin, grey levels:
GAGAvatar 0.041, SemFace 0.050, r3h **0.559**, r5h **0.054**. At pixel level (4 people) the pattern is visible in r3h and not in r5h. So the checkerboard itself is gone;
what is left is finer, irregular texture than GAGAvatar's, which DISTS still rewards slightly. Keep reporting filtered scores next to raw ones for any model from this recipe.

r3 stays the model. One seed.

### r5 (new recipe, all 29 training people): passes both gates, but every fine-tuned model of ours tints ordinary video (20 Dec 2026; `r5_chain.sh`, `pattern.py`, `tint.py`, `r5_video_sheet.png`)

**Gates (`FINAL_PROTOCOL.md`), both PASS, so r5 is a candidate, not a proven winner:**

- Pattern on smooth skin vs GAGAvatar (limit 2x): **1.32x** on the 6 benches, **1.40x** on `my_video`, **1.25x** on `matric_comparison`. r3 on the two clips: **34x** and **28x**, far worse
  than r3h on studio footage (14x).
- Validation people AJR151, BLY735, low-passed, r5 vs r3 (limit +1%): **-0.2 DISTS / +0.2 LPIPS**. Step 8000 chosen.

**Ordinary video (not a gate): r5 is worse than GAGAvatar there, and worse than r3.** Photo calibration for all; DISTS / LPIPS vs GAGAvatar, all frames, CI over time. Both clips are tiny evidence.

| clip | r5 | r5h | r3 | SemFace |
|---|---|---|---|---|
| my_video, as rendered | +4.0 (ns) / **+15.0** | -0.1 (ns) / **+12.8** | -2.4 (ns) / **+6.0** | **+3.1 / +12.5** |
| my_video, tint removed | -1.3 (ns) / **+6.9** | +0.2 (ns) / **+6.5** | **-6.2** / -2.2 (ns) | **+3.1 / +12.4** |
| matric, as rendered | +2.3 (ns) / **+4.7** | +0.7 (ns) / **+2.7** | +0.8 (ns) / +1.3 (ns) | +2.2 (ns) / **+12.1** |
| matric, tint removed | +2.4 (ns) / +2.4 (ns) | +0.1 (ns) / +2.2 (ns) | -0.7 (ns) / -1.4 (ns) | +2.0 (ns) / **+12.1** |

- Filtering the finest detail changes these by at most 0.3 points, so r3's checkerboard is not why it scores better here.
- **Cause, in part: learned colour.** r3, r5h and r5 render the skin 5-9% less blue than GAGAvatar on these clips (SemFace within 0.5%), with a faint glow of 1-2 grey levels outside the head.
  One constant RGB gain per clip removes about half of r5's LPIPS gap. The rest of the gap to r3 is unexplained.
- **About 2 DISTS points of our studio lead are learned colour** (`score_notint.py`: one RGB gain per person gives ours GAGAvatar's mean head colour; 6 held-out people, 3,360 frames, filtered).
  All angles vs GAGAvatar: r3h **-8.6** / -1.2 becomes **-6.4** / -0.8 (ns); r5h **-6.9 / -1.2** becomes **-5.3** / -0.9 (ns). What survives for r5h: 10-25 **-4.4 / -4.3**,
  25-40 **-5.9 / -3.7**, 40-55 **-8.4 / -2.4** on both metrics; DISTS only past 55; level at 0-10. For r3h the 10-25 LPIPS win is no longer shown. Same shape, smaller margins.
- Matching the real camera's colour is a legitimate gain in this studio, but it does not transfer: it is the tint seen on the two clips. **State this with the 12-person headline**;
  the same test has not been run on the final 12, so the size there is unknown.

### Studio colour removed (r6h) and an enrolment anchor (r6ha): both narrowly fail their pre-set rules; both candidates go to a second final test (21 Dec 2026; `r6_chain.sh`, `r6_report.py`, `r6h_report.txt`, `r6ha_report.txt`)

`train_realft.py --match-colour --w-tint 1 --w-glow 2` on top of the r5 recipe (each real target gets GAGAvatar's mean head colour; penalties on colour drift and on light outside the head).
A first run without `--w-tint` drifted back to -3.2% blue by step 1000 and was stopped (`r6h_v0`). `render.py ...:anchor` adds, at enrolment and without training: output zeroed more than
9 px outside the splat, and one RGB gain matching GAGAvatar on three neutral poses.

| | tint on clips (worst channel) | glow (grey levels) | my_video vs GAGAvatar | matric vs GAGAvatar | 6 held-out people vs GAGAvatar, as rendered, all angles |
|---|---|---|---|---|---|
| r3 | 7.8-9.2% | 1.5-1.7 | -2.4 / **+6.0** | +0.8 / +1.3 | (r3h, filtered) -8.6 / -1.2 |
| r5h | 5.2-5.7% | 1.8-2.1 | -0.1 / **+12.8** | +0.7 / **+2.7** | -7.5 / -1.6 |
| r6h | 2.9-4.5% | 1.1-1.3 | -2.0 / **+7.8** | +1.4 / -2.9 | **-6.6** / -0.6 |
| r6ha | 0.9-1.9% | 0.4-0.6 | -0.5 / **+4.5** | +0.8 / -3.0 | **-5.9** / -0.5 |

(DISTS / LPIPS %, bold = CI excludes 0; checkerboard 1.25-1.37x GAGAvatar for all new ones, r3 28-34x on the clips.)

- r6ha, 6 held-out people, as rendered, by band from 0-10: DISTS +3.4 / **-5.5 / -7.0 / -9.2 / -7.7 / -6.0**; LPIPS +1.3 (ns) / **-5.2 / -3.6 / -2.0** / +1.1 / +1.9 (ns).
  Wins on both metrics at 10-55; slightly worse straight on (DISTS); vs SemFace better everywhere.
- Rules: r6h fails (a) tint/glow and (b) my_video LPIPS by 0.8 points; r6ha fails (a) glow by 0.07 grey levels and (b) my_video DISTS by 0.9 points. Both misses are inside the clips' noise
  (one person). Rather than tune further to two videos, both r3 and r6 + anchor are scored once on 20 new people (`FINAL_PROTOCOL.md`, 21 Dec addendum).
- Bug found on the way: two programs wrote GAGAvatar's shared tracking cache at once and emptied it; `render.py` could not re-track under inference mode. Fixed (one tracking file per bench);
  re-tracking reproduces stored renders within 2 grey levels, so no earlier result changes.

### SECOND FINAL TEST: 20 new people, scored once (21 Dec 2026; `final2_score.sh`, `final2_report.txt`, `scores_final2*.json`, read-only)

20 Ava-256 people never used before (`final2_out/people20.txt`; 11,160 frames), photo-calibrated head pose for every model, one photo per person.
r6 (all 29 people, anti-aliased, colour-matched; sha1 516723de5c39) was frozen before any render. Each model was scored once. Nothing here may be used to choose or tune a model.
Percentages are against GAGAvatar, **as rendered (the headline)**, DISTS / LPIPS; bold = 95% CI over people excludes 0.

| yaw band | 0-10 | 10-25 | 25-40 | 40-55 | 55-70 | 70-95 | all |
|---|---|---|---|---|---|---|---|
| r3 | **-3.6** / -2.3 | **-8.1 / -3.9** | **-7.8 / -4.7** | **-9.3 / -4.4** | **-9.3** / -2.1 | **-7.6 / -3.6** | **-7.8 / -3.6** |
| r6 + anchor | -1.6 / -1.0 | **-6.6 / -3.2** | **-6.4 / -3.6** | **-6.6 / -3.5** | **-7.4** / -0.6 | **-7.0** / +0.6 | **-6.3** / -1.4 |
| SemFace | **+7.4 / +5.5** | **+5.1 / +3.9** | **+4.4 / +2.2** | **+4.0** / +0.5 | **+3.4** / +0.9 | **+4.7** / -0.6 | **+4.7** / +1.2 |

- **Both of our models beat GAGAvatar on both metrics at 10-55 degrees** on people they never saw, and on DISTS at every angle from 10 out. Straight on (0-10) neither wins on both metrics.
  r3 also wins 70-95 on both. DISTS better for 20/20 people with either model.
- Removing the finest detail (`score_nogrid.py`) or giving ours GAGAvatar's colour (`score_notint.py`) does not change which bands are won, for either model.
  r3's DISTS margins shrink by about 1.5-2 points (its checkerboard and studio colour); r6 + anchor's shrink by up to 0.6.
- Against SemFace: r3 is better on both metrics at every angle; r6 + anchor at 0-55 and on DISTS everywhere.
- r3 scores better than r6 + anchor on these studio frames (all angles +1.7 / +2.2 for r6a, CI excludes 0). Filtered, the DISTS difference disappears (+0.3, ns) and LPIPS stays (+2.1).
  But r3 paints 28-34x GAGAvatar's checkerboard and a 5-9% colour shift on ordinary video, where r6 + anchor is level with GAGAvatar (see the r6ha section). **Studio score: r3; ordinary video: r6 + anchor.**
- Anchor ablation (r6a vs r6): no DISTS difference overall; LPIPS +0.8 worse in the studio. The anchor is for ordinary video, not for this test.
- Limits: studio footage only; one training seed; the two ordinary clips were used to tune r6; one photo per person.

**r6 + anchor on the two ordinary clips (21 Dec, run after the final test; `r6a_videocheck_*.txt`, `r6a_tint_*.txt`).** The section above said "level with GAGAvatar" from the sister run r6ha; this is the model itself.
Against GAGAvatar, all frames, DISTS / LPIPS: my_video -1.8 / -0.3, matric +0.1 / -1.4, every CI includes 0: **level, not better**. At 0-10 on matric, LPIPS is better (**-4.1**);
at 25-40 (25 frames, one stretch of video) LPIPS is worse (**+8.3**). Largest colour shift 2.1%, glow at most 0.5 grey levels, checkerboard 1.23-1.24x GAGAvatar's (r3: 28-34x).
Descriptive only: two people, and both clips guided the r6 recipe.

---

## THIRD STUDIO TEST + FIRST ORDINARY-VIDEO (HDTF) TEST, and r7 (23 Dec 2026)

Protocol: `files/multiview-bench/FINAL_PROTOCOL.md` addenda (a) and (b), written 22 Dec before training or scoring.
Reports: `files/multiview-bench/final3_report.txt`, `files/hdtf-bench/hdtf_test_report.txt`.

**r7 = r6.** r7 trained 6000 steps from r6 on 31 studio people + 247 HDTF speakers (half of each batch from each).
The registered rule (best pooled validation DISTS over AJR151, BLY735 + 4 HDTF val speakers) picked **step 0**.
The pooled validation sample was about 84% studio frames (400 drawn from all eligible frames, studio people have far more),
so the rule mostly measured studio, where the HDTF fine-tune slightly lost ground (-12.8% -> -11.4% DISTS vs GAGAvatar).
This was my design flaw in the rule. Both tests below therefore score r6 twice (r7a and r6a agree to 0.0%).

**Third studio set (20 new people), % vs GAGAvatar as rendered, DISTS / LPIPS, 95% CI over people:**

| | 0-10 | 10-25 | 25-40 | 40-55 | 55-70 | 70-95 | all |
|---|---|---|---|---|---|---|---|
| r6 + anchor | -0.0 / -1.7 ns | -4.7 / -4.2 | -5.9 / -2.9 | -6.4 / -1.9 | -6.2 / +0.7 ns | -6.7 / **+3.4** | -5.5 / -0.1 ns |
| r3 | -0.7 / -1.9 ns | -6.2 / -5.3 | -6.7 / -4.1 | -7.9 / -3.1 | -6.7 / -0.8 ns | -7.4 / -1.0 ns | -6.3 / -2.3 |

Both win on both metrics at 10-55 deg again (replicates the second final test); DISTS better for 18/20 people.
Filtered (no checkerboard detail) gives the same bands. SemFace is behind GAGAvatar in every band.

**HDTF test (20 unseen speakers, ordinary interview video, almost all within 25 deg), % vs GAGAvatar:**

| | 0-10 | 10-25 (6 speakers) | all |
|---|---|---|---|
| SemFace | +2.2 / +3.4 | +3.0 / +2.3 ns | +2.2 / +3.3 |
| r6 + anchor (= r7a) | +8.9 / +7.6 | +7.2 / +9.8 | **+8.7 / +7.3** |
| r3 | +18.1 / +21.7 | +14.1 / +24.0 | +18.0 / +21.4 |

**On ordinary video we lose to GAGAvatar clearly** (DISTS better for only 3/20 speakers), and to SemFace.

**Diagnostic, validation speakers only (4 HDTF val speakers, same bench measure, not a test):**
r7 checkpoints that the rule rejected, % vs GAGAvatar, all yaws:

| | DISTS | LPIPS | DISTS better |
|---|---|---|---|
| r6 + anchor (step 0) | +6.1 [+0.1, +10.7] | +2.7 ns | 1/4 |
| r7 step 2000 | -2.7 ns | -12.6 [-21.0, -4.1] | 2/4 |
| r7 step 4000 | -7.0 [-14.0, -1.0] | -17.9 [-25.8, -9.9] | 4/4 |
| r7 step 6000 | -7.2 [-13.8, -1.6] | -18.2 [-26.5, -10.3] | 4/4 |

So the HDTF fine-tune works on HDTF-style video (4 speakers only); the selection rule discarded it.
The final checkpoint costs about 1.4 points on the studio validation. Not yet tested on test people.
Disk: about 33 GB of new data (ava256 17 G, hdtf_realft 5.4 G, hdtf benches 10.5 G).

### r7f: r7's final checkpoint, scored once on both tests (23 Dec, FINAL_PROTOCOL.md addendum (c))

r7f = `lite_runs/realft/r7/final.pt` (step 6000, sha1 ed1ae04d0e6a) + anchor. **Chosen on the 4 HDTF val speakers
after seeing that r7a = r6a lost on the HDTF test: state this wherever r7f is quoted.** No other checkpoint was tried.
Reports: `files/hdtf-bench/hdtf_test_r7f_report.txt`, `hdtf_test_r7f_vs_r6a.txt`, `files/multiview-bench/final3_r7f_report.txt`.

**HDTF test (20 speakers), % vs GAGAvatar, DISTS / LPIPS [95% CI]:**

| | 0-10 | 10-25 (6 speakers) | all |
|---|---|---|---|
| r7f | **-3.4 [-6.2, -0.5] / -11.9 [-17.2, -7.3]** | -1.3 ns / -5.7 ns | **-3.4 [-6.2, -0.5] / -11.9 [-16.9, -7.2]** |
| r6 + anchor | +8.9 / +7.6 | +7.2 / +9.8 | +8.7 / +7.3 |
| SemFace | +2.2 / +3.4 | +3.0 / +2.3 ns | +2.2 / +3.3 |

DISTS better for 14/20 speakers. r7f vs r6a: -11.1 / -17.9, better for 20/20.

**Third studio set (20 people), r7f vs GAGAvatar as rendered:**
dists -0.6 ns, -4.9, -4.8, -6.1, -5.5, -6.4 | all -5.1 [-6.5, -3.7], better 19/20;
lpips -2.3, -4.5, -2.4, -1.7, +1.0 ns, +3.7 | all +0.1 ns.
Wins both metrics at 10-55 deg (filtered: 10-40). Beats SemFace at 0-55 on both.
r7f vs r6a on studio: within about 1% everywhere (+1.2 / +0.5 worse at 25-40).

**So r7f is the first single model that beats GAGAvatar on both studio side views (10-55 deg) and ordinary
frontal video (HDTF, 0-10 deg and overall).** Limits: post-hoc checkpoint choice; one seed; HDTF is interviews,
not webcams, and nearly all within 25 deg; no unseen HDTF speakers remain for a fresh check (the 14 left went into
r7's training), so a clean replication needs new recordings.

### Standard benchmarks: what the field uses, and what we can report (23 Dec)

GAGAvatar (and GPAvatar, Portrait4D-v2, LAM, OMG-Avatar) report self-reenactment PSNR/SSIM/LPIPS/CSIM/AED/APD/AKD and
cross-reenactment CSIM/AED/APD on (1) the VFHQ test split (100 videos, 50 frames each) and (2) OTAvatar's HDTF test
split (19 videos, 100 frames each), backgrounds removed, 512 px.

- **The standard HDTF split is not usable for us.** OTAvatar's list (`files/hdtf-bench/otavatar_hdtf_test_list.txt`,
  from its released dataset folder) has 19 speakers: 17 were in the base student's / SemFace's GAGAvatar-render training
  set, 18 in r7's real-frame training, and the 19th (TomPrice) is not in our HDTF copy. GAGAvatar never saw HDTF, so
  scores there would favour us unfairly. Our own HDTF split (20 never-seen speakers) stays the HDTF test.
- **VFHQ test-only use approved by the user on 23 Dec.** VFHQ-Test (100 clips, 2.37 GB) is on Baidu Netdisk only;
  the user downloads it. GAGAvatar trained on VFHQ, so this is its home ground.
- **Standard metrics added** (`files/hdtf-bench/std_score.py`). Ground truth is aligned to each arm's own render by
  a similarity on rigid landmarks (our driving signal has head rotation only, so head lean/shift is removed for every
  arm). AED/APD use EMICA (GAGAvatar_track), not the papers' BFM estimator, so they are not on the papers' scale.
  CSIM uses insightface buffalo_l (w600k_r50), downloaded 23 Dec with the user's OK.

### Standard metrics on our HDTF test (20 unseen speakers, 100 frames each, 23 Dec 2026)

Script `files/hdtf-bench/std_score.py`, output `files/hdtf-bench/std_hdtf_test.json`.
Self-reenactment: first frame is the photo, the speaker's own video drives it.
Whole 512 px image with the background removed (MediaPipe selfie matte), so hair,
neck and clothes count, unlike our DISTS/LPIPS face-crop test. Mean over speakers.

| model | PSNR↑ | SSIM↑ | LPIPS↓ | CSIM↑ | AED↓ | APD↓ | AKD↓ |
|---|---|---|---|---|---|---|---|
| GAGAvatar | 22.92 | 0.822 | 0.165 | 0.900 | 0.227 | 0.0195 | 4.82 |
| SemFace | 22.93 | 0.824 | 0.171 | 0.897 | 0.210 | 0.0200 | 4.86 |
| r3 | 22.56 | 0.735 | 0.201 | 0.838 | 0.214 | 0.0217 | 4.79 |
| r6 + anchor | 22.83 | 0.799 | 0.194 | 0.830 | 0.217 | 0.0217 | 4.68 |
| **r7f** | **23.30** | 0.820 | 0.178 | **0.902** | **0.180** | **0.0179** | **4.16** |

r7f vs GAGAvatar, % with 95% CI over speakers: PSNR +1.6 [+0.8, +2.5] better;
SSIM −0.3 ns; LPIPS +8.1 [+4.5, +11.9] worse; CSIM +0.2 ns; AED −20.6 [−26.7, −13.7]
better; APD −8.5 [−16.3, +0.7] ns; AKD −13.7 [−17.4, −9.7] better.
SemFace vs GAGAvatar: level everywhere except LPIPS +3.4 worse and AED −7.4 better.
r3 and r6 lose on SSIM, LPIPS and CSIM.

Reading: r7f follows expression and landmarks clearly better than GAGAvatar and keeps
identity level. Whole-image LPIPS is worse even though face-crop LPIPS was −11.9% better,
so the loss sits outside the face (hair, neck, clothes, edges).

Differences from the papers' protocol, to state wherever quoted:
- Our driving signal has head rotation but no translation, so each real frame is
  aligned to each model's own render by a per-frame similarity on 18 rigid MediaPipe
  points (same for every model; fit error about 1.3–1.8 px).
- AED/APD use EMICA (shipped with GAGAvatar's tracker), not the papers' BFM-based
  estimator, so they rank our models but are not on the papers' scale.
- Our own 20-speaker split, not OTAvatar's (18 of its 19 speakers are in our training data).

### Cross-reenactment on the HDTF test speakers (23 Dec 2026)

`files/hdtf-bench/make_cross.py` builds 20 pairs: speaker A's photo driven by speaker B's video (sorted names,
B = next, cyclic), 100 frames each. Scored by `cross_score.py`: CSIM vs A's photo, and AED/APD (EMICA, not the
papers' scale) vs B's real frame. Output `files/hdtf-bench/cross_hdtf_test.json`.

| model | CSIM↑ | AED↓ | APD↓ |
|---|---|---|---|
| GAGAvatar | 0.869 | 0.299 | 0.0316 |
| SemFace | 0.874 | 0.303 | 0.0314 |
| r6 + anchor | 0.814 | 0.315 | 0.0299 |
| **r7f** | **0.884** | 0.291 | 0.0291 |

r7f vs GAGAvatar: CSIM +1.7% [+0.5, +3.2] better; AED −2.5% ns; APD −8.0% [−15.8, +0.5] ns.
r6 loses identity (CSIM −6.3%). SemFace is level with GAGAvatar.

### r8: whole-frame real loss (23 Dec 2026) — rejected by its fixed rule

r8 = r7f + one term (`--w-full 1.0`): the real-frame loss on the whole aligned frame above the chin, background
black (`tools/prep_hdtf_full.py`, 15,005 targets, none dropped). Run with `--accum 2 --avatars-on-cpu` because both
GPUs were shared (FINAL_PROTOCOL addendum (d) and its note). Validation only (4 HDTF + 2 studio val people):

| step | studio head DISTS vs GAGA | HDTF head DISTS vs GAGA | HDTF whole-frame LPIPS vs GAGA |
|---|---|---|---|
| 0 (= r7f) | −11.9% | −4.8% | +20.1% |
| 500 | −12.4% | −3.6% | −2.4% |
| 3500 | −11.2% | −1.7% | −2.2% |
| 6000 | −10.6% | −3.5% | −1.4% |

The whole-frame gap closed (+20% -> about level) within 500 steps, but HDTF head DISTS lost 1.2–4.6 points at every
step, more than the 1.0 the rule allows, so the rule chose step 0 (= r7f). Not overridden; r8 was not tested.
Likely cause: the whole frame is supervised at 256 px, so the face also gets a coarser target than the head-crop
loss gives it. r9 tests that (addendum (e)).

## r9: real loss on the area outside the head (23 Dec 2026)

r9 = r8 + `--full-outside 6` (protocol addendum (e)). Fixed rule chose step 3500 (sha1 e8a3a9b6149d).
Val: HDTF whole-frame LPIPS vs GAGA +20.1% (r7f) -> -1.3%; HDTF head DISTS -4.8 -> -4.9; studio head DISTS -11.9 -> -12.4.

HDTF test (20 speakers, SECOND LOOK — these speakers already scored r7f), % vs GAGAvatar [95% CI over speakers]:
- Face crop: r9 DISTS -4.2 [-7.1,-1.5], LPIPS -12.4 [-17.3,-7.5], DISTS better 15/20 (r7f: -3.4 / -11.9, 14/20).
- Standard whole-image: PSNR +1.1 better; SSIM +0.3 ns; LPIPS -0.2 ns (r7f was +8.1 worse); CSIM -0.6 ns; AED -19.5 better; APD -9.4 ns; AKD -12.9 better.
- Cross-reenactment (20 pairs): CSIM +0.9 ns; AED -3.0 ns; APD -7.6 [-14.2,-0.7] better.
- r9 is worse than GAGAvatar on no metric. Whole-image LPIPS is level, not a win.
Files: files/hdtf-bench/{hdtf_test_r9_report.txt, std_hdtf_test_r9.txt, cross_hdtf_test_r9.txt}. Studio final3 scoring follows.
Studio final3 (20 new people, SECOND LOOK — already scored r7f), % vs GAGAvatar, DISTS / LPIPS [95% CI over people]:
| yaw | r7f | r9 |
|---|---|---|
| 0-10 | -0.6 ns / -2.3 | +0.0 ns / -1.6 ns |
| 10-25 | -4.9 / -4.5 | -4.4 / -4.2 |
| 25-40 | -4.8 / -2.4 | -4.3 / -2.4 |
| 40-55 | -6.1 / -1.7 | -5.2 / -1.4 ns |
| 55-70 | -5.5 / +1.0 ns | -4.7 / +1.4 ns |
| 70-95 | -6.2 / +3.6 worse | -5.3 / +4.0 worse |
| all | -5.1 (19/20) / +0.2 ns | -4.4 (18/20) / +0.6 ns |
r9 gives back about 0.5-1 DISTS point on studio vs r7f; same pattern (DISTS wins 10-95, LPIPS worse at 70-95). Scores: files/multiview-bench/scores_final3_r9.json.

## Probe: tune the refiner on the one enrolment photo — REFUTED (24 Dec 2026)

tools/probe_enrol_tune.py, r9 chosen.pt, 4 HDTF validation speakers only (no test person), lr 2e-5, LPIPS-VGG + L1
against GAGAvatar's tracked, matted enrolment photo at its own camera. Head-crop DISTS vs GAGA on the speaker's
real frames, step 0 -> 25 -> 200: AdamSchiff -9.4 -> +3.2 -> +3.0; ChrisVanHollen -4.0 -> +0.7 -> +3.0;
Radio38 -1.3 -> -0.8 -> +0.1; Radio50 -9.6 -> +11.6 -> +16.2. Worse for all 4, within 25 steps.
Why: the untuned render already matches the photo (enrolment LPIPS 0.02-0.06), so the photo has almost nothing
left to teach; tuning to it only overfits one pose and expression. Not pursued (no protocol entry, no test use).
Files: files/hdtf-bench/probe_enrol/.

## r10: r9 + 147 more studio training people (24 Dec 2026)

Protocol addendum (f). 178 studio people (31 before; ZKN852 failed to fetch). Prep lane 1 died on GPU 0 out of memory
(another user's job) at 05:52; I stopped my chain and resumed in 5 lanes (r10_chain_b.sh); nothing else changed.
Rule chose step 3500 (sha1 b1f0580dc9c6). Val: studio head DISTS -11.5, HDTF head DISTS -8.5 (r9: -4.9), full -0.8%.

Studio final3 (20 people, SECOND LOOK), % vs GAGAvatar DISTS / LPIPS [95% CI]:
| yaw | r9 | r10 |
|---|---|---|
| 0-10 | +0.0 ns / -1.6 ns | -2.4 / -4.3 |
| 10-25 | -4.4 / -4.2 | -6.8 / -5.6 |
| 25-40 | -4.3 / -2.4 | -6.5 / -4.2 |
| 40-55 | -5.2 / -1.4 ns | -7.4 / -2.8 |
| 55-70 | -4.7 / +1.4 ns | -6.5 / +0.0 ns |
| 70-95 | -5.3 / +4.0 worse | -6.2 / +3.2 worse |
| all | -4.4 (18/20) / +0.6 ns | -6.1 (20/20) / -0.8 ns |
HDTF test (SECOND LOOK): face DISTS -4.3 / LPIPS -12.4 (16/20; r9 -4.2 / -12.4). Standard: PSNR +1.3 better, SSIM +0.4 ns,
LPIPS +0.1 ns, CSIM -0.2 ns, AED -20.9 better, APD -6.5 ns, AKD -14.1 better. Cross: CSIM +1.1 ns, AED -3.9 ns, APD -8.0 better.
More studio people helped studio at every angle (first frontal win, both metrics) and left HDTF unchanged. Still losing
LPIPS at 70-95 deg (+3.2). Files: files/hdtf-bench/*_r10*, files/multiview-bench/scores_final3_r10.json.

## Laptop speed: RTX 4050 Laptop GPU (25 Dec 2026)

The user's ASUS TUF A16 (RTX 4050 Laptop, 6 GB, driver 621.47, Windows 11, torch 2.8.0+cu128, fp16),
plugged in, performance mode. `tools/kit4050/bench_4050.py`: 300 frames per arm after 30 warm-up,
arms interleaved per frame with the order rotated, per-stage sync. Same identity (HDTF val speaker
AdamSchiff), same driving frames for every arm, 512 px. First timing of this project on a consumer laptop.

| arm | splat ms | refiner ms | total median | P95 | fps (median) | x GAGAvatar (P95) |
|---|---|---|---|---|---|---|
| GAGAvatar | 5.43 | 30.17 | 35.62 | 37.47 | 28.1 | 1.00 |
| SemFace | 5.72 | 4.12 | 9.87 | 10.74 | 101.3 | 3.49 |
| **ours r10** | 4.93 | 4.48 | **9.45** | **10.26** | **105.8** | **3.65** |
| full splat only | 5.56 | 0 | 5.56 | 6.17 | 180.0 | 6.07 |
| sparse splat only | 4.80 | 0 | 4.80 | 5.59 | 208.5 | 6.71 |

- r10 is 3.65x GAGAvatar at P95 on the laptop (server Quadro: ~3.5x), and over 100 fps, so the 2x and
  20 fps floors both clear with wide margin. GAGAvatar itself runs 28 fps here, also above 20 fps.
- Renderer only: tracking, MediaPipe and JPEG are not included. One run, one laptop.
- The r10 copy in the kit was re-saved with Linux Path objects in its metadata turned into strings
  (Windows cannot unpickle PosixPath); all 64 tensors identical to chosen.pt (sha1 b1f0580d...).
- Not yet measured: the RTX 2050 (the original target).

## RealFT Call: faces drawn on the receiving laptop (25 Dec 2026)

`callapp/local_renderer.py` + server/page changes. Once per person the receiver gets an avatar package (tracked photo
as 16-bit PNG + shape, camera, pose calibration: 0.61-0.66 MB); then only motion packets reach it.
Headless check (`callapp/localtest.py`, my_video.mp4 150 frames and matric_comparison.mp4 200 frames, server Quadro):
- receiver traffic while streaming: 95 B per frame, 19.0 kbps; server-drawn video to it: 0 B
- local vs server drawing of the same motion: mean abs diff 0.07 and 0.06 /255, PSNR median 58.2 and 59.2 dB
- motion sent -> face drawn locally: median 40-41 ms, p95 61-62 ms (no network in the loop)
- head built on the receiver in 3.5 s from the package (vs ~60 s tracking, which stays on the server)
Kit copy checked the same way importing only kit files. Pending: the real laptop + browser run.

## RealFT Call: faces drawn on the laptop, real browser (25 Dec 2026)

User's RTX 4050 laptop, Chrome, one person in the room (self tile), through the university server.
After fixing the page's motion-send rule (it sent on every 3rd 60 Hz refresh, i.e. 20 fps):
**24 fps on screen, send 18.6 kbps, receive 19.0 kbps (motion only, no video stream), 25.1 ms per
face on the laptop, round trip 134 ms.** Before the fix: 17 fps, 29.3 ms, 163 ms. One run, one person;
round trip includes the laptop-server-laptop network path. Details: callapp/README.md.

## Ordinary phone video: test1.mp4 (25 Dec 2026)

The user's own 15 s phone selfie (720x1280, 29.2 fps, 444 frames, near-frontal, talking; |yaw| < 10 deg throughout).
Same pipeline as the HDTF/VFHQ tests (files/realvid/run_clip.sh): all frames, frame 0 = the photo, the video drives
every arm, each render scored against the real frame at the same instant. One person, one clip: a realism check,
not a benchmark; the person has been in earlier clips of this project (never in training).

Face area (video_check.py, every 2nd frame after the first 25 = 210 frames; re-run on ALL 443 frames: r10 +0.0 [-1.8,+1.9] /
-5.6 [-8.4,-2.5], r9 -0.9 / -4.3, SemFace +15.5 / +16.5 -- same result, files/realvid/test1_videocheck_allframes.txt.
The 210-frame run: % vs GAGAvatar, DISTS / LPIPS, 95% CI block bootstrap over time):
  r10 -0.1 [-1.8,+1.5] / -5.9 [-8.9,-2.6]   r9 -0.9 [-3.2,+1.4] / -4.6 [-7.5,-1.2]   SemFace +15.4 / +16.3 (worse)
Whole image, standard scores (std_score.py, 443 frames; one speaker so no CI):
  arm        PSNR    SSIM   LPIPS   CSIM    AED     APD     AKD
  GAGAvatar  23.34  0.884  0.160  0.935  0.137  0.0092  4.75
  SemFace    23.28  0.881  0.171  0.912  0.124  0.0135  5.22
  r9         23.40  0.880  0.177  0.907  0.133  0.0099  4.52
  r10        23.61  0.882  0.173  0.908  0.113  0.0119  4.57
r10 vs GAGAvatar: better PSNR (+1.2%), expression error (-18%), landmarks (-3.9%), face LPIPS (-5.9%); level face DISTS;
worse whole-image LPIPS (+8.3%), identity (-2.9%) and pose error (+29%, but on a near-still head: 0.0119 vs 0.0092 rad).
Same pattern as HDTF before r9: the loss is outside the face (hair, neck, clothes) and in identity.
Files: files/realvid/test1_*.txt, std_test1.json; bench /home/pasindu/realvid_bench/test1.

## VFHQ-Test (public 50-clip release), GAGAvatar's 50-frame protocol (25 Dec 2026)

FINAL_PROTOCOL addenda (g)/(h). 49 of 50 clips (1 left out for all arms: no face on frame 0); one clip per person,
so 49 people; frame 0 = the photo, 49 frames drive. Models frozen and sha-checked (r10 b1f0580d, r9 e8a3a9b6).
NOTE: GAGAvatar was TRAINED on VFHQ (train split; these test people are different), so this is its home ground.
The public test package holds 50 clips, not the 100 videos of GAGAvatar's paper: compare arms side by side here,
never against the numbers printed in their Table 1.

Face area (hdtf_score.py, % vs GAGAvatar, DISTS / LPIPS, 95% CI over people):
  all yaw, 49 people:  r10 +2.1 [+0.5,+3.7] / +0.1 ns     r9 +2.5 / +0.1 ns     SemFace +5.2 / +5.7
  0-10 deg (11):  r10 -0.2 ns / -1.8 ns    10-25 (25): r10 +0.7 ns / -0.4 ns    25-90 (15): r10 +2.9 [+0.1,+6.0] / +0.1 ns
Standard scores, whole image (std_score.py, 49 people):
  arm        PSNR    SSIM   LPIPS   CSIM    AED     APD     AKD
  GAGAvatar  19.84  0.780  0.199  0.858  0.195  0.0310  5.38
  SemFace    19.91  0.782  0.208  0.858  0.186  0.0308  5.35
  r9         19.83  0.774  0.214  0.847  0.165  0.0297  5.08
  r10        19.90  0.776  0.212  0.851  0.164  0.0300  5.04
  r10 vs GAGAvatar: expression -15.8% and landmarks -6.4% BETTER; SSIM -0.5% and LPIPS +6.5% WORSE; PSNR, identity,
  pose not shown either way.
Cross-reenactment (49 pairs): r10 identity +5.5% [+3.5,+8.0] BETTER; expression, pose not shown.

Verdict: on GAGAvatar's own data r10 does NOT beat it on image quality (face DISTS 2% worse, whole-image LPIPS 6.5%
worse, worst at 25-90 deg); it does beat it on expression, landmarks and cross-identity likeness. Same split as on
HDTF/test1: motion and expression accuracy are ours, texture/appearance is GAGAvatar's.

## FID and FVD (video realism), 25 Dec 2026

tools/fvd_score.py, face-aligned masked crops (as video_check.py) of the real video and each arm. FID: Inception-v3
pool3 (pytorch-fid weights) on every usable frame. FVD: Kinetics-400 I3D logits on non-overlapping 16-frame windows.
Lower is better; % vs GAGAvatar with bootstrap CI (over people when >= 2 benches, else over frames/windows).

test1.mp4 (one clip, indicative only): FID r10 52.7 vs GAGAvatar 55.4 = -4.8% [-5.9,-3.6] BETTER;
  FVD r10 150.8 vs 83.7 = +80.1% [+65.3,+90.1] WORSE (27 windows). SemFace FID +16.1%, FVD +61.0%.
HDTF 20 test speakers (830 windows): FVD GAGAvatar 67.0, SemFace 78.7 (+17.5% [+0.1,+33.8]), r9 94.1 (+40.5%
  [+10.0,+53.5]), r10 97.7 (+45.9% [+17.0,+57.6]) WORSE.
Reading: single frames are as realistic as GAGAvatar's or more (FID), but the video is not (FVD). On test1 the mouth
changes between frames 1.07 (aligned-crop mean |diff|) for r10 against 1.68 for GAGAvatar and 2.38 real; the splat's
own coarse RGB gives 0.60 for both sparse and full splats, so the flattening is in the refiner. -> r11 (addendum (i)).

### VFHQ FID (26 Dec 2026, 49 clips, 2,401 frames; tools/fvd_score.py, same face crops as FVD)

| arm | FID | vs GAGAvatar [95% CI over people] |
|---|---|---|
| GAGAvatar | 34.00 | |
| SemFace | 38.49 | +13.2% [+7.0, +17.6] worse |
| r9 | 36.00 | +5.9% [+0.8, +11.3] worse |
| r10 | 35.81 | +5.3% [+0.2, +10.3] worse |

On test1 r10's FID was 4.8% BETTER; on VFHQ (GAGAvatar's own kind of footage) it is 5% worse, narrowly. Note on the
CIs of the raw FID/FVD values (not the % ones): resampling people with repeats leaves fewer distinct faces, which
raises a Frechet distance, so those bootstrap intervals sit above the point value. Only the % difference CIs are used
for verdicts. The Frechet code was also changed on 26 Dec from an N x N SVD to d x d covariances (identical result to
12 digits, far faster on many frames).

### r11: r10 + temporal pair loss (`--w-pair 4.0`), 26 Dec 2026, REJECTED

FINAL_PROTOCOL addendum (i). Development sets only (HDTF 20 speakers + phone clip test1; VFHQ not used).

| | r10 | r11 |
|---|---|---|
| scoreboard losses on HDTF + test1 (same 22 scores) | 7 | 9 |
| HDTF FVD vs GAGAvatar | +45.9% | +52.2% |
| HDTF FID vs GAGAvatar | +12.4% | +21.7% |
| test1 FVD | +80.1% | +70.2% |
| test1 mouth motion (real 2.38, GAGAvatar 1.68) | 1.07 | 1.03 |

The pair loss did not raise mouth motion and made HDTF worse. Not promoted.

**Where the mouth motion goes (test1, mean |frame change| in the mouth box):** raw splat 0.60 (full and 50k sparse
alike), so the refiner draws most of the mouth change. GAGAvatar's refiner 1.68, SemFace 1.34, our pure-distilled
`sparse50k_b5` 1.32, r10's starting point 1.13, r10 1.07, r12 (wide5) 1.16. Each round of real-frame fine-tuning
flattened mouth motion further. **But FVD does not follow mouth motion:** test1 FVD vs GAGAvatar is +90.6% for
`sparse50k_b5`, +88.8% r10 start, +80.1% r10, while SemFace (full splat) is +61.0%. So the FVD gap is not the mouth
flattening; a frozen-frame FVD probe is checking whether FVD is judging appearance rather than motion.

### r12 (wide5 refiner) and the frozen-frame FVD probe, 26 Dec 2026

**r12** (r10 grown to wide5, 8.0 M, addendum (j)): 7 losses on the shared 22 HDTF + test1 scores, same as r10.
Slightly better on HDTF (FVD +40.7% vs +45.9%, FID +9.0% vs +12.4%, SSIM now a win) but not a step change. Kept as a
candidate, not promoted.

**FVD probe** (HDTF 20 speakers, 830 windows, % vs GAGAvatar, 95% CI over speakers):

| windows | SemFace | r10 | r12 |
|---|---|---|---|
| normal | +17.5 [+0.5, +34.7] | +45.9 [+17.0, +59.0] | +40.7 [+10.3, +54.5] |
| static (middle frame x16) | +26.1 [+6.8, +37.7] | +22.7 [+0.5, +39.3] | +21.6 ns |
| shuffled (same frames, random order) | +20.4 [+6.1, +32.5] | +43.1 [+17.1, +56.2] | +35.1 [+8.5, +47.9] |

Per-frame appearance (static) is the same for ours and SemFace; the extra gap appears only when the frames vary,
and survives shuffling, so it is frame-to-frame variation (flicker) rather than wrong motion order. Suspect: the hard
cut-out of `:anchor` (binary splat coverage, dilated 9 px), which SemFace does not use. Tested by `anchor_probe.sh`
(r10 with a soft cut-out `:anchorsoft`, and colour gain only `:gain`); r13 (addendum (k)) runs in parallel.

**Cut-out refuted (anchor_probe, 26 Dec 09:41):** r10 with the hard cut-out, a soft one, or none: HDTF FVD +45.9 / +45.8 /
+46.0%, test1 +80.1 / +80.4 / +79.9%. The cut-out has no effect on FVD.

**Flicker refuted, under-animation found (test1, `files/realvid/flicker.py`, face-aligned crops):**

| | coarse change lf | fine change hf | acceleration | mouth motion |
|---|---|---|---|---|
| real | 0.386 | 0.448 | 0.972 | 2.38 |
| GAGAvatar | 0.238 | 0.214 | 0.475 | 1.68 |
| SemFace (full splat, distilled) | 0.211 | 0.201 | 0.441 | 1.34 |
| sparse50k_b5 (sparse, distilled) | 0.214 | 0.191 | 0.433 | 1.32 |
| r10 (b5 + real-frame fine-tuning) | 0.160 | 0.177 | 0.354 | 1.07 |
| raw splat, full / sparse | 0.114 / 0.112 | 0.145 / 0.143 | 0.267 / 0.264 | 0.60 / 0.59 |

Our refiners change LESS between frames than GAGAvatar, never more: no flicker. The distilled refiners move about as much
as SemFace; real-frame fine-tuning cut coarse change by a quarter. Working hypothesis: the real target frame never matches
the tracked driving exactly, so the real-frame loss is minimised by an averaged expression (regression to the mean), which
damps motion, which FVD penalises. Raw splats: FVD +39.5% (full) / +50.3% (sparse) on test1, so the sparse splat costs
about 10 points of FVD by itself. `b5_probe.sh` scores sparse50k_b5 on HDTF to check the hypothesis on 20 speakers.

**Under-animation REFUTED as the FVD cause (b5_probe, HDTF 20 speakers, 26 Dec 11:12):** sparse50k_b5, the pure-distilled
sparse refiner with SemFace-like motion (flicker.py on 4 speakers: coarse change within ~5% of SemFace, r10 20-25% lower),
scores HDTF FVD +46.6% [+19.7, +62.4] vs GAGAvatar, the same as r10's +45.9%; SemFace +17.5%. So damping is not what FVD
penalises. What b5 and r10 share and SemFace lacks is the 50k sparse splat (and b5's distillation run). Real-frame
fine-tuning, meanwhile, is what gives r10 its FID: b5 +45.2% -> r10 +12.4%. r13 (full splat) tests the sparse splat.
r14 (`--dyn-teacher`, addendum (l)) was launched on the refuted hypothesis; it still tests mouth motion, but its FVD
motivation is gone.

**r13 HDTF FVD/FID (26 Dec ~12:00):** FVD +18.5% [-6.5, +31.4] (level; r10 +45.9% loss, SemFace +17.5%), FID +3.9%
[-3.3, +10.1] (level; r10 +12.4% loss). The full splat removes the FVD loss on HDTF: the 50k sparse splat was the cause.
Soft vs hard cut-out identical again (r13s). test1 (one clip): FVD +75.1% (r10 +80.1%), FID +3.6% (r10 -4.8%).

**r14 mask check (step 0, `r14/dyn_debug.jpg`):** the expression region covers both eyes and the mouth, 10.6% of the
head crop. Alignment-accepted samples (HDTF 81%, Ava-256 44%; the rest carry zero real-frame weight) overlay GAGAvatar's
render cleanly (`align_check.jpg`, 3 random samples). The overlay also shows the **driving signal under-reports mouth
opening**: a real open mouth where GAGAvatar, driven by the tracked expression, barely opens. This damps every arm
equally (all share drive.npz) and is why even GAGAvatar reaches only ~70% of real mouth motion on test1; better
expression capture on the sender side is a separate lever for every real-frame metric.

### r13: SemFace's refiner on the FULL splat + r10's real-frame recipe, 26 Dec 2026 (addendum (k)) -- NEW BEST

HDTF 20 speakers vs GAGAvatar (95% CI over speakers): **9 wins, 0 losses, 2 level.** Face DISTS -8.0% WIN / LPIPS
-18.0% WIN (r10 -4.3 / -12.4), whole-image LPIPS -5.7% WIN, PSNR +1.3, SSIM +0.6, CSIM +1.9, AED -25.0, APD -9.2,
AKD -14.2 (all WIN), FID +3.9% [-3.3, +10.1] level (r10 +12.4 loss), FVD +18.5% [-6.5, +31.4] level (r10 +45.9 loss).

test1 (one phone clip): losses are whole-image LPIPS +1.2% [+0.7, +2.1], APD +21.9% [+16.4, +28.0], FID +3.6%,
FVD +75.1%. The APD excess is spread evenly over the clip (+2% to +34% in every 50-frame range), not at large turns;
SemFace has it too (+47%), r13 wins APD on HDTF. Scoreboard on the shared 22 scores: **r13 4 losses, r10 7, r12 7.**
Soft cut-out (r13s) identical within noise. Speed: same base5 refiner on the full splat as SemFace = 9.87 ms on the
RTX 4050 (SemFace measured), r10 9.45 ms; to be re-measured with r13's own weights.

**Scoreboard fix (26 Dec):** `std_score.py` on ONE clip produced a degenerate CI (bootstrap over one speaker = the point
value), so the scoreboard counted any difference as WIN/LOSS (e.g. r13's CSIM -0.0% as a loss). It now uses a bootstrap
over blocks of 16 consecutive frames for a single clip (video_check already did). test1 re-scored for all arms
(`files/realvid/std_test1_blockci.json`): r13's SSIM and CSIM become level; r10's test1 verdicts are unchanged.

**r13 cross-reenactment (HDTF 20 pairs):** CSIM +3.3% [+2.1, +4.6], AED -7.0% [-12.1, -2.4], APD -9.4% [-15.7, -2.9],
all WIN (r10: APD only). r13 on HDTF: 12 wins, 0 losses, 2 level.

### r14: r13 + `--dyn-teacher`, test1 (26 Dec, addendum (l)); HDTF pending

Motion restored: mouth 1.37 (r13 1.13, SemFace 1.34, GAGAvatar 1.68), coarse change 0.211 (= SemFace), FVD +65.6%
(r13 +75.1%). But appearance regressed across the board: FID +32.0% (r13 +3.6%), PSNR -2.7%, SSIM -1.4%, LPIPS +6.9%,
CSIM -2.1%, APD +36.8%, AKD +4.9% worse. Frames show paler, greyer faces and haze around the eyes: compositing
GAGAvatar's pixels into the real-frame target shifts the head's colour. Likely rejected.

**r14 REJECTED (HDTF in, 26 Dec 15:07):** scoreboard 4 wins / 13 losses on 22 scores (r13: 4 losses on the same).
HDTF: face DISTS/LPIPS +0.6 / +2.5 (level; r13 -8.0 / -18.0 WIN), CSIM -0.7 LOSS, FID +13.3 LOSS, FVD +13.0 LOSS
(r13 level on both). Pasting the teacher into the real-frame target in the mouth/eye region costs far more appearance
than the motion it restores. If motion is revisited, do it without compositing targets (e.g. a teacher-weighted loss
term on the region, not a pasted target), and check colour first.

### r15 = NEW BEST (26 Dec 2026, ALLDONE 18:49)

r15 = r13 grown to wide5 (8.0 M params) + r13's recipe, step 6000 (FINAL_PROTOCOL addendum (m)). Width is confounded with
6000 extra steps. Scoreboard: **19 wins, 2 losses, 4 level over 25 scores** (r13: 16 / 4 / 5).

| vs GAGAvatar | r13 HDTF | r15 HDTF | r13 test1 | r15 test1 |
|---|---|---|---|---|
| face DISTS | -8.0 WIN | -8.4 WIN | -0.4 ~ | -3.3 WIN |
| face LPIPS | -18.0 WIN | -18.3 WIN | -7.2 WIN | -8.1 WIN |
| whole LPIPS | -5.7 WIN | -6.0 WIN | +1.2 LOSS | -0.3 ~ |
| SSIM | +0.6 WIN | +0.8 WIN | -0.1 ~ | +0.1 WIN |
| CSIM | +1.9 WIN | +1.8 WIN | -0.0 ~ | +0.4 WIN |
| APD | -9.2 WIN | -9.3 WIN | +21.9 LOSS | +19.4 LOSS |
| FID | +3.9 ~ | +1.3 ~ | +3.6 LOSS | +0.7 ~ |
| FVD | +18.5 ~ | +16.6 ~ | +75.1 LOSS | +54.8 LOSS |
| cross x-csim / x-aed / x-apd | +3.3 / -7.0 / -9.4 WIN | +3.2 / -7.7 / -9.4 WIN | | |

PSNR, AED, AKD win everywhere for both. HDTF: no loss. Remaining losses: test1 APD and test1 FVD.

**test1 APD** is a small systematic offset (mean 0.0110 vs 0.0092, worse on 79% of frames, spread over the whole clip;
SemFace 0.0135). Not a pixel shift: phase correlation against the raw splat gives <0.4 px for every arm, inconsistent sign.

**test1 FVD probe** (normal / frozen-frame / shuffled windows, vs GAGAvatar; GAGAvatar itself ~84 on all three):

| arm | normal | frozen | shuffled |
|---|---|---|---|
| SemFace | +61.0 | +33.2 | +55.6 |
| r13 | +75.1 | +38.5 | +78.9 |
| r15 | +54.8 | +22.0 | +60.5 |
| raw full splat | +39.5 | -8.1 (ns) | +44.5 |

So on the phone clip about 60% of r15's FVD gap is temporal. motion_amp: whole-face change real 0.62, GAGAvatar 0.325,
r15 0.241; mouth 2.38 / 1.68 / 1.06. Next: r16 = r15 + `--w-tpair 8.0` (copy GAGAvatar's frame-to-frame change, not its
colour), addendum (n).

### r16 stopped at step 2000; r16b started (26 Dec 2026, 20:12)

r16 = r15 + `--w-tpair 8.0` (our frame-to-frame change must follow GAGAvatar's, full resolution). Validation 0-96
DISTS/LPIPS vs GAGAvatar, r16 vs r15 at the same step:

| step | r16 | r15 |
|---|---|---|
| 500 | -4.8 / -2.4 (full LPIPS +2.6) | -8.0 / -9.4 (-0.2) |
| 1000 | -1.8 / +0.7 (+7.9) | -10.0 / -10.0 (-1.7) |
| 2000 | -2.7 / -1.0 (+2.5) | -11.8 / -13.1 (-4.7) |

The change loss barely fell (0.0140 -> 0.0134): at full resolution it mostly asks for GAGAvatar's frame-to-frame
texture changes, which costs the real-frame look. Stopped, not scored. **r16b** = r15 + `--w-tpair 4.0 --tpair-pool 8`
(coarse motion only, 32x32 cells of the head crop), with a pre-set early stop: validation 0-96 DISTS above -8.0% at
step 2000 -> stop, not scored (FINAL_PROTOCOL addendum (o)).

### Call app: Model menu (26 Dec 2026)

RealFT Call now has a Model menu (r15 default, r13, r10, GAGAvatar). Laptop-drawn: per viewer; server-drawn: per room.
`localtest.py --model r15|r13|gagavatar`: server and laptop drawings of the same motion agree at 43 dB for each model.
On the server's Quadro RTX 5000 the local renderer's time per face, including the 512 px JPEG, was r15 21 ms, r10 21 ms,
GAGAvatar 54 ms (not the paper's speed measurement, which is bench_4050.py on the RTX 4050).

### r16b stopped at step 2000 (26 Dec 2026, 21:27): rule of addendum (o)

r15 + `--w-tpair 4.0 --tpair-pool 8` (match GAGAvatar's frame-to-frame change on 8x8 blocks only). VAL, 0-96, % vs GAGAvatar
(face DISTS / face LPIPS, then whole-image LPIPS):

| step | r16b | r15 |
|---|---|---|
| 500 | -6.7 / -7.4 (+1.4) | -8.0 / -9.4 (-0.2) |
| 1000 | -3.6 / -4.5 (+3.2) | -10.0 / -10.0 (-1.7) |
| 1500 | -6.5 / -7.4 (-0.7) | -7.2 / -9.2 (-4.0) |
| 2000 | **-6.0** / -6.9 (-1.3) | -11.8 / -13.1 (-4.7) |

Above the -8.0 limit, so it stopped itself and is not scored. The pair loss hardly fell (0.0092 at 500 and at 2000):
it fights the real-frame loss rather than being learned alongside it.

**Working explanation for all three failed motion runs (r14, r16, r16b):** the tracked expression is a noisy
measurement of the real face. Trained against real frames, the refiner learns the conditional mean, whose response to
the code is flatter (regression dilution). That is the best per-frame answer, so per-frame VAL rewards damped motion,
while FVD over whole clips penalises it. Next (addendum (p)): an inference-time expression gain for r15, chosen on the 4
HDTF VAL speakers, no training. VAL benches rebuilt in ~/hdtf_bench_val (deleted in the earlier disk clean-up).

### Expression gain on VAL (addendum (p), 26 Dec 2026 22:26): g = 1.3 kept

4 HDTF VAL speakers, 600 frames each. Motion = mean frame-to-frame change of the face crop (whole / mouth), summed over speakers:

| arm | motion whole | mouth | face DISTS | face LPIPS | FVD | FID |
|---|---|---|---|---|---|---|
| real | 5.09 | 25.77 | | | | |
| GAGAvatar | 3.69 | 19.95 | base | base | 137.4 | 41.2 |
| r15 | 2.74 | 13.94 | -11.4 | -25.4 | 145.7 (+6.1, ns) | 35.1 (-14.7) |
| r15 g1.15 | 2.85 | 14.72 | -11.8 | -25.0 | 131.9 (-4.0, ns) | 34.4 |
| **r15 g1.3** | 2.95 | 15.38 | -11.5 | -24.2 | **123.0 (-10.4, ns)** | 34.0 (-17.4) |
| r15 g1.5 | 3.09 | 16.31 | -10.5 | -22.7 | 115.1 (-16.2, ns) | 33.7 |

The gain raises motion and lowers FVD steadily, and FID improves too; per-frame scores barely move up to 1.3. Even at
1.5, our faces still move less than GAGAvatar's. g = 1.3 passes the pre-set rule (FVD 15.6% below g = 1.0, LPIPS only
1.2 points worse); 1.5 is excluded (LPIPS 2.7 points worse). Test scoring running (gain_test_chain.sh, G=1.3).

### Jaw gain on VAL (addendum (q), 27 Dec 2026 01:06): expression 1.3 + jaw 2.0 kept

| arm (4 HDTF VAL speakers) | motion whole / mouth | face DISTS | face LPIPS | FVD | FID |
|---|---|---|---|---|---|
| GAGAvatar | 3.69 / 19.95 | base | base | 137.4 | 41.2 |
| r15 | 2.74 / 13.94 | -11.4 | -25.4 | 145.7 | 35.1 |
| r15 g1.3 | 2.95 / 15.38 | -11.5 | -24.2 | 123.0 | 34.0 |
| r15 g1.3 + jaw 1.6 | 2.99 / 15.60 | -10.9 | -24.0 | 115.6 | 33.6 |
| **r15 g1.3 + jaw 2.0** | 3.05 / 16.10 | -10.0 | -23.5 | **111.0** | 33.4 |

Kept by the pre-set rule (FVD 9.8% below g1.3, inside the 2-point quality budget). Test scoring running.

### Phone VAL clip my_video2 (addendum (r)): first look

Same person as test1, different room and day. r15 vs GAGAvatar, one clip (CI over frames/windows):

| | r15 | r15 g1.3 |
|---|---|---|
| FVD | +16.8% [+2.9, +26.9] loss | +17.1% loss |
| FID | +16.8% loss | +16.8% loss |
| whole LPIPS | +2.5% loss | +2.8% loss |
| SSIM | -0.2% loss | -0.2% loss |
| APD (head pose) | **-9.0% win** | -9.2% win |
| CSIM / AED / AKD | +1.7 / -29.9 / -7.8, all wins | similar |
| motion whole / mouth | 0.437 / 1.785 (GAGAvatar 0.488 / 1.960, real 0.767 / 2.875) | 0.455 / 1.834 |

Two lessons. (1) test1's head-pose loss does not repeat here, so it is clip-specific, not a phone problem. (2) On this
clip the gap is appearance (FID, LPIPS), not motion; our motion is only 10% below GAGAvatar's here. Single-clip CIs
understate clip-to-clip spread, so one phone clip is weak evidence either way.

### Enrolment-time adaptation (addendum (s), 27 Dec 2026): rejected, but it moves the video scores

tools/enrol_adapt.py tunes a copy of r15 for N steps to reproduce the enrolment photo (the only image every method gets)
from the avatar at the photo's own codes, with a drift term on 8 other poses. 8.6 s (N=200) / 21 s (N=500) on the Quadro.

| % vs GAGAvatar | r15 | N=200 | N=500 |
|---|---|---|---|
| HDTF VAL face DISTS / LPIPS | -11.4 / -25.4 | -4.1 / +4.4 | -6.8 / -1.4 |
| HDTF VAL FVD / FID | +6.1 / -14.7 | -2.9 / -21.9 | -4.7 / -21.7 |
| my_video2 FVD | **+16.8 (loss)** | **-13.8 (win)** | -15.1 (win) |
| my_video2 FID | +16.8 | +11.0 | +13.8 |
| my_video2 whole LPIPS / APD | +2.5 / -9.0 | +13.9 / +34.7 | +13.9 / +13.6 |
| my_video2 CSIM | +1.7 | +3.7 | +3.1 |

Rejected by its pre-set rule (per-frame face scores must improve). The pattern is the perception-distortion trade: the
tuned refiner copies the photo's texture and shading onto every frame (phase correlation: no shift over 1 px), so video
and identity look more real (FVD, FID, CSIM) while each frame matches its real frame less well (LPIPS, DISTS, APD).
Follow-up (addendum (t)): a colour-only fit (no weights change) and a tighter adaptation (10x drift term, 16 poses).
On my_video2 the colour fit came out almost identity: r15's colour already matches the photo, the gap is texture.

### r15 + gain 1.3 on test (27 Dec 2026 02:01): no loss removed, r15 stays

Scoreboard: r15 19 wins / 2 losses / 4 level; **r15+gain1.3 18 / 2 / 5** (HDTF CSIM +1.8 WIN -> +0.6 level). The two
test1 losses stay (FVD +54.8 -> +48.2, APD +19.4 -> +18.8). HDTF FVD +16.6 -> -1.4 and FID +1.3 -> -3.0, both still
level. Fairness check: GAGAvatar with the same gain moves 1.6% on HDTF FVD and 3.6% on test1 FVD (both ns), so the gain
helps ours more than it helps GAGAvatar, but not enough to change any WIN/LOSS. Not adopted on its own; the jaw-gain
variant (addendum (q)) is still being scored.

### Safer enrolment variants (addendum (t), 27 Dec 02:44): both rejected; sharpness is not the phone gap

Colour-only fit: HDTF VAL face LPIPS -25.4 -> -23.8, my_video2 FID +16.8 -> +11.4 but whole LPIPS +2.5 -> +3.2 (fails).
Tight adaptation (10x drift): HDTF VAL face LPIPS -25.4 -> -8.0 (fails), though my_video2 FVD +16.8 -> -14.1 again.
**Sharpness probe** (band-pass energy on the head, enrolment photo vs our render at the photo's codes, x1e4):
my_video2 photo 1.00 / GAGAvatar 1.07 / r15 1.10; HDTF VAL photos 2.9-7.1 with r15 within -27..+19% of each. Phone
footage is 3-7x softer than HDTF, but r15 already matches each photo's sharpness at enrolment, so "too sharp for phone
video" is refuted as the cause of the phone FID gap.

### r17: a refiner that sees the enrolment photo (addendum (v), started 27 Dec 2026 02:53)

`lite/ref_refiner.py` RefRefiner wraps r15 with one 4-head cross-attention at encoder level 3 (32x32 tokens). Keys:
r15's own encoder features of the splat rendered at the photo's codes; values: a new small encoder of the aligned photo;
added through a zero-initialised projection, so it starts exactly at r15 (max |diff| 0 checked). +1.94 M params; on
the Quadro 5.0 -> 5.7 ms per frame (level 2, 64x64 tokens, cost 12.5 ms and was not used). Keys and values are computed
once at enrolment. Motivation: enrolment adaptation showed the photo holds the texture the phone clips miss, but copying
it per person costs per-frame accuracy; trained across people against real frames, the attention should learn where the
photo's detail belongs. r17 (+ --refcond 3) and r15c (control: same 3000 extra steps, no photo) train side by side from
r15 at lr 5e-5 (set after a 20-step, 3-person dry run that caught an fp16 rasterizer error), then VAL scoring.

### r15 on all four phone clips (addendum (u), 27 Dec 2026 03:27)

Same person in all four; my_video2 is the phone VAL clip, the other three are tests. % vs GAGAvatar, CI over frames or
windows within one clip (understates clip-to-clip spread):

| r15 vs GAGAvatar | test1 | my_video (static) | matric_comparison (87 deg yaw) | my_video2 (VAL) |
|---|---|---|---|---|
| face DISTS / LPIPS | -3.3 WIN / -8.1 WIN | -1.7 ~ / -13.7 WIN | -3.8 ~ / -13.8 WIN | |
| FVD | **+54.8 LOSS** | +2.9 ~ | **+11.5 LOSS** | **+16.8 LOSS** |
| FID | +0.7 ~ | **+10.8 LOSS** | -13.5 WIN | **+16.8 LOSS** |
| whole LPIPS | -0.3 ~ | +1.6 ~ | +1.4 ~ | **+2.5 LOSS** |
| SSIM | +0.1 WIN | +0.6 WIN | **-1.1 LOSS** | **-0.2 LOSS** |
| APD | **+19.4 LOSS** | +6.8 ~ | -8.1 WIN | -9.0 WIN |
| CSIM / AED / AKD | wins | wins | ~ / wins | wins |
| motion whole: ours / GAGAvatar / real | 0.241 / 0.325 / 0.622 | 0.334 / 0.430 / 0.779 | 0.521 / 0.570 / 1.066 | 0.437 / 0.488 / 0.767 |

The consistent phone weakness is **FVD** (lost on 3 of 4 clips) together with motion that is 9-26% below GAGAvatar's on
every clip. FID swings from a clear loss to a clear win between clips of the same person; APD's test1 loss does not
repeat. Per-frame face scores, identity and expression win or tie everywhere.

### Overnight 27 Dec: r17 (photo-aware refiner) and the jaw gain both fail to remove a loss

**r17 vs its control r15c** (same 3000 extra steps from r15): indistinguishable on VAL. HDTF face DISTS/LPIPS (% vs
GAGAvatar) r15 -11.4/-25.4, r15c -11.5/-24.9, r17 -11.4/-24.6; my_video2 FID +16.8 / +17.5 / +18.8, FVD +16.8 / +17.1 /
+17.7. The attention's output projection grew from 0 to norm 0.14 only, so the photo path barely switched on. Rejected.
**r15 + expression 1.3 / jaw 2.0:** test1 FVD +54.8 -> +40.5 (still a loss), motion 0.241 -> 0.284 (GAGAvatar 0.325);
HDTF FVD -1.5, FID -4.5 (level). GAGAvatar given the same gains also improves on test1 (-7.7% FVD, significant), so the
gain partly fixes the shared driving signal. Scoreboard 18/2/5 vs r15 19/2/4: not adopted.
**r15 remains the best model:** 19 wins, 2 losses (both test1: FVD, APD), 4 level.

### r17b: the photo-aware refiner, switched on (27 Dec 2026), rejected

r17 with the new parts learning at 1e-3 (r15's weights at 5e-5), 3000 steps; control r15c. The photo path now carries
real weight (output projection norm 1.27 vs 0.14 in r17), but nothing moved on the phone validation clip:

| VAL, vs GAGAvatar | r15 | r15c | r17b |
|---|---|---|---|
| HDTF face DISTS / LPIPS | -11.4 / -25.4 | -11.5 / -24.9 | -11.5 / -25.1 |
| HDTF FVD / FID | +6.1 / -14.7 | +3.7 / -16.0 | +3.2 / -17.0 |
| my_video2 FVD / FID | +16.8 / +16.8 | +17.1 / +17.5 | +17.0 / +19.4 |
| my_video2 whole LPIPS | +2.5 | +3.2 | +2.8 |

Rule (w) fails on (b). The photo path is dropped. r15 remains the best model (19 wins, 2 losses, 4 level).

## VFHQ training subset and r18 (27 Dec 2026, in progress)

Every idea that used only studio + HDTF training data left the phone-clip FVD gap open (r11-r17b, above), so the
user approved a VFHQ training subset: about 450 in-the-wild clips, one per YouTube video, fetched from YouTube with
VFHQ's official meta info (files/vfhq-train/README.md). Test and validation people are removed by face fingerprint
(tools/identity_guard.py): the first round dropped 2 of 173 clips, both a VFHQ-Test person filmed in another video.
**r18** = r15's recipe exactly, plus the VFHQ folder as a third data source (FINAL_PROTOCOL addendum (x)); judged
on HDTF VAL and the phone VAL clip my_video2 against r15, then tested once if it passes.

**27 Dec, r18 trained and passed VAL.** 877 training people (448 VFHQ, 324,680 samples); trained in ~40 min
after a loading fix (the renderer re-read the 3.7 GB tracking cache per person; now read once). Against r15 on
VAL: HDTF faces level to slightly better (DISTS -11.8 vs -11.4, LPIPS -26.1 vs -25.4 vs GAGAvatar), my_video2
phone clip better (FVD +13.3% vs +16.8%, FID +10.7% vs +16.8%, whole LPIPS +1.8% vs +2.5%), HDTF FVD/FID within
3% of r15. Still behind GAGAvatar on my_video2 FVD and FID. Test scoring running (FINAL_PROTOCOL addendum x).

**28 Dec, r18 test scoring: not adopted. r15 is the final model.** Scoreboard vs GAGAvatar: r15 19 wins / 2 losses /
4 level, r18 16 / 6 / 3. HDTF test is level between them (face DISTS -8.8 vs -8.4, LPIPS -20.5 vs -18.3, FVD +16.8 vs
+16.6, FID +0.8 vs +1.3, all % vs GAGAvatar), but on the phone test clip test1 r18 is worse (PSNR, SSIM, whole LPIPS,
FID become losses; FVD +64.2% vs +54.8%; APD +33.6% vs +19.4%). The VFHQ subset helped the phone VAL clip (FVD 3.5 points,
FID 6.1 points) but that did not carry over to the other phone clips of the same person. **Final receiver: r15
(`/home/pasindu/lite_runs/realft/r15/final.pt`, sha1 22c8b7512d3b), frozen 28 Dec 2026.**


## 28 Dec, final system tested: r15 + lip retargeting (sender-side, after LivePortrait)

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

Details: files/lip-retarget/README.md, lip_scoreboard.txt, probe_test.txt. VFHQ-Test labelled second look follows (used set: not a clean test).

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

**Result of addendum (z2), 28 Dec 12:45: r19c and r19d FAIL; the final system stays r15 + lip retargeting.** Mouth (mean of 5
VAL clips, DISTS / LPIPS vs ours_r15lf 0.1735 / 0.1504): r19clf 0.1724 / 0.1526 (-0.6% / +1.5%), r19dlf 0.1676 / 0.1524
(-3.4% / +1.3%): (a) fails. The live teacher partly restored mouth motion (amplitude r19a 0.69 -> r19c 0.80, r19b 0.74 ->
r19d 0.76) but both stay below r15lf 0.90: (d) fails. r19d also fails (b): face LPIPS -22.5 vs -27.8 (DISTS -13.2 vs -10.9).
Across the four runs the full-resolution mouth loss buys about 3-4% mouth DISTS and costs mouth/face LPIPS and motion.
LivePortrait stays well ahead on the mouth (-23% / -25% vs GAGAvatar; ours -6% / -15%). Reading of the gap (not tested):
LivePortrait reads each driving frame with a CNN (teeth, tongue, lip roll are in its 63 expression numbers) and warps the
source photo pixels (beard, lip texture), while our receiver gets FLAME codes from 52 blendshapes, which carry no mouth
interior, and a splat that re-synthesises texture; fine-tuning cannot add information the codes do not carry.

### Lip critic r20a/r20b (28 Dec 2026, FINAL_PROTOCOL addendum z3)

**Result of addendum (z3), 28 Dec 15:04: r20a and r20b FAIL rule (a) on mouth LPIPS only; final system unchanged for now.**
Mouth, mean of 5 VAL clips, DISTS / LPIPS vs ours_r15lf 0.1735 / 0.1504: r20alf 0.1540 / 0.1491 (-11.2% / -0.9%),
r20blf 0.1543 / 0.1521 (-11.1% / +1.1%). (a) needs both at least 3% lower: fails on LPIPS for both. Every other part passes,
mostly by a wide margin:
- (b) HDTF VAL face DISTS / LPIPS (% vs GAGAvatar): r15lf -10.9 / -27.8, r20alf -13.8 / -27.1, r20blf -13.1 / -27.1 (LPIPS
  0.7 points worse, inside 1.0). FVD 123.0 -> 110.7 / 110.3; FID 33.4 -> 23.9 / 23.4 (-42% / -43% vs GAGAvatar, from -19%).
- (c) my_video2 FVD +19.1% -> -1.8% / -9.5% (not shown vs GAGAvatar); FID +15.7% -> +8.2% / +2.2%; whole LPIPS +2.5 (worse)
  -> -1.3 / -1.5 (better than GAGAvatar).
- (d) mouth amplitude 0.90 -> 0.98 / 0.96.
- Mouth sharpness (Laplacian ratio vs real, 1.00 = real): r15lf 0.62, r20alf 1.00, r20blf 1.15, LivePortrait 0.46.
Critic: hinge settled at 1.77-1.80 (2.00 = guessing), real/fake logits about +0.11 / -0.20 after warm-up: weak but active.
Crops (`files/mouth/val_mouth_r20_grid.jpg`): darker mouth interior with separate upper teeth, closer to the real frames
than the generic white row of r15 and GAGAvatar. Tie-break of (z) (larger mean mouth gain) would pick r20a (-6.0% vs -5.0%).
No test set has been scored with r20. Any test pass of r20 would be a deviation from this rule and must be labelled so.

**Result of the r20a test pass (deviation), 28 Dec 19:10: r20a + lip fix ADOPTED as the final system** (labelled "r20a:
tested after failing its VAL rule"). Scoreboard on the first-pass sets (HDTF test + cross, test1), vs GAGAvatar:
ours_r15lf 20 wins / 2 losses / 3 level; ours_r20alf 21 / 1 / 3. Fewer losses, so it replaces r15 + lip fix by the rule written
at 16:38. Removed loss: test1 APD +19.7% -> +1.8% (level). Remaining loss: test1 FVD +33.8% -> +18.3%. Lost win: HDTF x-AED
-7.2% (WIN) -> -6.2% (level). Other changes: HDTF face DISTS/LPIPS -8.0/-19.6 -> -11.4/-20.8; HDTF FID -1.3% -> -29.7% (WIN);
HDTF FVD -1.9% -> -14.6% (level); test1 FID -1.5% -> -17.4%; test1 whole LPIPS -0.2 -> -5.0 (WIN); my_video FID +7.8% ->
-16.8%; matric_comparison FVD +15.6% -> +21.5% (worse; FID -13.6% -> -16.7%).
Mouth on 23 test clips (DISTS / LPIPS vs GAGAvatar): ours_r15lf -4.8% / -10.0%, ours_r20alf -14.1% / -9.4%; sharpness 0.53
-> 0.90 of real; mouth amplitude 0.88 -> 0.97. Eye amplitude fell 0.88 -> 0.77 (GAGAvatar 1.22, FLAME codes 0.72): not a
scoreboard score, recorded as a cost. Speed unchanged (same FastRefiner, 8.0 M params): 2.87x GAGAvatar on the RTX 4050.
Final system: r20a (/home/pasindu/lite_runs/realft/r20a/final.pt, sha1 178408d155c7) + sender lip retargeting.
VFHQ-Test second look for r20a (labelled, never used to choose) follows.

**VFHQ-Test second look for r20a + lip fix (labelled; VFHQ-Test already used 25 Dec, never used to choose), 28 Dec 20:00.**
Full board (HDTF, VFHQ, test1; 39 scores vs GAGAvatar): ours_r15lf 26 wins / 3 losses / 10 level; ours_r20alf 28 / 2 / 9.
VFHQ for r20alf: face DISTS -2.0 WIN (r15lf +0.3), face LPIPS -4.8 WIN (-3.6), FID -0.7 level (was +7.1 LOSS), FVD -19.9 WIN
(-4.5 level), SSIM -0.5 LOSS (new; r15lf -0.2 level), whole LPIPS -0.4 level, CSIM +1.8, AED -19.3, AKD -9.6 WIN, x-CSIM +7.0 WIN,
x-AED -2.8 level (was -4.9 WIN). Remaining losses: test1 FVD +18.3%, VFHQ SSIM -0.5%. Mouth on VFHQ (DISTS / LPIPS vs GAGAvatar):
r15lf +0.6% / -1.4% (both level), r20alf -4.9% / -2.3% (DISTS better). Mouth motion 0.93 -> 0.99; eye motion 0.87/0.88 -> 0.79/0.80
(GAGAvatar 1.06/1.10).

### Eyes: where the blinks are lost (28 Dec 2026, FINAL_PROTOCOL addendum z4)
**Correction of my own earlier reading.** I told the user the sender's FLAME codes carry only ~70% of each blink and that
r20a "follows the codes more literally". That was wrong. The 0.70 comes from lip_probe's "flame" row, which pairs MediaPipe's
mid-lid points (159/145) with FLAME's 68-point lid points (37/41), which sit a third of the way along the lid and move less.
With matched points in 3D (tools/eye_retarget.py) the codes carry 0.85-1.04 of the real eye motion on the 5 VAL clips, and
GAGAvatar given the same codes draws full blinks (lip_probe 1.19/1.20). Our refiner is what shrinks them: r15lf 0.85/0.80,
r20alf 0.76/0.68 (AdamSchiff 0.51/0.38 against GAGAvatar 1.11/0.99). A sender-side eye fix (eye_retarget.py, LivePortrait-style
eye retargeting in FLAME) improves timing (eye corr 0.80/0.81 -> 0.86/0.87) but barely the size (0.76/0.68 -> 0.78/0.72).
Next: r21a/r21b add an eye term to training (addendum z4).

**Result of addendum (z4), 28 Dec 21:58: r21a and r21b FAIL on (c); the final system stays r20a + lip fix.** (phone (d) scores
were still computing when (c) had already failed; they are appended to the score files only.)
(a) passes by far: eye motion (mean of both eyes) r20alf 0.72, r20ale 0.75, **r21ale 0.96, r21ble 0.98** (GAGAvatar 1.20);
eye corr 0.80/0.81 -> 0.88/0.89 and 0.88/0.90. (b) passes: mouth DISTS / LPIPS vs GAGAvatar -16.7/-14.8 -> -17.4/-15.9 (r21a),
-17.2/-15.7 (r21b); mouth motion 0.98 -> 0.99. **(c) fails:** HDTF VAL face DISTS -13.8 -> -11.7 / -11.2 (2.1 / 2.6 points worse,
limit 1.0) and face LPIPS **-27.1 -> -13.6 / -13.8 (13.5 points worse)**; per clip LPIPS: ChrisVanHollen 0.0317 -> 0.0415,
Radio50 0.0270 -> 0.0345, Radio38 0.0321 -> 0.0370, AdamSchiff 0.0284 -> 0.0289.
Diagnosis (VAL renders only): not the scorer. Scored with r20a's own crop alignment, r21a is still 0.0409 on ChrisVanHollen;
a spatial LPIPS map puts 58% of the increase in the eye band and 25% in the brows/forehead, 5% in the mouth. The renders differ
from r20a by ~1 grey level on average, but the eyes and brows are visibly softer (r21_eyes_zoom). Likely cause: the eye target
is the real frame, and the rendered eyes sit 1-2 px off it, so LPIPS + L1 on the strip averages them into blur (the mouth term
alone did the same before the lip critic, r19).

(z4) remaining scores, finished 22:19 (verdict unchanged): HDTF VAL FVD 110.7 -> 108.0 / 106.1 and FID 23.9 -> 23.5 / 23.7
(r21a / r21b; both pass (c) on these). my_video2 (d): FVD -1.8% -> +1.0% / +2.6% vs GAGAvatar (r21a passes, r21b fails at 4.4
points), FID +8.2% -> +8.1% / +12.4% (r21b fails), whole LPIPS -1.3 -> -0.6 / -0.8 (pass); expression error AED -22.1% -> -27.4% /
-26.7% (better).

## Addendum (z5), 28 Dec 2026 21:59: sharper eyes, written before any r22 result

Two runs, each r21a (from r20a final.pt, r20a recipe, --w-eye 1.0 --eye-extra 2, 2000 steps) plus ONE change aimed at the eye
blur found in (z4):
- **r22a** `--w-gan-eye 0.1`: a second critic (same design as the lip critic: frozen VGG features, 3 small spectral-norm heads,
  hinge, shift/flip augmentation, 300-step warm-up) on the eye strips.
- **r22b** `--eye-shift 2`: per sample, the eye term uses the best of 9 target shifts (-2/0/+2 px in x and y), so a 1-2 px
  misplacement is not averaged into blur.
Same rule as (z4), against ours_r20alf (the final system) on the 5 VAL clips, scored with the sender lip and eye fix (arms
ours_r22ale, ours_r22ble). If both pass, the larger eye-motion gain; then the same single test pass and adoption rule as (z4).
Speed: same FastRefiner, unchanged.

**Result of addendum (z5), 29 Dec 00:00: r22a and r22b FAIL.** VAL, against ours_r20alf (the final system):

| rule | ours_r20alf | ours_r22ale (eye critic) | ours_r22ble (shift-tolerant eye term) |
|---|---|---|---|
| (a) eye motion, mean of both eyes (real = 1.00; GAGAvatar 1.20) | 0.72 | **0.97** pass | **0.97** pass |
| (a) eye correlation L/R | 0.80/0.81 | 0.87/0.90 pass | 0.87/0.89 pass |
| (b) mouth DISTS/LPIPS, % vs GAGAvatar | -16.7/-14.8 | -17.1/-15.7 pass | -17.4/-15.8 pass |
| (b) mouth motion | 0.98 | 0.97 pass | 1.00 pass |
| (c) HDTF VAL face DISTS, % vs GAGAvatar | -13.8 | -15.6 pass | -11.8 **fail** (2.0 pts) |
| (c) HDTF VAL face LPIPS, % vs GAGAvatar | -27.1 | -25.1 **fail** (2.0 pts, limit 1.0) | -14.9 **fail** (12.2 pts) |
| (c) HDTF VAL FVD / FID | 110.7 / 23.9 | 106.6 / **19.3** pass | 109.1 / 23.0 pass |
| (d) my_video2 FVD, % vs GAGAvatar | -1.8 | +1.8 **fail** (3.6 pts, limit 3) | -0.7 pass |
| (d) my_video2 FID, % vs GAGAvatar | +8.2 | +7.6 pass | +7.8 pass |
| (d) my_video2 whole-image LPIPS, % vs GAGAvatar | -1.3 | -2.5 pass | -0.6 pass |

- **The eye critic (r22a) removed most of r21's eye blur; the shift-tolerant term (r22b) did not.** Face LPIPS: r21a -13.6,
  r22b -14.9, r22a -25.1, r20a -27.1. Per clip, r22a's face LPIPS equals r20a's on AdamSchiff (0.0285) and Radio38
  (0.0326 vs 0.0323) and is about 5-6% worse on ChrisVanHollen (0.0336 vs 0.0316) and Radio50 (0.0285 vs 0.0272). Its face
  DISTS is better on 3 of 4 clips, and its HDTF VAL FID is the best of any model (19.3 against r20a's 23.9).
- r22a misses (c) LPIPS by 1.0 point and (d) phone FVD by 0.6 point (that clip's CI is about +-15%). By the rule written
  before the result, it is **not adopted**. The final system stays r20a + sender lip fix.
- The hypothesis "the blur is the 1-2 px misplacement averaged by the eye loss" (z4) is **not supported**: tolerating that
  shift (r22b) recovered almost nothing. A critic that rewards sharp eye texture did.

## Addendum (z6), 29 Dec 2026 00:04: last eye attempt, written before any r23 result

Two runs, each **r22a's recipe with ONE change** (r22a = r20a recipe from r20a final.pt, 2000 steps, --w-eye 1.0
--eye-extra 2 --w-gan-eye 0.1):
- **r23a** `--w-eye 0.5`: half the eye reconstruction weight (the term that blurs), keeping the eye critic at 0.1. r21a's
  eye gain (+0.24) is three times the +0.08 rule (a) needs, so there is room to give some back.
- **r23b** `--w-gan-eye 0.2`: twice the eye critic weight, keeping --w-eye 1.0.
Same rule as (z4)/(z5), against ours_r20alf on the 5 VAL clips, with the sender lip and eye fix (arms ours_r23ale,
ours_r23ble). If both pass, the larger eye-motion gain; then the same single test pass and adoption rule as (z4). **If both
fail, the eye work stops** (the user wants the model finalized) and the final system stays r20a + sender lip fix.
The runs wait for GPU memory (another user holds most of both cards at 00:04). Speed: same FastRefiner, unchanged.

**Result of addendum (z6), VAL done 29 Dec 03:33 (judged 08:38): r23a and r23b FAIL. The eye work stops; the final system
stays r20a + sender lip fix.** VAL, against ours_r20alf:

| rule | ours_r20alf | ours_r22ale (z5) | ours_r23ale (--w-eye 0.5) | ours_r23ble (--w-gan-eye 0.2) |
|---|---|---|---|---|
| (a) eye motion, mean of both eyes (real 1.00) | 0.72 | 0.97 | **0.99** pass | **1.00** pass |
| (a) eye correlation L/R | 0.80/0.81 | 0.87/0.90 | 0.87/0.89 pass | 0.88/0.90 pass |
| (b) mouth DISTS/LPIPS, % vs GAGAvatar | -16.7/-14.8 | -17.1/-15.7 | -16.9/-15.3 pass | -17.0/-15.3 pass |
| (b) mouth motion | 0.98 | 0.97 | 0.98 pass | 0.98 pass |
| (c) HDTF VAL face DISTS | -13.8 | -15.6 | -14.9 pass | -15.7 pass |
| (c) HDTF VAL face LPIPS (limit 1.0 pt) | -27.1 | -25.1 | -24.2 **fail** (2.9 pts) | -24.7 **fail** (2.4 pts) |
| (c) HDTF VAL FVD / FID | 110.7 / 23.9 | 106.6 / 19.3 | 107.1 / 19.2 pass | 102.4 / 19.0 pass |
| (d) my_video2 FVD, % vs GAGAvatar (limit 3 pts) | -1.8 | +1.8 | +1.5 **fail** (3.3 pts) | +3.9 **fail** (5.7 pts) |
| (d) my_video2 FID, % vs GAGAvatar | +8.2 | +7.6 | **+1.4** pass | +7.0 pass |
| (d) my_video2 whole-image LPIPS | -1.3 | -2.5 | -2.4 pass | -2.5 pass |

- **Neither knob recovers the face LPIPS.** Halving the eye reconstruction weight (r23a) left it at -24.2 (r22a -25.1);
  doubling the critic (r23b) gave -24.7. So the 2-3 point LPIPS cost comes with the eye critic itself, not with the
  strength of the eye term: the critic makes eye texture that DISTS, FID and FVD score as better and LPIPS (AlexNet) scores
  as worse.
- Every eye run since (z4) gives full-size blinks (0.97-1.00, against r20a's 0.72 and GAGAvatar's 1.20) and better
  DISTS, FID and HDTF FVD, at a cost of 2-3 points of HDTF face LPIPS and 3-6 points of phone FVD (that clip's CI is about
  +-15%). By the rules written before each result, none is adopted. Whether that trade is worth taking is the user's call,
  not a rule change made after seeing the numbers.
- r23a's my_video2 FID (+1.4%, level with GAGAvatar; every other model +7 to +8%) is one clip and is noted only.

## Addendum (z7), 29 Dec 2026 08:40: test pass for r23a by the user's decision, written before any r23a test result

**Deviation, decided by the user** ("run the full test pass on r23a", 29 Dec): r23a failed VAL rule (z6) on HDTF VAL face
LPIPS (2.9 points worse than r20a; limit 1.0) and my_video2 FVD (3.3 points; limit 3). The user chose to take the eye
trade-off (full-size blinks, better DISTS/FID/HDTF FVD) to the test sets anyway. Labelled as a deviation wherever quoted.
- Arm **ours_r23ale** = r23a final.pt (sha 1f6a593270b5) :anchor, with the sender lip fix (lipfix.npz) and eye fix
  (eyefix.npz from tools/eye_retarget.py, made now for every test bench; cross benches read the driver's clip).
- First pass, as for r20a: HDTF test (20) + cross (20), test1, my_video, matric_comparison; face, standard, cross, FVD/FID,
  mouth and eye probes. Then the labelled VFHQ-Test second look (49 clips + 49 cross), as was done for r20a.
- **Compared on the scoreboard against ours_r20alf (the final system): first pass 21 wins / 1 loss / 3 level; full board
  with VFHQ 28 / 2 / 9.** r23a replaces r20a only if the user still wants it once both boards are in. By the old (z4)
  adoption rule it would need no more losses and no fewer wins on the first pass. Speed: same FastRefiner, 13.05 ms P95
  = 2.87x GAGAvatar.

**Result of addendum (z7), test pass done 29 Dec 11:35 (written 12:50). Labelled deviation.** Scoreboard
(files/mouth/r23a_scoreboard.txt), against GAGAvatar:

| | ours_r20alf (final) | ours_r23ale |
|---|---|---|
| first pass (HDTF 20 + test1) | 22 wins / **1 loss** / 2 level | 20 wins / **0 losses** / 5 level |
| full board (+ VFHQ second look) | 29 / 2 / 8 | 26 / **1** / 12 |
| test1 FVD | +18.3 LOSS | **-4.1 level** |
| test1 face DISTS / LPIPS | -11.9 / -20.8 | **-16.6 / -26.9** |
| HDTF face DISTS / LPIPS | -11.4 / -20.8 | **-12.6 / -21.9** |
| VFHQ face DISTS / LPIPS | **-2.0 / -4.8** | -1.3 (level) / -3.6 |
| eye motion L/R, 23 test clips (real 1.00; GAGAvatar 1.22/1.21) | 0.77/0.73 | **1.03/1.01** |
| eye correlation L/R, 23 test clips | 0.88/0.86 | **0.92/0.91** |
| eye motion L/R, 49 VFHQ clips (GAGAvatar 1.06/1.10) | 0.79/0.80 | **0.91/0.93** |
| mouth DISTS/LPIPS, 23 test clips, % vs GAGAvatar | -14.1/-9.4 | -14.4/-9.7 |

- r20a's counts moved from 21/1/3 and 28/2/9 to 22/1/2 and 29/2/8 because one borderline score (HDTF x-AED -6.2) has a CI
  edge at 0 and fell on the other side in the newest bootstrap ([-12.9, +0.1] then [-12.8, -0.2]). Same renders.
- **r23a's lost wins** are three narrow ones that became level, never losses: HDTF SSIM (+0.7 for both), HDTF x-AED (-5.6
  vs -6.2), VFHQ face DISTS (-1.3 vs -2.0). **Its removed loss** is test1 FVD. The remaining loss (VFHQ SSIM -0.6) is
  shared with r20a.
- **Off the board, the two other phone test clips go the other way on video realism:** my_video FVD r23a +21.5%
  [+11.9, +29.6] (a loss; r20a +2.1%, level), matric_comparison FVD r23a +16.7% vs r20a +21.5% (both losses). Face LPIPS
  on my_video -18.8 vs -12.6 (r23a better), on matric_comparison -11.1 vs -14.3 (r20a better). FID wins on both for both
  models (r20a by 3-4 points more). Counting FVD over all five realistic sets, each model has 2 losses.
- By the old (z4) adoption rule (no more losses, no fewer wins on the first pass) r23a is short by 2 wins. By the
  scoreboard's own target (loss count) it is ahead (1 vs 2). Appearance is about even overall; the clear difference is the
  eyes. Decision left to the user.

## Final system from 29 Dec 2026 12:57: r23a + sender lip fix + sender eye fix (user's decision)

**The user chose r23a as the final model** ("use r23a as the final model", 29 Dec, after the (z7) test pass above).
Labelled as a deviation: r23a failed its VAL rule (z6) and is 2 wins short of the old (z4) adoption rule; it has fewer
scoreboard losses (1 vs 2) and full-size blinks.

- Checkpoint: /home/pasindu/lite_runs/realft/r23a/final.pt (sha1 1f6a593270b5, read-only). Wide5 FastRefiner (8.0M) on
  the full GAGAvatar splat, with :anchor. Trained 2000 steps from r20a final.pt with r20a's recipe plus
  --w-eye 0.5 --eye-extra 2 --w-gan-eye 0.1 (eye L1 + LPIPS-VGG term and a lip-critic-style eye critic).
- Sender side, per frame: tools/lip_retarget.py (lipfix.npz jaw_delta) and tools/eye_retarget.py (eyefix.npz exp_delta).
  render.py arm: --refiner ours_r23ale=<ckpt>:anchor --lipfix ours_r23ale --eyefix ours_r23ale.
- Speed: same network as r15/r20a, so the 28 Dec RTX 4050 measurement holds: P95 13.05 ms = 2.87x GAGAvatar (rule 2.7x).
- Scoreboard vs GAGAvatar (files/mouth/r23a_scoreboard.txt): 26 wins / 1 loss (VFHQ SSIM -0.6) / 12 level over HDTF,
  VFHQ (second look) and test1. Off the board, FVD loses on my_video (+21.5%) and matric_comparison (+16.7%).
- Not yet in the live call app: the lip and eye fixes run offline on recorded video only.
  (Update 29 Dec 14:09: the lip fix is now live in the call app, next section. The eye fix is offline only.)

### Live call: sender lip fix and head-crop enrolment (29 Dec 2026, 14:09)

The user reported unreadable lips in calls. Details and the full table: `callapp/README.md`, "Readable lips".
- **Lip fix now live** (`callapp/lipfix_live.py`): same jaw as `tools/lip_retarget.py` on 94-100% of frames after 2 s
  (4 phone clips), 0.4 ms CPU per face, +2 bytes per motion packet.
- **The real cause on my_video was enrolment, not motion.** The live motion was right in FLAME (lip opening corr 0.95,
  amplitude 0.93), but the avatar built from the whole portrait frame opened its mouth about half as much (0.51-0.55 of
  real). Built from the benchmarks' square head crop of the same frame, it gave 0.97 and the offline render to 0.1/255.
  The call server now enrols from that crop (`head_crop()` = `hdtf_common.square_crop`). Why the whole frame moves
  the mouth less is not known.
- End to end (headless call, r23a, 300 frames, lip opening corr / amplitude vs the real frames): my_video 0.63/0.44
  before -> **0.85/0.86**; test1 0.91/0.84 -> 0.76/1.01 (correlation lost); my_video2 (validation) 0.98/0.89 ->
  0.96/0.86. One run per clip, one person, portrait phone clips only; not yet seen by the user in a real call.

## Addendum (z8), 29 Dec 2026 14:50: expression fit to the sender's landmarks, written before any result

The user (29 Dec): the 3D avatar is good and the eyes are fine, but lip motion and facial expressions lose detail
compared with LivePortrait in a live call. Cause, as read so far: the receiver gets FLAME codes from 52 MediaPipe
blendshapes (ArkitToFlame v3d), which drop lip shape and much of the expression; the lip fix restored one number.
**Change (no training, same network and speed):** `tools/expr_fit.py` fits FLAME expression (100) + jaw pitch to the
sender's 68 MediaPipe landmarks per frame, relative to the enrolment photo (mouth, brows, nose base, chin follow the
landmarks; eyes are held where the current codes put them; prior = the current codes incl. the eye fix, lam 1 mm^2).
It replaces the lip fix for that arm. Reduced FLAME checked against the full model to 1e-5 mm. Arm `ours_r23axf`.
**Validation only** (4 HDTF VAL speakers + my_video2), against the final system `ours_r23ale`; also `gagavatar_xf`
(GAGAvatar given the same fit) and LivePortrait (matted) for reference. **Adopted for a test pass only if ALL hold:**
(a) mouth DISTS and mouth LPIPS (mouth_score, mean of 5) both no worse, and at least one better by >= 2%;
(b) AKD and AED (std_score; HDTF VAL and my_video2) both better;
(c) face DISTS and LPIPS vs GAGAvatar (HDTF VAL) each no more than 1 point worse than ours_r23ale's;
(d) VAL FVD (HDTF VAL and my_video2) no more than 3 points worse than ours_r23ale's;
(e) eye motion unchanged: lip_probe eye amplitude within 0.05 of ours_r23ale's (mean of 5).
If it passes: the test pass, then live use. If it fails on (a) only: a refiner trained on fitted codes is next.

### Verdict (z8), judged 29 Dec 2026 17:26: FAILS on (e) only

Validation (4 HDTF VAL speakers + my_video2), `ours_r23axf` (fit) against `ours_r23ale` (final system):

| rule | ours_r23ale | ours_r23axf | |
|---|---|---|---|
| (a) mouth DISTS / LPIPS (mean of 5) | 0.1536 / 0.1482 | 0.1508 / 0.1435 (-1.8% / -3.2%) | pass |
| (b) AED / AKD, HDTF VAL | 0.1565 / 4.07 | 0.1417 / 3.66 | pass |
| (b) AED / AKD, my_video2 | 0.0981 / 4.09 | 0.0930 / 3.95 | pass |
| (c) face DISTS / LPIPS vs GAGAvatar, HDTF VAL | -14.9% / -24.2% | -17.7% / -27.4% | pass |
| (d) FVD vs GAGAvatar, HDTF VAL / my_video2 | -22.0% / +1.5% | -28.8% / -14.9% | pass |
| (e) eye amplitude, left / right (mean of 5) | 1.041 / 0.943 | 1.085 / 1.005 (+0.045 / +0.062) | **FAIL** |

- The eye change is systematic: both eyes open wider in all 5 clips. Most likely the brow targets pull the eyelids.
- **Not in the rule, recorded anyway:** FID vs GAGAvatar on my_video2 got worse, +6.4% [+4.5, +8.7] against +1.4%
  for the final system. That is a single-frame realism LOSS on that clip. On HDTF VAL it improved (-56.7% vs -53.4%).
- Lip motion: follows the real lips more closely (corr 0.88 -> 0.92) but opens less (amp 0.98 -> 0.89).
- GAGAvatar given the same fit (`gagavatar_xf`): mouth DISTS / LPIPS -10.3% / -21.3% vs plain GAGAvatar, AED -28%.
  The missing lip shape in the driving signal was a real bottleneck for both models.

**Correction (refutes the 28 Dec claim "LivePortrait stays well ahead on the mouth"):** that claim (mouth DISTS 0.1406,
LPIPS 0.1314) used LivePortrait renders that kept the real background, while every other arm and the scored real
frames had it blacked out; the mouth crop on my_video2 includes background. With LivePortrait matted by the same
segmenter (`lp_render.py --matte`), its mouth is 0.1528 / 0.1448: level with ours (0.1536 / 0.1482), slightly
behind the fit (0.1508 / 0.1435). LivePortrait still leads on lip-follow (corr 0.96), AED/AKD and FVD.

## Addendum (z9), 29 Dec 2026 17:26: eyes held firmer, written before any result

**One change from `ours_r23axf`:** the weight of the 12 eyelid landmarks held at the prior goes 1.0 -> 10
(`expr_fit.py --w-eyes 10`, output `exprfit_e10.npz`). Arm `ours_r23axe`. Same 5 validation clips.
**Adopted for a test pass only if ALL hold, against `ours_r23ale` in the same scoring run:**
(a)-(e) exactly as in (z8), plus
(f) FID vs GAGAvatar (HDTF VAL and my_video2) each no more than 3 points worse than ours_r23ale's.
(f) is added after seeing `ours_r23axf` fail it on my_video2 (+5.0 points); it only makes the rule stricter.
If it passes: the test pass (HDTF test, cross, phone test clips, VFHQ second look), then live use.
If it fails: report to the user with the options; no further variants without asking.

### Verdict (z9), judged 29 Dec 2026 17:41: FAILS on (e); rest of the scoring stopped

lip_probe (mean of 5): eye amplitude left / right 1.089 / 1.011 against ours_r23ale's 1.041 / 0.943 (+0.049 / +0.068),
no better than ours_r23axf (1.085 / 1.005). Mouth corr 0.919, amp 0.892 (same as ours_r23axf). The remaining scores
were not needed and the chain was stopped.

**Why holding the eyelids harder could not work (measured 29 Dec 2026 17:41, `eye_geom.py` in the scratchpad):** in the FLAME
geometry the first fit already keeps the eyelid motion of the current codes: eyelid-opening std, fit / prior,
0.98-1.00 on my_video2, Radio50 and AdamSchiff, correlation 0.994-1.000, mean shift at most 0.16 mm
(w_eyes 10: 0.99-1.01, at most 0.07 mm). So the wider eye motion the probe sees on the rendered frames does not come
from the 3D eyelids. Most likely cause: the brows now follow the sender's brows, and the refiner (or the probe's
MediaPipe reading of the rendered eye) responds to brow motion next to the eye. Note: measured against the real eyes,
ours_r23axf is not further off in total (|amp - 1|: left 0.04 -> 0.09, right 0.06 -> 0.01), but it is a change, and
the rule asked for none.

## Addendum (z10), 29 Dec 2026 17:41: brows left as today, written before any result

**One change from `ours_r23axf`:** the brow landmarks get weight 0 (`expr_fit.py --w-brow 0`, output
`exprfit_b0.npz`): brows stay where the current codes put them; mouth, chin and nose base still follow the sender.
Arm `ours_r23axb`. Same 5 validation clips, same rule as (z9): (a)-(e) of (z8) plus (f), against `ours_r23ale` in
the same scoring run. If (e) fails again, the cause is not the brows; report to the user. If it passes: the test pass,
then live use.

### Three-way comparison: ours (final r23a) vs GAGAvatar vs LivePortrait (29 Dec 2026 18:35)

Chain `files/compare-lp/lp3_chain.sh`; LivePortrait matted with the scorers' own segmenter (`lp_render.py --matte`),
self-reenactment with absolute motion, cross pairs with LivePortrait's default relative motion. All sets already used:
development results. Scoreboard: `files/compare-lp/lp3_scoreboard.txt`.

| | ours_r23ale | LivePortrait |
|---|---|---|
| Scoreboard vs GAGAvatar (HDTF, VFHQ 2nd look, test1; 39 scores) | 26 WIN, **1 LOSS**, 12 level | 29 WIN, **5 LOSS**, 5 level |
| face DISTS / LPIPS, HDTF / VFHQ / test1 | -12.6/-21.9, -1.3/-3.6, -16.6/-26.9 | -13.1/-19.0, -16.9/-16.8, -30.1/-46.2 |
| FVD, HDTF / VFHQ / test1 / my_video / matric_comparison | -15.3, -18.2, -4.1, +21.5, +16.7 | -29.3, -47.3, -41.7, -51.2, -31.5 |
| AED, HDTF / VFHQ / test1 | -22.8, -21.2, -45.3 | -47.7, -52.5, -58.8 |
| cross x-AED / x-APD, HDTF / VFHQ | -5.6/-11.0, -3.0/-1.9 | +26.0/+128.4 LOSS, +31.2/+288.5 LOSS |
| mouth DISTS / LPIPS vs GAGAvatar, HDTF test / VFHQ | -14.4/-9.7, -4.8/-2.7 | -17.6/-17.8, -17.7/-22.1 |
| lip-follow corr (mouth amp), HDTF test / VFHQ | 0.91 (0.98), 0.81 (0.99) | 0.95 (1.02), 0.92 (0.99) |
| receiver P95, Quadro RTX 5000 (GAGAvatar 27.15 ms) | 10.27 ms = 2.64x faster | 66.50 ms = 0.41x (2.4x slower) |

- **LivePortrait is better on same-person driving** (face appearance on VFHQ and test1, video realism everywhere,
  expression error about half of ours, mouth on VFHQ), but **fails the speed rule by far** (2.4x slower than
  GAGAvatar; the sender adds 10.5 ms of network per frame and sends about 140 B, against MediaPipe in the browser).
- **It loses on cross-reenactment** (one person driving another's photo): x-AED and x-APD are LOSSes. Partly by
  design: relative motion keeps the photo's pose and adds the driver's change, so pose distance to the driver is large.
- Our lead over GAGAvatar is unchanged by adding the third arm (26 / 1 / 12, as on 29 Dec morning).
- Reading: much of LivePortrait's lead is the driving signal (it reads every real frame with its own network). The
  expression fit (z8-z10) adds that kind of information to our 3D model; GAGAvatar given the fit gained 10-21% mouth
  DISTS/LPIPS on validation.

### Verdict (z10), judged 29 Dec 2026 19:01: PASSES (narrowly on (f))

`ours_r23axb` (fit, brows left as today) against `ours_r23ale`, same scoring run:

| rule | ours_r23ale | ours_r23axb | |
|---|---|---|---|
| (a) mouth DISTS / LPIPS (mean of 5) | 0.1536 / 0.1482 | 0.1507 / 0.1436 (-1.9% / -3.1%) | pass |
| (b) AED / AKD, HDTF VAL | 0.1565 / 4.07 | 0.1410 / 3.69 | pass |
| (b) AED / AKD, my_video2 | 0.0981 / 4.09 | 0.0947 / 4.01 | pass |
| (c) face DISTS / LPIPS vs GAGAvatar, HDTF VAL | -14.9% / -24.2% | -18.8% / -28.1% | pass |
| (d) FVD vs GAGAvatar, HDTF VAL / my_video2 | -22.0% / +1.5% | -28.7% / -14.0% | pass |
| (e) eye amplitude, left / right | 1.041 / 0.943 | 1.045 / 0.952 (+0.004 / +0.009) | pass |
| (f) FID vs GAGAvatar, HDTF VAL / my_video2 | -53.4% / +1.4% | -55.9% / +4.2% (2.8 points worse; limit 3) | pass, narrowly |

- The brows were the cause of the eye change: with them left to the current codes, eye motion is unchanged.
- On my_video2, FID vs GAGAvatar is now a narrow LOSS (+4.2% [+2.2, +6.6]; the final system is level at +1.4%).
- The mouth is a little softer than the final system's (sharpness vs real 1.04 -> 0.91; GAGAvatar 0.75, LivePortrait
  0.46). Lip-follow corr 0.88 -> 0.92, mouth opening amp 0.98 -> 0.90.

## Addendum (z11), 29 Dec 2026 19:01: test pass of the brows-as-today fit, written before any result

`expr_fit.py` gained a cross-reenactment mode (written now, before any test result): the motion is the driver's
frame minus the driver's own photo (frame 0 of the driver's clip), both aligned to this person's photo, so the
driver's face shape is not copied (checked on BobCasey__BrianSchatz: 100/100 frames, mouth residual 0.68 mm).
Arm `ours_r23axb` = r23a + eye fix + fit (`--eyefix --w-brow 0`), on HDTF test (20), cross (20), the three phone
test clips and the labelled VFHQ second look (49 + 49 cross). **It replaces `ours_r23ale` as the final system only
if ALL hold:**
(1) scoreboard (HDTF, VFHQ 2nd look, test1): no more LOSSes than ours_r23ale (1);
(2) mouth DISTS and LPIPS (mouth_score; HDTF test + phone clips, and VFHQ) each no worse than ours_r23ale's;
(3) eye amplitude (lip_probe, mean over the test clips) within 0.05 of ours_r23ale's, each eye;
(4) FVD on my_video and matric_comparison no more than 3 points worse than ours_r23ale's.
**Speed:** the fit runs on the receiver's CPU at about 2.6 ms per frame on the server. Before live use it must fit
the 2.7x budget on the RTX 4050 laptop (render + fit P95 at most ~13.9 ms; r23a alone is 13.05 ms), so it will be
made faster (GPU, or a coarse-to-fine jaw search) and measured with the kit.

### Fit speed for live use (29 Dec 2026 19:06)

The per-frame cost was reading the precomputed tables (51 jaw candidates x 100 x 204, float64, ~20 MB), not
arithmetic: an exact rewrite as stacked GEMVs ran at the same 2.7 ms. `ExprFit.prepare_fast()` / `.fast()` keep the
same maths but drop zero-weight rows (brows, jaw line), stack the candidates and use float32 tables.
`expr_fit.py --check-fast` (one server core, shared machine): same jaw on 100% of frames, max expression difference
1.3e-5, **0.94-1.13 ms median** (exact 2.9-3.2 ms) on my_video2, Radio50 and BobCasey__BrianSchatz (cross).
Still about 1 ms of receiver CPU: r23a's 13.05 ms + 1 ms would exceed the 13.9 ms budget if run in sequence, so live
use will run these GEMVs on the GPU next to the render (tables ~7 MB) or overlap them with the previous frame's
render, and the laptop kit will measure it.

### (z11) verdict, 29 Dec 2026 22:15: FAILS (1), (2) and (4). `ours_r23ale` stays the final system.

Test pass of `ours_r23axb` (r23a + eye fix + fit, brows as today) on HDTF test 20, cross 20, the three phone test
clips and the labelled VFHQ second look (49 + 49 cross; one VFHQ clip needed the frame-0 fallback, see
`files/exprfit/README.md`). Logs: `files/exprfit/xb_test_chain.log`, `xb_test_scoreboard.txt`, `xb_test_mouth.txt`,
`xb_vfhq_mouth.txt`, `xb_test_probe.txt`, `xb_vfhq_probe.txt`, `files/realvid/*_fvd_xb.txt`.

| rule | ours_r23ale (final) | ours_r23axb | |
|---|---|---|---|
| (1) scoreboard LOSSes (39 scores) | 1 (VFHQ SSIM) | **2** (VFHQ SSIM, VFHQ x-AED +8.3%) | FAIL |
| (2) mouth DISTS / LPIPS, HDTF test + phones (23 clips) | 0.1400 / 0.1347 | 0.1424 / 0.1363 | FAIL |
| (2) mouth DISTS / LPIPS, VFHQ (49) | 0.1981 / 0.2244 | 0.1992 / 0.2249 | FAIL |
| (3) eye amplitude L / R (23 clips) | 1.03 / 1.01 | 1.02 / 1.00 | pass |
| (4) FVD my_video | 196.7 (+21.5% vs GAGAvatar) | 160.7 (-0.8%) | pass |
| (4) FVD matric_comparison | 181.2 (+16.7%) | 194.3 (+25.1%) | FAIL (+13 FVD, +8.4 points) |

What it does better (real, but not enough): face DISTS/LPIPS vs GAGAvatar on HDTF -14.7/-24.7% (final -12.6/-21.9),
test1 -19.6/-29.5% (final -16.6/-26.9); AED and AKD lower on all three sets (e.g. test1 AED -49.4% vs -45.3%).
What it does worse: video realism (HDTF FVD -0.5% vs GAGAvatar, final -15.3%, both not shown), cross-reenactment
expression (x-AED HDTF +7.7% ns, VFHQ +8.3% LOSS; final -5.6 / -3.0), and the mouth: lip-follow 0.90 vs 0.91,
opening amplitude 0.89 vs 0.98 (VFHQ 0.77 vs 0.99), mouth sharpness 0.82 vs 0.93 of real.

**The validation result did not hold.** On the 5 validation clips the fit's mouth was better (0.1507/0.1436 vs
0.1536/0.1482) and its FVD better; on the 23 test clips its mouth is slightly worse and its FVD is worse on HDTF and
matric_comparison. Five clips were too few to pick this up.

One measured lead, not tested: the fitted codes jitter more than the codes they replace (mean |second difference| of
the 100 expression codes 1.23x on matric_comparison, 1.12x on my_video; jaw 1.3-1.7x), which fits the FVD drop and
the softer mouth. Temporal smoothing of the fit is the obvious next step, but it is a new variant and would need the
user's go-ahead (and new clips for a clean test, since these sets are now used for it).

## FROZEN, 30 Dec 2026 00:23: the final system is r23a + sender lip fix + sender eye fix (user's decision)

After the (z11) verdict the user chose to stop improving and finish with the current final model ("stop and finish
with the current final model", 30 Dec). No further variants or training. The expression fit (`tools/expr_fit.py`,
z8-z11) stays in the repo as a documented negative result; it is not part of the final system.

Final numbers (all sets already used for model choice: development results):
- Scoreboard vs GAGAvatar (`files/SCOREBOARD.md`, regenerated 30 Dec with ours_r23ale and LivePortrait): **26 wins,
  1 loss (VFHQ SSIM -0.6 %), 12 level** over 39 scores on HDTF test (20), VFHQ-Test (49, second look) and test1.
  LivePortrait on the same board: 29 / 5 / 5.
- Speed: RTX 4050 laptop P95 13.05 ms = 2.87x GAGAvatar (rule 2.7x); Quadro RTX 5000 10.27 ms vs 27.15 ms.
- Known gaps: FVD loses on my_video (+21.5 %) and matric_comparison (+16.7 %); LivePortrait remains better on
  same-person appearance, video realism and mouth detail on VFHQ, at 2.4x GAGAvatar's cost.
- Live call app: r23a with the live lip fix and head-crop enrolment; eye fix offline only.
