# RealFT Avatar: a light real-frame fine-tuned 3D head avatar for semantic video calls

## Final system (frozen 30 Dec 2026)

The sender sends only face motion. The receiver redraws the caller's face from one photo with a 3D Gaussian head.
The final system is **r23a + sender lip fix + sender eye fix**:

- **Receiver:** GAGAvatar's one-photo Gaussian splat plus our own 8.0 M-parameter refiner (r23a), fine-tuned against
  real frames (Ava-256 studio captures and HDTF talking-head video) instead of only copying GAGAvatar's renders.
  Checkpoint and data are not distributed (Ava-256 is CC BY-NC; HDTF and VFHQ are third-party video).
- **Sender:** MediaPipe face landmarks (in the browser in the call app), mapped to FLAME. Per frame it sends 52
  blendshapes, a head rotation and a lip opening: about 97 bytes. Two small sender-side corrections:
  `tools/lip_retarget.py` (jaw from the real lip opening) and `tools/eye_retarget.py` (full-size blinks).
- **Speed (RTX 4050 laptop, P95 per frame, interleaved):** 13.05 ms vs GAGAvatar's 37.5 ms = **2.87x faster**
  (project rule: at least 2.7x).
- **Quality vs GAGAvatar** against real frames (`files/SCOREBOARD.md`): **26 wins, 1 loss, 12 level** over 39 scores
  on HDTF (20 test speakers), VFHQ-Test (49 clips, second look) and a phone clip. Face DISTS / LPIPS -12.6 / -21.9 %
  on HDTF and -16.6 / -26.9 % on the phone clip; expression error (AED) 21-45 % lower; FID 31-36 % lower on HDTF and
  the phone clip. The one loss is VFHQ SSIM (-0.6 %).
- **vs LivePortrait** (matted, same scorers): LivePortrait is better on same-person appearance and video realism, but
  has 5 scoreboard losses (4 of them cross-identity driving) and is 2.4x *slower* than GAGAvatar; ours is 6.5x faster
  than LivePortrait's receiver (10.3 vs 66.5 ms P95 on a Quadro RTX 5000).
- **Limits:** every test set has now been used for model choice, so these are development results, not a clean
  test. Video realism (FVD) loses to GAGAvatar on two of the author's phone clips (+17 to +22 %). The phone clips
  show one person.
- **Call app:** `callapp/` (browser video call; faces drawn on the server or on the viewer's laptop GPU, live lip
  fix). See `callapp/README.md`.

Full record, including every rejected run and refuted claim: `RESULTS.md` (from "Final system from 29 Dec 2026") and
`files/multiview-bench/FINAL_PROTOCOL.md` (pre-registered decision rules).

---

*Everything below is the original v1 design record (26 Nov - 6 Dec 2026), kept unchanged.*

## (v1 design record) Lightweight receiver: LivePortrait motion + FOMM-style renderer

A small neural renderer that replaces LivePortrait's receiver in the semantic video call, so the call can run in
real time on a **laptop RTX 3060** next to the MuseTalk lip sync.

**The sender and the payload do not change.** LivePortrait's motion extractor still sends 69 values per frame at
7 bits each (7.3 kbit/s at 15 fps). Everything built on those values keeps working: the semantic codec, the JSCC/VQ
work, the channel simulations, the quantisation sweeps and MuseTalk. Only LivePortrait's warping network (W) and
generator (G) are replaced, by a student network trained to copy them.

**Version note (6 Dec 2026).** The model now implemented and about to be trained is **v1** — see
`ARCHITECTURE.md` for what it is and what it measures. The prototypes described in this file as "v1" and "v2"
were **design studies P1 and P2** from 26-27 Nov, on a server that has since gone down; they are renamed here so
that "v1" means one thing only. v1 is P2's architecture, rebuilt from scratch, with a narrower dense-motion
U-Net (3.46 M params at width 32 against P2's 7.4 M) plus reference caching and two convention fixes.

Also superseded since 26 Nov, and **not** corrected in the body below, which is kept as the original design record:
the **lip-sync stage (MuseTalk) is being replaced** — every mention of it in this file is historical, and no budget
or timing here should be read as a current commitment. The deployment target has likewise moved from a laptop
RTX 3060 to two **RTX 2050 (4 GB)** laptops; see `UPGRADE_PLAN.md`. For what the video path actually costs with the
lip-sync stage excluded, see `ARCHITECTURE.md` section 8.

Status: v1 implemented, geometry-verified and benchmarked; **nothing trained yet**. Section 8 compares the plan
with published work: the approach is in the same efficiency class as the best lightweight methods, not ahead of
them, and its accuracy is unknown until trained.

---

## 1. Why: LivePortrait's receiver is the bottleneck

Measured on the server CPU (8 threads, fp32, untrained weights; speed does not depend on weights):

| LivePortrait part | Params | CPU time | Runs |
|---|---|---|---|
| Motion extractor (M) | 28.1 M | 68 ms | sender, every frame |
| Appearance extractor (F) | 0.8 M | 218 ms | receiver, once per call |
| **Warping network (W, 3D)** | 45.5 M | **1653 ms** | receiver, every frame |
| **Generator (G, SPADE, 512 px)** | 55.4 M | **2738 ms** | receiver, every frame |

W + G together cost **1234 GFLOPs per frame** (about 0.62 TMAC). On the RTX 3090 this was 41 ms per frame (21.5 ms
with TensorRT); on a laptop RTX 3060 it is expected to be several times slower, which leaves no room for MuseTalk.

## 2. Architecture

```
reference image ─► SourceEncoder ─► feature pyramid 256/128/64 px          (once per call)

69 values ─► LivePortrait composition ─► 21 keypoints x_s, x_d (3D)        (per frame, unchanged code)
                                         + head pose R, scale
          ─► DenseMotion25D (64x64): heatmaps, depth cue, local affine motion,
                                     mask over 22 parts, residual flow, occlusion x3
          ─► warp the feature pyramid ─► GeneratorLite ─► 256x256 frame (optional 512 head)
```

| Part | Design | Reason |
|---|---|---|
| Keypoints | LivePortrait's 21 transformed keypoints, composed from the payload exactly as `receiver.py` does (relative motion, stitching). Their x, y are FOMM's 2D coordinates (x right, y down, in [-1, 1]) | no new payload; LivePortrait's pose control kept |
| Local affine motion | per-keypoint 2x2 map from the sent pose: top-left block of (s_s / s_d) R_s^T R_d (FOMM's "Jacobians", for free) | FOMM's warps need local rotation/scale; costs no bits |
| Depth cue | driving heatmaps weighted by keypoint depth (StreamFace §2.5) | keeps some 3D information at 2D cost ("2.5D") |
| Dense motion | FOMM hourglass on a 64x64 grid, softmax mask over 22 parts (21 keypoints + background) | the 3D volume (16x64x64, 7x7x7 convs) is most of W's cost |
| Flow refinement | small residual flow + occlusion maps at 64/128/256 (MobilePortrait, StreamFace) | fixes what keypoints alone cannot express |
| What is warped | the reference's **feature pyramid**, not its pixels | warped 128/256 px features keep detail as skip connections |
| Generator | **plain 3x3 convolutions** with few channels, FP16, channels-last; 256x256 output, optional pixel-shuffle head to 512 | on a GPU, depthwise convolutions have few FLOPs but are memory-bound and slow; dense 3x3 convolutions use the tensor cores. MuseTalk works at 256 px anyway |
| Background | reference foreground mask + inpainted background, computed once per reference (MobilePortrait) | MobilePortrait found it important; added at step 8 of the plan |
| Left out | memory attention, recurrent state, extra latent `z`, Self-View Loop | they change the payload or add a lot of work; they belong to the StreamFace research track (section 7) |

Design study **P1** had the 2D dense motion with pose-derived local affine motion, the feature pyramid and a
depthwise-separable decoder. **P2** adds the depth cue, residual flow, multi-scale occlusion, plain-convolution
decoder and the optional 512 head. **v1, the model being trained, is P2's architecture** (rebuilt; see the version
note above and `ARCHITECTURE.md` for its measured numbers).

### P1 design study: size and speed (server CPU, 8 threads, fp32)

| Model | Params | GFLOPs / frame | ms / frame | Reference encode (once) |
|---|---|---|---|---|
| LivePortrait W + G | 100.9 M | 1234 | 4378 | – |
| P1, width 16 | 2.75 M | 6.1 | 56 | 4 ms |
| P1, width 24 | 2.88 M | 8.8 | 77 | 7 ms |
| P1, width 32 | 3.06 M | 12.4 | 92 | 11 ms |
| P1, width 48 | 3.56 M | 22.9 | 142 | 19 ms |

50–200x fewer FLOPs than LivePortrait. FLOPs count convolutions and matrix products only (multiply-add = 2 FLOPs,
`torch.utils.flop_counter`); grid_sample is not counted, so measured time is the number to trust. **GPU timings
are still missing** (the server GPU is down): the width of the final model is chosen from milliseconds measured on a
laptop RTX 3060, not from FLOPs.

Checked: identical keypoints give an identity warp (max error 3e-7); shifted keypoints shift the sampling exactly;
the pose-derived local affine map is correct for a known rotation and scale.

### Where the savings come from (P2 design study, width 32)

FLOPs per frame, computed from every layer's shapes (multiply-add = 2 FLOPs). These are for the P2 design study; the
implemented model (`lite/model.py`) measures **17.2 GFLOPs and 3.46 M params at width 32**, and 7.1 GFLOPs and
2.83 M params at width 16 (`tools/bench.py`, measured 9 Dec 2026 on a Quadro RTX 6000; the earlier figures of
25.5 GFLOPs / 7.4 M were from a wider dense-motion U-Net that is no longer the default):

| Part | LivePortrait | P2, width 32 | Reduction |
|---|---|---|---|
| Motion / warping (W) | 342 GFLOPs | 4.8 GFLOPs | ~71x |
| Generator (G) | 892 GFLOPs | 17 GFLOPs | ~52x |
| **Total** | **1234 GFLOPs** | **21.8 GFLOPs** | **~57x** |

- **Warping, 3D volume to 2D grid.** LivePortrait's motion network works on a 3D feature volume (32 x 16 depth
  slices x 64 x 64): its mask is a 7x7x7 3D convolution (140 GFLOPs) and its hourglass uses 3x3x3 3D convolutions
  (191 GFLOPs). On a 64 x 64 2D grid the same jobs cost 1.9 and 2.6 GFLOPs: the 16 depth slices disappear and the
  kernels shrink (343 to 49 and 27 to 9 taps). The 3D information is kept in the motion description instead: the
  keypoints are still 3D, the local rotation/scale comes from the sent pose, and a depth-cue channel marks near and
  far keypoints.
- **Generator, thin decoder plus warped detail.** LivePortrait's generator spends 377 GFLOPs in six SPADE blocks
  (8 convolutions each: SPADE computes its own per-pixel scale and bias for every normalisation) and 504 GFLOPs
  upsampling to 128 and 256 px with 128 channels, because it must re-create fine detail from warped 64 px features
  alone. P2 (and v1) also warp the reference's 128 and 256 px features and feed them in as skips, so detail is copied from
  the reference rather than regenerated, and a thin decoder (plain blocks, 64/32 channels) is enough.
- **The 512 output is not the cost.** LivePortrait computes at 256 internally and pixel-shuffles to 512 at the end
  (0.9 GFLOPs); the savings come from channels and SPADE, not resolution.
- **Unchanged:** the sender, the payload, and the once-per-call reference encoding. All savings are on the
  receiver, which is about 90% of LivePortrait's per-frame cost.

### Estimated time per frame on the RTX 3090 (FP16)

**Superseded by measurement** — see `ARCHITECTURE.md` section 3 for v1 measured on a Quadro RTX 6000. Kept for
the record. LivePortrait's numbers were measured on this 3090; P2's
are derived from its op count (~200 GPU kernels per frame), FLOPs and memory traffic (~25-40 MB written per frame).

| | LivePortrait (measured) | P2, width 16-32 (estimated) |
|---|---|---|
| Warp + generator | 35.7 ms eager (W 11.9 + G 23.8); about 18 ms with TensorRT | ~1.5-4 ms |
| Keypoint composition + stitching | ~1 ms | ~1 ms (same code) |
| Copy frame to CPU | 3.0 ms (512 x 512) | ~0.3 ms (256 x 256) |
| **Receiver total** | **39.8 ms eager, 21.6 ms TensorRT** | **~3-6 ms eager, ~2-3 ms with CUDA graphs or TensorRT** |

That is about 7-13x faster, not the 57x the FLOPs suggest: LivePortrait is compute-bound (1234 GFLOPs in 35.7 ms is
about 35 TFLOPS, near the card's limit), while a model this small is limited by launching ~200 small GPU operations
one by one (assumed ~10-15 us each in plain PyTorch). For the same reason the width barely changes GPU time.
Consequences: the 3090 call's video path would drop from 61.5 ms to roughly 45 ms (MuseTalk and the motion extractor
remain); the renderer would keep the GPU busy ~5-8% of the time at 15 fps instead of ~60% (less heat on a card with
a dead fan); on a laptop RTX 3060, very roughly 6-12 ms.

## 3. Training recipe

The training recipe matters more for accuracy than the architecture details.

| Item | Choice |
|---|---|
| Data | **HDTF** first, then **CelebV-HQ** for identity variety (section 3.1); cropped exactly like our pipeline (256x256 face crops). Our own test clips (testing_20s etc.) are for evaluation only, never training |
| Pairs | source and driving frame from the same video (self-reenactment, as FOMM is trained) |
| Teacher pass (offline, once) | LivePortrait's motion extractor gives the 69 values per frame; the receiver's composition gives x_s, x_d, R, scale; LivePortrait renders its output for the same pair. All stored to disk, so the teacher never sits in GPU memory during training |
| Targets | the **real** driving frame and **LivePortrait's** output (distillation) |
| Losses | VGG-19 perceptual pyramid + L1 against the real frame; LPIPS / perceptual against the teacher; extra perceptual loss on **eye and mouth crops** (the mouth matters for lip sync); later a light multi-scale PatchGAN for sharpness |
| Stages | 1) 256 px, no GAN, until the motion is right; 2) fine-tune with the GAN; 3) optionally the 512 head |
| Early risk test | before full training, a short run comparing quality with LivePortrait's 21 implicit keypoints alone. MobilePortrait found implicit keypoints alone much worse at low compute (FID 48.3 vs 29.2 with mixed keypoints, section 8); ours come from LivePortrait's large motion extractor, so the risk may be smaller, but it is measured first |
| Per-user fine-tuning | after the general model: a short fine-tune on about a minute of the user's own video, done once before calls (SuperFace showed identity-specific students keep quality at 6 GFLOPs). In a call the person on camera is known, so this is likely the biggest accuracy gain available |
| Background | precomputed foreground mask + inpainted background, once per reference (MobilePortrait found it important) |
| Precision | BF16/FP16 autocast; small models, so batch size is limited by activations, not weights |
| Widths | train 2–3 widths and pick the best quality that meets the 3060 time budget |

### 3.1 Datasets

Nothing is downloaded yet (27 Nov 2026); the code has only been tested on 25 s of `files/testing_example.mp4`.

| Dataset | Size | Quality | Licence / access | Role |
|---|---|---|---|---|
| **HDTF** (CVPR 2021) | ~400 videos, 15.8 h, ~362 people | 720p/1080p, frontal, news-style talking heads: close to a video call | research release as YouTube links + time stamps (github.com/MRzzm/HDTF); mirrors (e.g. Hugging Face) avoid dead links. One mirror states CC BY 4.0: confirm on the official repository | **main dataset, first** |
| **CelebV-HQ** (ECCV 2022) | 35,666 clips, 15,653 people | at least 512x512 | **non-commercial research only**; YouTube-based, the authors provide the full set on request | **identity variety, second** |
| VoxCeleb2 | 1 M+ utterances, 6,000+ people | mostly low resolution (often used at 256 px) | used to be freely downloadable; current access unclear | optional, not planned |

- **Why CelebV-HQ rather than VoxCeleb:** a one-photo model must generalise to new faces, and HDTF has only ~362
  people. CelebV-HQ adds ~15,000 people at better quality than VoxCeleb. The comparable papers train on it too:
  MobilePortrait (CelebV-HQ + VFHQ + VoxCeleb2, 21k+ identities) and SuperFace's teacher (CelebV-HQ). Per-user
  fine-tuning (section 3) also makes up for limited identity variety.
- **Order:** a first full run on HDTF alone; CelebV-HQ added once that works.
- **Size:** at 10 fps and ~20 kB per 256x256 frame, HDTF's 15.8 h is ~570,000 frames, **~11 GB**. That fits Kaggle's
  20 GB working space only just; `make_clips.py --fps 5` halves it.
- **Evaluation data, never trained on:** held-out HDTF videos (5% of source videos, split automatically by
  `lite/data.py`) and our own clips (`testing_20s_256.mp4`, `testing_example.mp4`, `example_256.mp4`), scored with
  `pipeline/compare_videos.py` like all earlier results.
- **Licence:** both are fine for FYP research. CelebV-HQ is non-commercial only, so a model trained on it could not
  ship in a commercial product (e.g. StreamFace) without separate, cleared data.

## 4. Training hardware

The department offers an **RTX 4080 (16 GB)** or an **RTX 3090**. **Recommendation: the RTX 4080.**

- Roughly 1.3–1.5x the FP16/BF16 training throughput of a 3090 (spec-sheet ratio, not measured here), and lower power
  (320 W vs 350 W). Our own 3090 has crashed five times from overheating, so a newer card in good condition matters.
- 16 GB is enough: the student has 3–10 M parameters and the teacher outputs are precomputed. Batch 16+ at 256 px;
  batch 4–8 with gradient accumulation at 512 px.
- Note: an RTX 3090 normally has **24 GB**, not 16 GB; check which card is actually offered. The 3090's extra memory
  would only matter for large-batch training at 512 px, which this plan does not need.

## 5. Evaluation

- Self-reenactment on held-out clips with our existing tool `pipeline/compare_videos.py`: PSNR, SSIM, LPIPS, FID
  against the original, and the same against LivePortrait's output.
- The metrics the field reports, so results can sit next to published ones: AKD (keypoint distance), HPD (head-pose
  distance), AED (expression distance), CSIM (identity similarity), plus cross-identity HPD/AED. Published numbers
  (MobilePortrait, SuperFace) are listed as "reported", not re-run, since their test sets and FLOP counting differ.
- Speed on a laptop RTX 3060, first the renderer alone (FP16), then inside the full call (`run_live.py`) next to
  MuseTalk.
- Target: LPIPS close to LivePortrait's on the same clips (LivePortrait at 7 bits: LPIPS 0.096 on testing_20s)
  at a renderer time that, with MuseTalk, fits 15 fps (66 ms per frame) on the 3060.

## 6. Plan

| Step | Work | Needs | Status |
|---|---|---|---|
| 1 | P1 design study: size, speed and geometry checks | – | done |
| 2 | **v1** model, data preparation, teacher pass, training code with smoke-test mode (TRAINING.md) | – | done, rebuilt and verified 6 Dec (ARCHITECTURE.md) |
| 3 | Data download and cropping (HDTF first, CelebV-HQ later; section 3.1); benchmark on a GPU and a 3060 laptop | storage, a GPU | next |
| 4 | Teacher pass: keypoints, poses and LivePortrait outputs to disk | Kaggle or department GPU | |
| 5 | Early risk test (implicit keypoints alone): a short training run | Kaggle or department GPU | |
| 6 | Stage 1 training (256 px) | department GPU | |
| 7 | Evaluation against LivePortrait; pick the width | | |
| 8 | GAN fine-tune; background priors; optional 512 head | | |
| 9 | Per-user fine-tuning (about a minute of the user's video) and its gain over the general model | | |
| 10 | Integration: `--renderer lite` in `run_live.py`, `run_offline.py` and the LivePortrait-encodec offline runner | | |

Open questions: how the department machine is accessed (SSH or a job queue), how much storage it has, and whether
it can download datasets directly.

## 7. Relation to StreamFace (Imansha's plan)

`StreamFace_Implementation_Plan.md` describes a full product version of the same idea: a new sender-side encoder
with an 86-value packet (15.8 kbit/s at 20 fps), memory attention, a recurrent state, background priors, 512 px
output on an RTX 2050, and the **Self-View Loop** (the sender compares its own mirror render with the camera and
corrects the next packet at no extra bit cost) as the research contribution.

- The renderer here corresponds to StreamFace's **stage S2a** (render at 256 px, distilled from LivePortrait), and
  v1 uses StreamFace's module names (`DenseMotion25D`, `GeneratorLite`) so the work carries over.
- One addition to StreamFace's design: its local motions are translation-only; the pose-derived local affine motion
  here costs no bits and is worth testing as an ablation.
- Kept out of this FYP work, pending a group decision: changing the payload (it would affect the JSCC/VQ and
  channel work built on the 69 values), the product/licensing parts, and the Self-View Loop (needs the full system
  and much more training compute).

## 8. Related work and what we can claim

Literature check, 26 Nov 2026. Numbers are as reported by each paper; FLOP-counting conventions are not always
stated, so close FLOP figures are not strictly comparable.

| Method | Compute per frame | Quality and notes |
|---|---|---|
| LivePortrait (2024, our teacher) | 1234 GFLOPs (our measurement) | high quality; real time only on a strong GPU |
| **MobilePortrait** (ByteDance, CVPR 2025) | **4 / 7 / 16 GFLOPs**; 25.5 / 40.8 / 67.7 M params; **5.9 / 6.4 / 15.8 ms on an iPhone 14 Pro** | 16G model: FID 29.2, PSNR 26.1, SSIM 85.9, AKD 1.30, HPD 0.40, AED 0.05 (same-identity), best HPD/AED/BCI in its table, PSNR below MCNet's 28.5. Not compared with LivePortrait. 50 neural + 106 facial landmarks fused into mixed keypoints, warps pixels (TPS-style), simple U-Nets, precomputed multi-view and inpainted-background features. Trained on 8x A100, 21k+ identities (VFHQ, CelebV-HQ, VoxCeleb2). Code release not confirmed |
| **SuperFace** (ByteDance, 2024) | teacher 600 GFLOPs at 512 px, **student 6 GFLOPs (-99%)** | **The same core idea as ours:** a 3D-warping teacher distilled into a student that replaces 3D convolutions with 2D ones and projects the 3D keypoints to 2D. The student is **identity-specific** (about 1 minute of data, 2-5 h of training per person); one student for 20 identities lost little identity similarity (CSIM 0.76 to 0.74). No FPS or parameter count reported |
| Gaussian head avatars (GAGAvatar NeurIPS 2024, LAM 2025, OMG-Avatar CVPR 2026: 85 FPS) | real time | a different approach driven by 3D face-model (FLAME) parameters; would change our payload |
| Generative face video codecs (ReGenVC 2026, Pleno-Generation, bidirectional and multi-reference codecs) | various | ReGenVC decodes in real time but needs 8 GPUs (distilled diffusion); most others are not lightweight |
| Talking Head Anime 4 (WACV 2025) | under 2 MB model, 30+ FPS at 512 px on gaming GPUs | distillation into a tiny per-character student (anime characters) |
| **v1 (implemented, untrained)** | **7.1-33.8 GFLOPs**, 2.83-4.50 M params; **5.3 ms eager / 2.15 ms CUDA-graph measured** on a Quadro RTX 6000 | unknown until trained |

**Literature re-check, 6 Dec 2026.** Four additions and one correction since 26 Nov:

| Method | Compute per frame | Quality and notes |
|---|---|---|
| **GVC-RT** (Aug 2026) | real-time 1080p on **one RTX 4090**: 123.1 fps encode, 55.1 fps decode | general video, not face-specific; replaces the de-tokeniser with a distilled lightweight variant. The nearest evidence that single-consumer-GPU generative coding is now practical |
| **GenRA** (Nov 2026) | not stated | ultra-low-bitrate generative video compression via representation adaptation |
| **Interactive Face Video Coding** (2023) | not stated | represents the face in a **14-dimension** facial semantic parameter space — i.e. far fewer values than our 69. Relevant as the lower bound on payload, if the payload were ever allowed to change |
| Hybrid scheme for face video compression (ACM, 2026) | not stated | pairs traditional coding with deep generative models, low bitrate, real time |
| *Correction* | | SuperFace is published: **ICCV 2025 Workshop (I-HFM)**, not only arXiv |

Conclusions, unchanged in substance but better supported:

1. **No one has distilled LivePortrait.** A targeted search for a faster/lightweight LivePortrait student
   returned nothing; the distillation work found is in adjacent areas (portrait relighting, 212 fps student from a
   74 fps teacher; presentation-attack detection; LiveTalk's few-step video diffusion). The specific contribution
   here — a drop-in receiver for an existing keypoint payload — is still unoccupied.
2. **Our efficiency class is still the right one, and still competitive.** Nothing found beats MobilePortrait's
   4 GFLOPs in the keypoint-warping class. For comparison, Face2Face-rho reports 37 GMACs at 1024 px and the
   neural-caching warping network 87 GFLOPs. v1 at 7.1-17.2 GFLOPs and 2.83-3.46 M params sits in the best class.
3. **The frontier of face *coding* has moved to diffusion, but out of our hardware class.** ReGenVC reaches ~26 kB
   against 250-280 kB for x264/x265 — but needs **8 GPUs**; GVC-RT needs a 4090. For a 4 GB laptop, keypoint
   warping remains the correct choice, and that is now an evidenced position rather than an assumption.

What this means:

1. **Efficiency: the same class, not the best.** 10-26 GFLOPs sits next to MobilePortrait (4-16) and SuperFace's
   student (6). We use far fewer parameters (5.5-7.4 M vs up to 68 M), but not less compute.
2. **Novelty: the core idea is not new.** Distilling a 3D-warping teacher into a 2D student is SuperFace's approach
   (2024). Its student is per-person; ours aims at any person from one photo, which is harder.
3. **Accuracy: a specific risk.** MobilePortrait's ablation found implicit keypoints alone much worse at low compute
   (FID 48.3 vs 29.2 with mixed keypoints). We use only LivePortrait's 21 implicit keypoints, though from
   LivePortrait's large, well-trained motion extractor rather than a small jointly trained one. Tested early
   (section 3).
4. **Training scale.** MobilePortrait trained on 8x A100 with 21k+ identities; we will have one RTX 4080. A general
   model on our data will likely land below LivePortrait and MobilePortrait in quality; per-user fine-tuning
   (section 3) is the main way to close the gap.

What is distinctive here:

- A **drop-in receiver for an existing semantic codec**: LivePortrait's 69-value payload is kept (7.3 kbit/s at
  7 bits), so the codec, channel and lip-sync work stays valid. None of the works above is built for that.
- Feature-pyramid warping with a local rotation/scale derived from the sent pose, at zero extra bits.

**The claim to make is a measured one:** "an N-times-faster receiver for a LivePortrait-based semantic call, at
LPIPS X from LivePortrait, with no change to the bitrate", not "the most efficient" or "the most accurate".

### Sources

- HDTF: [github.com/MRzzm/HDTF](https://github.com/MRzzm/HDTF),
  [CVPR 2021 paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_Flow-Guided_One-Shot_Talking_Face_Generation_With_a_High-Resolution_Audio-Visual_Dataset_CVPR_2021_paper.pdf),
  [Hugging Face mirror](https://huggingface.co/datasets/global-optima-research/HDTF/blob/main/README.md),
  [processed mirror](https://github.com/kedreamix/hdtf); statistics as reported in [EMO](https://arxiv.org/pdf/2402.17485)
- CelebV-HQ: [github.com/celebv-hq/CelebV-HQ](https://github.com/celebv-hq/CelebV-HQ), [arXiv 2207.12393](https://arxiv.org/abs/2207.12393);
  VoxCeleb2: [arXiv 1806.05622](https://arxiv.org/pdf/1806.05622)
- MobilePortrait: [arXiv 2407.05712](https://arxiv.org/abs/2407.05712) ([HTML v3](https://arxiv.org/html/2407.05712v3)),
  [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Jiang_MobilePortrait_Real-Time_One-Shot_Neural_Head_Avatars_on_Mobile_Devices_CVPR_2025_paper.html)
- SuperFace, *Superior and Pragmatic Talking Face Generation with Teacher-Student Framework*:
  [arXiv 2403.17883](https://arxiv.org/html/2403.17883)
- LivePortrait: [arXiv 2407.03168](https://arxiv.org/html/2407.03168v1)
- GAGAvatar: [arXiv 2410.07971](https://arxiv.org/html/2410.07971v1); LAM: [arXiv 2502.17796](https://arxiv.org/html/2502.17796v1);
  OMG-Avatar: [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Ren_OMG-Avatar_One-shot_Multi-LOD_Gaussian_Head_Avatar_CVPR_2026_paper.pdf)
- ReGenVC: [arXiv 2607.28144](https://arxiv.org/pdf/2607.28144); Pleno-Generation: [arXiv 2502.17085](https://arxiv.org/pdf/2502.17085);
  bidirectional facial animation codec: [arXiv 2503.09787](https://arxiv.org/pdf/2503.09787);
  multi-reference GFVC: [arXiv 2409.01029](https://arxiv.org/pdf/2409.01029);
  GFVC survey: [arXiv 2506.07369](https://arxiv.org/html/2506.07369v1)
- Talking Head Anime 4: [WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Khungurn_Talking_Head_Anime_4_Distillation_for_Real-Time_Performance_WACV_2025_paper.pdf)
