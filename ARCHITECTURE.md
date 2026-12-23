# LiteRenderer v1: implemented architecture and measured numbers

**Scope: v1 is the RECEIVER.** The sender's motion extractor is deferred to v2; nothing
below counts it. The receiver is the whole of v1: reference encoding once per call, then
per frame the keypoint composition, the render, and the frame out.

**Scope: HUMAN faces only.** LivePortrait also ships an animal pipeline -- separate
checkpoints and an XPose landmark model -- and v1 does not use it. Nothing in the student
is animal-specific, so this costs no architecture: it means the teacher is the human
`liveportrait/` checkpoints, the detector is `buffalo_l`, training data is human talking
head video, and `liveportrait_animals/` plus `xpose.pth` (1.4 GB) are never downloaded.
LivePortrait's `Cropper` defaults to `image_type='human_face'` and imports XPose lazily
inside the animal branch, so the absent animal weights cannot be reached from our path.

**This is v1 — the model that goes to training.** Rebuilt from scratch on the new server
(6 Dec 2026) after the original machine went down for maintenance. This file records what the
code actually is and what it actually measures, as distinct from the plan in `README.md`.

v1 is the architecture `README.md` called "v2", rebuilt. The two prototypes described there
are renamed **P1** and **P2** (design studies, 26-27 Nov) so that "v1" means one thing only.
v1 differs from P2 as built: a narrower dense-motion U-Net (3.46 M params at width 32 against
P2's 7.4 M), reference caching, and the two convention fixes in section 5.

**Status: architecture and training pipeline built and verified; nothing trained.** No
dataset has been downloaded and no real teacher pass has been run. All numbers below are
speed and size, which do not depend on the weights, so they are measurable with an
untrained model.

---

## 1. Files

| File | Contents |
|---|---|
| `lite/blocks.py` | `make_coordinate_grid`, `kp2gaussian`, `SameBlock2d`, `DownBlock2d`, `UpBlock2d`, `ResBlock2d`, `Hourglass` (2D U-Net, FOMM's channel schedule) |
| `lite/kp.py` | the payload -> motion description: `local_affine_2x2`, `split_kp`, `depth_scale` |
| `lite/motion.py` | `DenseMotion25D`: 64x64 flow, 22-part mask, depth cue, residual flow, 3 occlusion maps |
| `lite/generator.py` | `SourceEncoder` (feature pyramid 256/128/64), `GeneratorLite` (plain 3x3, optional 512 head), `warp_with` |
| `lite/model.py` | `LiteRenderer`: the drop-in replacement for LivePortrait's W + G |
| `lite/compose.py` | receiver composition: device-native rotation matrices, relative-motion composition, stitching — CUDA-graph safe |
| `lite/data.py` | datasets: the on-disk pair layout, the by-video split, and a synthetic set for offline smoke tests |
| `lite/losses.py` | VGG-19 pyramid, perceptual/L1, eye and mouth region losses, multi-scale PatchGAN |
| `tools/check_geometry.py` | 18 correctness checks, no data or weights needed |
| `tools/bench.py` | params / FLOPs / ms for the student **and** LivePortrait's W + G on the same machine |
| `tools/bench_receiver.py` | the whole receiver per frame: upload, composition, render, frame out; eager and graph-captured |
| `tools/memcheck.py` | GPU memory for inference and training, with and without the perceptual loss |
| `tools/sweep_motion.py` | sizes the dense-motion hourglass, one fresh process per config |
| `tools/teacher_pass.py` | runs LivePortrait offline to produce training targets; weights in place, verified on real video |
| `tools/train.py` | the three training stages, AMP, validation, resumable checkpoints, `--smoke` |

See `TRAINING.md` for how to run the training pipeline and what it still needs, and
`ARCHITECTURE_V2.md` for the proposed v2 endpoint architecture (20 FPS on the RTX 2050).
This file describes v1 as built and measured; v2 is not implemented.

The payload is untouched: the student consumes exactly what LivePortrait's receiver already
computes after composing a packet (`webrtc_conference/motion_codec.py`), namely `x_s`, `x_d`,
`R_s`, `R_d`, `scale_s`, `scale_d`. Sender, 69 values at 7 bits, codec, channel work and
the lip-sync stage are all unaffected.

## 2. Data flow

```
reference image (3x256x256) ──► SourceEncoder ──► f256 (w), f128 (2w), f64 (4w)   [once per call]

x_s, x_d, R_s, R_d, scale_s, scale_d                                              [per frame]
   │
   ├─ xy, z split                        (x,y drive the 2D grid; z becomes the depth cue)
   ├─ A = (s_s/s_d) R_d^T R_s            (local rotation/scale, row-vector form, zero bits)
   ▼
DenseMotion25D on 64x64
   ├─ 22 candidate warps: (grid - x_d_k) @ A + x_s_k, plus identity for background
   ├─ compress f64 to 4 channels, warp by all 22, concat motion heatmap + depth cue
   ├─ Hourglass ──► softmax mask over 22 parts ──► flow  (+ zero-init residual flow)
   └─ 3 occlusion maps  ──► 64, 128, 256 px
   ▼
GeneratorLite
   warp f64 x occ64 ──► 2 ResBlocks ──► up ──► cat(warp f128 x occ128) ──► up
   ──► cat(warp f256 x occ256) ──► refine ──► 3x3 conv ──► sigmoid ──► 256x256
                                                        (optional pixel-shuffle ──► 512)
```

Exact shapes, at width 32 (`w` = width, so 32/64/128 below scale with it):

```mermaid
flowchart TB
    subgraph SENDER["SENDER - unchanged"]
        M["LivePortrait motion extractor M<br/>28.1 M params"]
        PKT["69 values @ 7 bit<br/>7.3 kbit/s at 15 fps"]
        M --> PKT
    end

    subgraph ONCE["ONCE PER CALL - prepare_call()"]
        REF["reference image<br/>3 x 256 x 256"]
        SE["SourceEncoder<br/>0.10 M params, 0.6 ms"]
        F256["f256<br/>32 x 256 x 256"]
        F128["f128<br/>64 x 128 x 128"]
        F64["f64<br/>128 x 64 x 64"]
        CACHE["reference cache<br/>f_c 4x64x64, g_s 21x64x64,<br/>z_s, coordinate grid"]
        REF --> SE --> F256 --> F128 --> F64 --> CACHE
    end

    subgraph FRAME["EVERY FRAME"]
        COMP["LivePortrait composition<br/>unchanged receiver code<br/>x_s, x_d 21x3 | R_s, R_d | scale"]
        AFF["pose-derived local affine<br/>A = (s_s/s_d) R_d^T R_s, 2x2<br/>zero extra bits"]
        CAND["22 candidate warps<br/>(grid - x_d_k) @ A + x_s_k<br/>+ identity for background"]
        WARPF["grid_sample f_c by all 22<br/>22 x 4 x 64 x 64"]
        CUES["motion heatmap + depth cue<br/>22 x 2 x 64 x 64"]
        HG["Hourglass U-Net<br/>132 -> 164 ch, 4 scales 64->4 px<br/>2.62 M params, 3.8 GFLOPs"]
        MASK["mask 7x7 -> 22, softmax"]
        RES["residual flow 7x7 -> 2<br/>zero-init, tanh x 0.1"]
        OCC["occlusion 7x7 -> 3, sigmoid<br/>at 64, 128, 256 px"]
        FLOW["deformation<br/>64 x 64 x 2"]
        COMP --> AFF --> CAND --> WARPF --> HG
        CUES --> HG
        CAND --> FLOW
        HG --> MASK --> FLOW
        HG --> RES --> FLOW
        HG --> OCC
    end

    subgraph GEN["GeneratorLite - 0.74 M params, 13.4 GFLOPs"]
        B["warp f64 x occ64<br/>2 x ResBlock2d(128) @ 64"]
        U1["upsample 2x, concat warp f128 x occ128<br/>conv 3x3: 192 -> 64 @ 128"]
        U2["upsample 2x, concat warp f256 x occ256<br/>conv 3x3: 96 -> 32 @ 256"]
        OUT["refine + conv 3x3 -> 3, sigmoid<br/>3 x 256 x 256"]
        H512["optional: PixelShuffle head<br/>3 x 512 x 512"]
        B --> U1 --> U2 --> OUT --> H512
    end

    PKT -.->|"network"| COMP
    CACHE --> WARPF
    CACHE --> CUES
    F64 --> B
    F128 --> U1
    F256 --> U2
    FLOW --> B
    OCC --> B
    OUT --> MT["lip-sync stage<br/>(being replaced)<br/>then display"]
```

Two conventions are pinned down in the code because getting them wrong is silent:

* **`align_corners=True` everywhere.** FOMM and LivePortrait build the grid with the `(n-1)`
  normalisation (the `align_corners=True` convention) but sample with `align_corners=False`;
  their trained weights absorbed the resulting half-pixel mismatch. Training from scratch, we
  keep the pair consistent. This also applies to *resampling the flow* from 64 px up to 128
  and 256 px: with `align_corners=False` the corners move inward half a pixel, which shifts
  and shrinks the warp and blurs exactly the detail the feature pyramid exists to copy.
* **Backward warp.** `grid_sample` gives `out[p] = src[flow[p]]`, so adding `+s` to the flow
  moves image content *left*. Checked on real pixels in both axes and both signs.

## 3. Measured: GPU

Quadro RTX 6000 (sm_75, Turing), FP16 autocast, channels-last, batch 1, 256x256 output,
median of 50 iterations. LivePortrait's W + G instantiated from `src/config/models.yaml`,
untrained, on the same card.

| Model | Params | GFLOPs/frame | ms/frame | as CUDA graph | fps |
|---|---|---|---|---|---|
| **LivePortrait W + G** | 100.9 M | 1233.6 | **42.9** | – | 23 |
| &nbsp;&nbsp;W only | 45.5 M | 342.1 | 15.4 | | |
| &nbsp;&nbsp;G only | 55.4 M | 891.6 | 27.4 | | |
| **v1, width 16** | 2.83 M | 7.1 | **5.3** | **2.15** | 188 / 466 |
| v1, width 24 | 3.09 M | 11.3 | 5.5 | 2.27 | 182 / 441 |
| v1, width 32 | 3.46 M | 17.2 | 5.8 | 2.75 | 172 / 364 |
| v1, width 48 | 4.50 M | 33.8 | 6.6 | 3.78 | 151 / 265 |

Reference encode, once per call: 0.6-3.6 GFLOPs, 0.41-0.56 ms.

**This confirms the plan's own prediction and its reasoning.** The README estimated "about
7-13x faster, not the 57x the FLOPs suggest", because a model this small is limited by
launching many small kernels rather than by arithmetic. Measured: **8.1x eager** at width 16,
and the cause is confirmed directly — **~250 kernel launches per frame at ~22 us each**, while
7.1 GFLOPs is ~0.2 ms of actual arithmetic. The card is idle most of the frame.

Two caches cut that launch count (added 6 Dec, bit-identical output, verified): the
coordinate grid is built once per device instead of three times per frame (250 -> 214
launches, and this helps training too), and `LiteRenderer.prepare_call` keeps the
reference-only tensors — compressed `f64`, source heatmaps, source depth — for the whole
call instead of recomputing them per frame (214 -> 198). The time gain is small and within
run-to-run noise, because the removed operations were cheap 64x64 element-wise ones; the
launch cost that matters is the hourglass convolutions. It is kept because it is free and
because a laptop GPU with a slower host side has more to gain.

Replaying the frame as one captured CUDA graph removes almost all of that overhead:
**5.3 -> 2.15 ms, i.e. 20x faster than LivePortrait W + G**. The README's "~2-3 ms with CUDA
graphs or TensorRT" is measured, not estimated, as of now.

The teacher numbers also validate the measurement setup: params (100.9 M total, W 45.5 M,
G 55.4 M) and FLOPs (1233.6) match the README's independently measured figures exactly.

### Per-part, and where the time actually goes

| Part | LivePortrait | lite w=16 | lite w=32 |
|---|---|---|---|
| Motion / warping (replaces W) | 342.1 GFLOPs, 15.4 ms | 3.8 GFLOPs, 3.63 ms | 3.8 GFLOPs, 3.63 ms |
| Generator (replaces G) | 891.6 GFLOPs, 27.4 ms | 3.4 GFLOPs, 1.41 ms | 13.4 GFLOPs, 2.03 ms |

Two findings worth acting on:

1. **The motion network, not the generator, is the time bottleneck** (3.6 ms vs 1.4-2.0 ms)
   even though at width 32 it uses 3.5x fewer FLOPs than the generator. It is the most
   launch-heavy part: a U-Net of many small layers plus a 22-way `grid_sample`. If the 3060
   budget is tight, shrink the motion hourglass (`motion_block_expansion`,
   `motion_num_blocks`) first; reducing generator width buys very little.
2. **Motion cost is independent of width** (3.8 GFLOPs at every width), because `f64` is
   compressed to 4 channels before it enters and the hourglass is sized independently. Width
   therefore trades generator capacity against almost nothing in motion cost -- which is why
   total time moves so little from width 16 to 48.

## 4. Measured: CPU

8 threads, FP32, for comparison with the README's existing CPU table (a different machine,
so the small differences are expected).

| Model | Params | GFLOPs | ms/frame | README's figure |
|---|---|---|---|---|
| LivePortrait W + G | 100.9 M | 1233.6 | 4585 | 4378 |
| &nbsp;&nbsp;W only | 45.5 M | 342.1 | 1688 | 1653 |
| &nbsp;&nbsp;G only | 55.4 M | 891.6 | 2826 | 2738 |
| v1, width 16 | 2.83 M | 7.1 | 81 | 56 (P1) |
| v1, width 32 | 3.46 M | 17.2 | 161 | 92 (P1) |

The teacher agrees within ~5%, which cross-validates the harness. v1 is slower than the P1
design study because it adds the depth cue, the residual flow and multi-scale occlusion.

## 5. Verification

`./lite-venv/bin/python "Lightweight model/tools/check_geometry.py"` -> **18/18 pass**, with
no weights and no data:

* identical keypoints give an identity warp (max error 3.0e-07)
* the per-keypoint warp candidates are exact translations (1.2e-07)
* the 3x3 pose map reproduces LivePortrait's own keypoint equations, using
  LivePortrait's `get_rotation_matrix` (9.5e-07), and the 2x2 block is its in-plane part
* equal pose/scale gives the identity affine; a pure 20 deg roll gives a 20 deg 2D rotation
* an identity flow reproduces the source at 64, 128 and 256 px (2.9e-05 after upsampling)
* a known flow moves real pixels by the right number of pixels, in the right direction, on
  both axes and both signs
* forward shapes and output range at widths 16/32 and with the 512 head
* the 22-part mask sums to 1; every parameter receives a finite gradient

Two bugs were found this way and fixed:

* `warp_with` resampled the flow with `align_corners=False`, which misaligned the 128 and
  256 px features against the 64 px flow (identity-warp error 9.7e-01 -> 2.8e-05).
* `encode_source` carried a `@torch.no_grad()` decorator, which would have silently excluded
  the source encoder from training's backward pass.

The model is also initialised to **start as a pure keypoint warp**: the residual flow is
zero-initialised and occlusion starts near 1. Training then learns only the correction
instead of first undoing random flow, and the geometry is verifiable on an untrained model.

## 6. Built but not yet run on real data

The training pipeline exists and is verified end to end (`TRAINING.md`): data layout,
by-video split, the four-term objective, the GAN stage, the 512-head stage, AMP,
validation, montages and resumable checkpoints. The integration test now runs the **real**
teacher -- LivePortrait's own weights, loaded strictly -- over video, writes pairs to disk
and trains from them; the loss falls and checkpoints are written.

What it still needs, none of which is architecture:

* **Pretrained VGG-19** (~550 MB, via torchvision) for the perceptual loss. Until it is
  present only `--smoke`/`--no-pretrained-vgg` work, whose loss numbers are meaningless.
* **Video**: HDTF then CelebV-HQ (README 3.1). Nothing downloaded.
* `insightface` + `onnxruntime-gpu` for face alignment in the teacher pass (`--crop`).

Still not built, by design:

* **Background priors** (foreground mask + inpainted background): README step 8.
* **Per-user fine-tuning**: README step 9.
* **Integration** (`--renderer lite`): README step 10.
* **The early risk test** (implicit keypoints alone, README plan step 5) — the first thing
  to run once data exists, because it decides whether the architecture needs landmarks.

## 7. Environment

Rebuilt on this server; nothing from the old machine was available.

* `./lite-venv` — Python 3.12.3, torch 2.15.0+cu132, numpy 1.26.4, opencv 4.10.
* GPUs: 2x Quadro RTX 6000 (24 GB) + 1x Quadro RTX 5000 (16 GB), all sm_75 (Turing),
  all idle. FP16 tensor cores yes, **BF16 no** — training must use FP16 autocast with a
  grad scaler, not the BF16 the README's plan assumed for a 4080.

## 8. Memory and storage (measured 6 Dec 2026)

### GPU memory: not a constraint

`tools/memcheck.py`, peak allocated, 256x256, FP16 autocast, Adam + GradScaler.

| | width 16 | width 32 |
|---|---|---|
| Inference, per peer in a call | 61 MiB | 111 MiB |
| &nbsp;&nbsp;of which weights / reference pyramid | 10.8 / 4.3 MiB | 14.0 / 7.9 MiB |
| Training, L1 only | 89 MiB per sample | 164 MiB per sample |
| Training, + VGG-19 perceptual (to relu4_4) | 138 MiB per sample | 186 MiB per sample |

Per-sample cost is flat from batch 8 upwards, i.e. activations dominate and weights are
negligible, as the plan assumed. Practical batch sizes with the perceptual loss:

| Batch | width 32 + VGG | fits 24 GB | fits 16 GB |
|---|---|---|---|
| 16 | 3.0 GiB | yes | yes |
| 32 | 6.0 GiB | yes | yes |
| 64 | 11.9 GiB | yes | yes |
| 128 | OOM | no | no |

So **batch 64 at width 32 with the perceptual loss fits even the 16 GB card** — far more
headroom than the README's "batch 16+ at 256 px". Batch size will not be what limits
training here; data and wall-clock will be. With all three GPUs free, two RTX 6000s can
also run DDP, or three widths can be trained in parallel.

### What the receiver costs, end to end

`tools/bench_receiver.py`, Quadro RTX 6000, FP16, batch 1, 256 px, median of 60. This is the
**whole receiver**, not the renderer in isolation: `tools/bench.py` measures the renderer
because that is the like-for-like comparison against LivePortrait's W + G, but a call also
pays for the packet, the composition and getting the frame to the display.

| Stage, every frame | width 16 | width 32 | replaced by v1? |
|---|---|---|---|
| packet upload (70 floats, H2D) | 0.047 ms | 0.069 ms | no |
| keypoint composition + stitching | 1.10 ms | 1.42 ms | no — unchanged LivePortrait maths |
| **render** | 4.31 ms | 5.82 ms | **yes** |
| frame out (D2H, uint8 256 px) | 0.18 ms | 0.21 ms | no |
| **eager total** | **5.47 ms** | **7.37 ms** | |
| compose + render as one CUDA graph | 1.99 ms | 2.73 ms | |
| **deployed total** (H2D + graph + D2H) | **2.20 ms** | **3.00 ms** | |
| fps ceiling from this path alone | 455 | 334 | |
| peak VRAM | 98 MiB | 200 MiB | |

Reference encoding, once per call: 0.84 ms, and it also replaces LivePortrait's appearance
extractor F (0.8 M params, 3.47 ms). Against LivePortrait's receiver — 42.9 ms for W + G plus
the same ~1.5 ms composition and frame copy, so ~45 ms — the deployed v1 receiver at 2.2-3.0 ms
is roughly a **15-20x receiver speedup, measured, with the fixed costs included**.

Two findings worth keeping:

1. **A quarter of the receiver is work we did not replace.** Composition, upload and frame-out
   are 1.28-1.73 ms, about 23-24% of the eager frame. By Amdahl, even a free renderer would
   only reach ~1.7 ms, so the renderer is no longer where receiver-side effort pays. This also
   bounds what further width reduction can achieve.
2. **`lite/compose.py` exists to unblock CUDA graphs, not to speed up arithmetic.**
   LivePortrait's `get_rotation_matrix` allocates `ones`/`zeros` on the host and copies them to
   the device every frame, which makes graph capture *illegal*:
   `Cannot copy between CPU and CUDA tensors during CUDA graph capture`. `lite/compose.py`
   writes the same transposed Rz @ Ry @ Rx product in closed form, with no host allocation and
   no matmul. Eager, it is only ~9% faster (1.10 vs 1.19 ms — the composition is launch-bound
   like everything else here). But it makes the whole per-frame GPU path capturable, and that
   is worth **5.41 -> 1.99 ms at width 16**. Its output is bit-identical to LivePortrait's
   (`0.000e+00` max error over pitch/yaw/roll including +/-179 degrees, det = 1, orthogonal),
   which matters because every trained weight and the whole codec depend on that convention.

Still unmeasured on the receiver: the packet upload is not pinned, so a full-frame capture
(including H2D) would need `pin_memory()`; and these are RTX 6000 numbers, not RTX 2050 ones.

### Host RAM: not a constraint

93 GiB total, 87 GiB available (85 GiB is reclaimable page cache), 8 GiB swap essentially
untouched. Other users currently account for ~0.3 GB.

### Disk: resolved — a dedicated 469 GB SSD

This is a **shared 7-user machine** (`agra`, `dhawala`, `nuwan`, `pasindu`, `praveen`,
`ranga`, `sasindi`), so `/` is contended. As of 6 Dec 2026 we have our own drive and that no
longer matters for project data.

| | Size | Used | Free | Note |
|---|---|---|---|---|
| **`/mnt/pasindu_drive`** (ext4, SSD) | 469 GB | 28 KB | **445 GB** | **ours**, `pasindu:pasindu` mode 700, in fstab (`defaults,nofail`) |
| `/` (ext4, LVM, NVMe) | 1.9 TB | 1.7 TB | 133 GB | 93% full, shared by all 7 users |
| `/mnt/sasindi_drive` (vfat, HDD) | 932 GB | 34 GB | 898 GB | another user's; not writable, and not wanted (see below) |
| `/boot` | 2.0 GB | 298 MB | 1.5 GB | — |

`/mnt/pasindu_drive` is `/dev/sda1` on a Micron 1300 SATA **SSD** (`ROTA=0`), which matters:
a dataloader reading hundreds of thousands of small JPEGs is random-read bound, and the
alternative 898 GB volume is a 5400 rpm HDD. Being ext4 rather than vfat also means no 4 GB
file-size cap, real ownership, and symlinks.

Our footprint on `/` is 8.6 GB (`lite-venv` 5.9, `.vscode-server` 1.6, `.cache/pip` 1.3,
repos 9 MB). The venv is deliberately left on `/`: a Python venv stores absolute paths in
`bin/` and `pyvenv.cfg`, so moving it breaks it.

Consequences for the training step, revised:

* **Put all datasets, teacher outputs and checkpoints on `/mnt/pasindu_drive`.** The full plan
  is now comfortable: HDTF at 256 px is ~11 GB of crops plus ~11 GB of teacher renders out of
  445 GB, so CelebV-HQ fits too.
* Raw 720p/1080p downloads no longer have to be deleted video by video, though cropping as
  you go is still tidier and faster.
* Keep **nothing large on `/`**: it is 93% full and shared, so another user can fill it and
  kill a long run. Checkpoint to the project drive and fail loudly on write errors.
* `/mnt/sasindi_drive` is a dead end by design, not by permission: vfat synthesises ownership
  from mount options (`uid=1013,gid=1013,umask=022` in fstab), so its owner cannot grant
  access with `chmod`/`chown` — only root could, by remounting.
* LivePortrait's weights are in `pretrained_weights/` (629 MB, SHA-256 verified against
  HuggingFace). The repo moved `KwaiVGI/LivePortrait` -> `KlingTeam/LivePortrait`, so a
  re-download must follow redirects. The animal models and `xpose.pth` (1.4 GB) are not
  needed and were skipped.
