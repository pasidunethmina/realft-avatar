# Training the lightweight receiver

Everything here runs on this server. Nothing is trained yet and no dataset has been
downloaded. The teacher's weights are in place and verified, and the whole pipeline has
been run end to end on real teacher output, so the only missing inputs are **video** and
a pretrained VGG-19.

Environment: `/home/pasindu/lite-venv` (torch 2.15.0+cu132). Project data belongs on
`/mnt/pasindu_drive` (469 GB SSD, ours); `/` is shared and 85% full.

---

## Full-frame v2.6 offline preview

Run from the project directory with matching camera footage, drive and rendered video.
Use the SemFace environment for MediaPipe. The optional sound track comes from the camera.
Omit `--side-by-side` for a portrait-only render. The output replaces any existing file at
the selected destination after successful encoding.

```bash
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:$LD_LIBRARY_PATH
/mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/compose_video3d.py \
  --source my_video.mp4 --side-by-side \
  --kp /mnt/pasindu_drive/after_finetune/v25_lipkp/drive_myvideo_37.npz \
  --render ~/lite_runs/gaga3d_v26_overnight/B_balanced/myvideo.mp4 \
  --out files/v2.6-background/myvideo-full.mp4 \
  --ffmpeg ~/lite-venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2
```

For Matric use `matric_comparison.mp4` and replace `myvideo` with `matric` in the paths.
This prototype assumes one subject and synchronized constant-frame-rate inputs.
The receiver needs each camera frame to supply the surrounding scene.

## v2 receiver preview with a cached room image

Add `--save-placement` to the existing `video_to_kp.py` command. The six camera
points come from the same tracking pass. For an older drive, prepare a JPEG and
backfill placement on the sender:

```bash
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:$LD_LIBRARY_PATH
/mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/prepare_scene3d.py \
  --source my_video.mp4 --ref-frame 44 \
  --kp /mnt/pasindu_drive/after_finetune/v25_lipkp/drive_myvideo_37.npz \
  --background files/v2.6-receiver/myvideo-room.jpg \
  --placement files/v2.6-receiver/myvideo-placement.npy
```

The JPEG generated from an occupied room uses inpainting where the caller
blocked the camera. A room-only JPEG can be supplied directly to
`render_video3d.py --background` if one is available. The receiver uses the drive,
cached room image and checkpoint. Pass the placement file only for a legacy drive.

```bash
~/lite-venv/bin/python -I tools/render_video3d.py \
  --kp /mnt/pasindu_drive/after_finetune/v25_lipkp/drive_myvideo_37.npz \
  --checkpoint ~/lite_runs/gaga3d_v26_overnight/B_balanced/best.pt \
  --background files/v2.6-receiver/myvideo-room.jpg \
  --placement files/v2.6-receiver/myvideo-placement.npy \
  --cuda-graph --out files/v2.6-receiver/myvideo-receiver.mp4
```

**Body plate (recommended, 14 Dec).** Keep the caller's real neck and clothes in the
JPEG and fade the render out below the chin, instead of stretching its bottom row:

```bash
/mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/prepare_scene3d.py \
  --source my_video.mp4 --ref-frame 44 \
  --kp /mnt/pasindu_drive/after_finetune/v25_lipkp/drive_myvideo_37.npz \
  --background files/v2.7-bodyplate/myvideo-bodyplate.jpg --keep-body
~/lite-venv/bin/python -I tools/render_video3d.py \
  --kp /mnt/pasindu_drive/after_finetune/v25_lipkp/drive_myvideo_37.npz \
  --checkpoint ~/lite_runs/gaga3d_v26_overnight/B_balanced/best.pt \
  --background files/v2.7-bodyplate/myvideo-bodyplate.jpg \
  --placement files/v2.6-receiver/myvideo-placement.npy \
  --body-plate --cuda-graph --out files/v2.7-bodyplate/myvideo-receiver.mp4
```

Matric: `--source matric_comparison.mp4 --ref-frame 21`, drive `drive_matric_37.npz`,
placement `matric-placement.npy`. `--body-plate` requires a plate made with `--keep-body`.

**Background photo (recommended over inpainting).** Add `--room <image>` to the
`prepare_scene3d.py` command. For the real room, take one photo with the camera in the
same position and lighting as the call, with nobody in view. Any other image works as
a virtual background. It is scaled and centre-cropped to the camera frame; the caller's
body is cut from the reference frame and placed on it. Without `--room` the old
inpainted plate is used.

The receiver reads no source camera video and runs no face detector.
It holds the last valid composite during brief failures and shows the room
if a face has been unavailable for over 250 ms. The exported receiver preview
is silent. Live audio, transport and browser integration are separate work.

## CUDA body plate and shoulder preview

Add `--cuda-composite` to the existing `--body-plate` render command. The
renderer blends on CUDA before downloading the video frame. For the moving
torso preview, run `tools/prepare_torso3d.py` with the SemFace environment,
the source clip, its reference-frame index and its `--placement` array. Save
`--torso-layer` as PNG and `--shoulders` as NPY. Pass both files to the CUDA
renderer along with a room-only image as `--background`. Example inputs and
outputs live in `files/v2.9/`.

`--teacher-yaw-weight` in `train3d.py` multiplies teacher weights for absolute
yaw ≥ 17° before normalizing the teacher portion of the sampler. The requested real fraction is preserved.

## Portrait motion and low-yaw quality

Use `render_video3d.py --reference-mode detail` with the v2.8 checkpoint,
a 37-keypoint drive, and `--cuda-graph`. The detail contribution is strongest
within 5° of the reference yaw and reaches zero at 17°. The renderer uses the
reference's tracked frame yaw when available and frontal yaw otherwise.
`--reference-mode warp` and `static` produce the reference baselines.
Use `render_teacher_drive.py` in the SemFace environment for GAGAvatar.

`tools/eval_face_motion.py` takes the stage-1 drive, an aligned real-data clip
directory and repeated `--render label=video.mp4` arguments. Use the SemFace
environment and the installation's GL library path. The JSON records masked
PSNR bands, aperture correlation and error, amplitude ratios, timing estimates,
and eye-closure frame F1. FLAME ratios use its own landmark definitions, so
their trend and timing are more comparable than absolute aperture size.

The trainer accepts `--charbonnier`, `--w-ms-ssim`, `--w-detail-rgb` and
`--w-reference-consistency` as independent ablations. The existing flags and
defaults continue to reproduce the baseline. For real targets, the added
losses use the existing head supervision mask. The visibility-gated loss
uses absolute yaw because the training samples store absolute yaw bands.

## v2 reference preparation for real video

`tools/video_to_kp.py --track-ref video` samples roughly eight frames per
second in the first two seconds. It favors face sharpness, a frontal pose,
open eyes and a closed jaw. If no candidate is available in that window,
it takes the first usable face later in the video. It tries up to three ranked
candidates if the reference tracker rejects a face. Explicit photos passed
to `--track-ref <image>` use that photo directly.

For video and photo references, the MediaPipe selfie segmenter runs once on
GAGAvatar's tracked 512 px crop. It darkens pixels with high background
confidence and preserves soft edges. Running on the saved crop keeps the mask
registered with the source keypoints. A mask that would remove too much of
the tracked foreground is rejected. The face motion still comes from the
original video. Pre-tracked `--avatar` inputs keep their original crop.

Install the pinned model once in the local cache. Stage 1 reads it from disk.

```bash
mkdir -p ~/.cache/lightweight-model
curl -fL https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite \
  -o ~/.cache/lightweight-model/selfie_multiclass_256x256.tflite
```

Pass `--ref-matte-model <path>` for a different installation path. Use
`--ref-frame 0 --no-ref-matte` with `--track-ref video` to reproduce the
old reference settings. Either flag can be used independently for an
ablation. The output NPZ records the selected frame in `avatar`, such as
`tracked:matric_comparison.mp4#21`. Use the new NPZ in the usual
`tools/render_video3d.py --kp ...` command. With `--side-by-side`, the left
panel is the fixed reference and the right panel is the render.

[MediaPipe Image Segmenter model documentation](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter#multi-class_selfie_segmentation_model)

---

## v2.1 architecture experiments

The medium backbone accepts four independent switches. Run the expression
conditioning ablation first and use the same split and initialization for
the other experiments.

| Switch | Change |
|---|---|
| `--expression-film` | Modulates the 16, 32 and 64 px decoder features from 100 FLAME expression, 3 jaw and 6 eye values |
| `--anatomical-heatmaps` | Adds 20 projected eye, lip and brow landmarks at 32 px. DenseMotion still uses the original 21 global points |
| `--local-refine` | Adds a narrow 64 px feature residual gated by the eye and mouth heatmaps. Requires anatomical heatmaps |
| `--reference-detail` | Caches high-pass reference RGB once and fuses it through the existing warp with an occlusion and confidence gate |
| `--w-expression-region` | Adds training-only RGB supervision around the moving eyes and lips. Requires anatomical heatmaps |

`tools/gaga_keypoints.py --face-landmarks` backfills a separate
`face_landmarks.npy` beside each training and holdout identity. Run it in
the same SemFace environment used for regular keypoint generation. The
expression codes are already in the teacher parameters. For real video,
regenerate the driving NPZ with `tools/video_to_kp.py` to include both
conditioning inputs. Baseline checkpoints still read the original NPZs.

Use `--init-from` with the existing medium checkpoint to start a new
ablation with a fresh optimizer. The added output projections start at
zero. For the 512 px phase, use `--size 512 --init-from <256 checkpoint>`
with the same architecture flags. The loader initializes the existing
PixelShuffle head by repeating the 256 px RGB weights for each subpixel.
Keep the reference at 256 px. Render with `tools/render_video3d.py
--cuda-graph` to use the replay path timed in RESULTS.md. For 512 px
quality evaluation pass `--size 512` to `tools/eval3d.py`.

---

## 0. What is already verified

| Check | Command | Result |
|---|---|---|
| Geometry and conventions | `tools/check_geometry.py` | 18/18 pass |
| Speed and size | `tools/bench.py` | 5.3 ms eager, 2.15 ms as CUDA graph (width 16) |
| Memory | `tools/memcheck.py` | 138-186 MiB per training sample |
| Motion-net sizing | `tools/sweep_motion.py` | see section 5 |
| Teacher weights | strict `load_state_dict` into `models.yaml` | F 0.84 M, M 28.12 M, W 45.53 M, G 55.37 M, S 0.05 M |
| Teacher renders a face | source + driving portrait -> `Teacher.render` | self-reenactment within 3.87/255 of the source |
| Teacher pass -> disk -> training | `tools/teacher_pass.py` (real weights) then `tools/train.py --data-root ...` | loss falls, checkpoints written |

Smoke test of the whole training loop, no data needed:

```bash
cd /home/pasindu
./lite-venv/bin/python "Lightweight model/tools/train.py" --smoke            # stage 1
./lite-venv/bin/python "Lightweight model/tools/train.py" --smoke --stage 2  # + GAN
./lite-venv/bin/python "Lightweight model/tools/train.py" --smoke --stage 3  # 512 head
```

`--smoke` uses synthetic pairs, batch 2, 12 steps and a **randomly initialised VGG**, so
the loss numbers are meaningless by design. It exercises every shape, code path,
optimiser step, validation pass and checkpoint write.

## 1. Prerequisites to a real run

1. ~~LivePortrait weights~~ **done.** 629 MB under
   `LivePortrait-encodec/pretrained_weights/`, every file verified against HuggingFace's
   LFS SHA-256:

   | file | size | what it is |
   |---|---|---|
   | `liveportrait/base_models/appearance_feature_extractor.pth` | 3.2 MB | F |
   | `liveportrait/base_models/motion_extractor.pth` | 107 MB | M (sender, v2) |
   | `liveportrait/base_models/warping_module.pth` | 174 MB | W -- what v1 replaces |
   | `liveportrait/base_models/spade_generator.pth` | 212 MB | G -- what v1 replaces |
   | `liveportrait/retargeting_models/stitching_retargeting_module.pth` | 2.3 MB | S |
   | `liveportrait/landmark.onnx` | 110 MB | 2D landmarks (cropping, evaluation) |
   | `insightface/models/buffalo_l/det_10g.onnx` | 17 MB | RetinaFace detector |
   | `insightface/models/buffalo_l/2d106det.onnx` | 4.8 MB | 106-point landmarks |

   The HuggingFace repo has been **renamed** `KwaiVGI/LivePortrait` ->
   `KlingTeam/LivePortrait`; the old URL still answers with a 307, so any download must
   follow redirects (`curl -L`).

   **Humans only.** v1 does not do animal faces, so `liveportrait_animals/` and
   `xpose.pth` (1.4 GB) are deliberately absent, and the training video must be human
   talking head footage (HDTF, CelebV-HQ). This is safe rather than fragile: `Cropper`
   defaults to `image_type='human_face'` and only imports XPose inside the animal branch,
   which `teacher_pass.py` never selects.
2. ~~Pretrained VGG-19~~ **done.** Cached 7 Dec 2026 at
   `~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth` (575 MB, 143.7 M params). The
   perceptual loss is real now; `--no-pretrained-vgg` leaves VGG randomly initialised and
   is for smoke tests only.
3. **Video**, cropped by the teacher pass. HDTF first, then CelebV-HQ (README 3.1).
4. ~~Face alignment~~ **done.** `insightface` and `onnxruntime-gpu` are installed and
   running on CUDA: 19 ms a frame, 52 frames/s, faces found in 40/40 test frames.

   **`--crop` is mandatory for HDTF, not optional.** HDTF clips are wide news shots at
   1280x720 or 1920x1080: the face is small, the framing differs per clip, and several
   have burned-in subtitles across the lower third. The centre crop that `teacher_pass.py`
   falls back to keeps all of that. LivePortrait's own cropper (scale 2.3,
   vy_ratio -0.125) produces the tight, aligned 256 px face the teacher was trained on,
   and incidentally crops the subtitles away. Training on centre crops would teach the
   student the wrong framing and some caption text.

   Installing these two is awkward: `insightface` pulls in the **CPU** `onnxruntime`,
   which shares a package directory with `onnxruntime-gpu` and shadows its CUDA provider,
   so `get_available_providers()` shows no CUDA. Uninstalling the CPU one breaks the
   shared files. What works:

   ```bash
   ./lite-venv/bin/pip install insightface onnxruntime-gpu
   ./lite-venv/bin/pip uninstall -y onnxruntime
   ./lite-venv/bin/pip install --force-reinstall --no-deps onnxruntime-gpu
   ```

   Check with `python -c "import onnxruntime;print(onnxruntime.get_available_providers())"`
   -- `CUDAExecutionProvider` must be in the list, or cropping falls back to CPU and the
   teacher pass takes days instead of hours.

The teacher renders at **512 px** (SPADE upsamples 2x), which is why frames are stored at
512 and stage 3 needs no second teacher pass.

A note on the split: with a **single** video in the data root, `split_videos` assigns it
to validation and training finds no pairs. That is the by-video split working as intended,
not a failure -- a real run has hundreds of clips.

## 2. Teacher pass

```bash
./lite-venv/bin/python "Lightweight model/tools/teacher_pass.py" \
    --videos /mnt/pasindu_drive/hdtf_raw \
    --out    /mnt/pasindu_drive/lite_data \
    --fps 10 --sources-per-clip 2 --crop
```

Produces, per clip:

```
clips/<video_id>/frames/%06d.jpg              real 512 px crops
clips/<video_id>/pairs/srcNNNN/source.jpg     the reference portrait
clips/<video_id>/pairs/srcNNNN/motion.npz     x_s,R_s,scale_s + per-frame x_d,R_d,scale_d
clips/<video_id>/pairs/srcNNNN/teacher/%06d.jpg   LivePortrait's render of that pair
```

Two design points:

* **Organised by source, not by frame.** A teacher render depends on the *(source,
  driving)* pair, so rendering all pairs would be O(N^2) per clip. Each clip gets a few
  source frames and the teacher renders every driving frame against each -- O(N) per
  source, and it mirrors a real call (one reference, many frames).
* **The composition is the receiver's, not a reimplementation.** `teacher_pass.py`
  replicates `webrtc_conference/motion_codec.py:AvatarRenderer.render` with the reference
  packet taken to be the source frame itself, which is what a receiver has after
  calibrating on the source. With `ref == source` the relative-motion equations collapse
  to applying the driving pose/expression/scale/translation to the source's canonical
  keypoints; the stitching network is applied as in the live path. Storing the *composed*
  values means training sees exactly the numbers a real receiver hands the renderer.

It is resumable: a clip whose `src0000/motion.npz` exists is skipped.

### Disk, measured

**62.5 kB** per 512 px JPEG at quality 95 -- measured from a real teacher pass, not
estimated. (The figure of ~20 kB that stood here and in `README.md` 3.1 was for 256 px
crops; we store 512 so stage 3 needs no second pass, and that is 3.1x the bytes.)

Frames are written once per clip, teacher renders once per *source*, so a clip costs
`frames x (1 + sources_per_clip)`:

| | at 5 fps | at 10 fps | at 15 fps |
|---|---|---|---|
| per hour of video, frames only | 1.1 GB | 2.3 GB | 3.4 GB |
| per hour, `--sources-per-clip 1` | 2.3 GB | 4.5 GB | 6.8 GB |
| per hour, `--sources-per-clip 2` | 3.4 GB | 6.8 GB | 10.1 GB |
| **HDTF** (17.07 h), `--sources-per-clip 2` | 58 GB | **115 GB** | 173 GB |
| **CelebV-HQ** (~65 h), `--sources-per-clip 2` | 219 GB | **439 GB** | 658 GB |

`/mnt/pasindu_drive` has 445 GB free, so HDTF fits comfortably at any setting and the
whole of CelebV-HQ does not fit beside it -- take a subset, or drop to `--fps 5`.
`--no-teacher-render` removes the teacher column entirely and trains against real frames
only, losing distillation.

### GPU time, measured

On one RTX 6000: motion extractor **8.4 ms** per driving frame, W+G render **50.3 ms**
per (source, driving) pair, JPEG encode 3.5 ms on CPU. So `--sources-per-clip 1` runs at
**15.2 frames/s** and `2` at **8.1 frames/s** on one GPU:

| | 1 source | 2 sources |
|---|---|---|
| HDTF at 10 fps (0.61 M frames) | 11 GPU-h (3.7 h on all three) | 21 GPU-h (7.0 h on three) |
| …plus face cropping at 19 ms/frame | +3.3 GPU-h | +3.3 GPU-h |
| CelebV-HQ at 10 fps (2.34 M frames) | 43 GPU-h (14 h on three) | 80 GPU-h (27 h on three) |

The teacher pass is resumable and the three GPUs are independent, so split the clip list
three ways with `CUDA_VISIBLE_DEVICES`.

## 2b. Running the teacher pass flexibly

`aberdeen` has seven users and the GPUs come and go. `tools/run_teacher.py` supervises
the pass instead of assuming a fixed allocation:

```bash
./lite-venv/bin/python "Lightweight model/tools/run_teacher.py" \
    --videos /mnt/pasindu_drive/hdtf_raw --out /mnt/pasindu_drive/lite_data \
    --fps 10 --sources-per-clip 2 --crop
```

* starts a worker on every GPU with room, adds one when a GPU frees up
* **yields**: if free memory on a card we are using drops below `--yield-below-mb`
  (2500 by default), our worker finishes its current clip and exits, handing the card back
* **does not barge in**: a GPU another job already has busier than `--max-util` (40%) is
  left alone unless `--share-busy` is passed
* restarts a worker that dies

Work is shared through claim files under `<out>/.claims/`, created with an atomic
`O_EXCL`, so any number of workers can share one clip list without duplicating or dropping
a clip. A claim whose owning process has died, or which is older than four hours, is taken
over -- otherwise one killed worker would strand its clip forever.

Stopping is always safe. `SIGTERM` (or Ctrl-C) lets each worker finish the clip it is on
rather than leaving half a clip, and the pass is resumable, so re-running picks up where
it stopped. Per-worker logs are `<out>/worker_gpu<N>.log`.

Verified on 6 Dec 2026 with another user holding GPUs 0 and 1 at 95-96%: the supervisor
started on GPU 2 only and left the other two alone.

## 3. Stages

```bash
# stage 1 -- no GAN, until the motion is right
./lite-venv/bin/python "Lightweight model/tools/train.py" \
    --data-root /mnt/pasindu_drive/lite_data --width 32 --batch 32 --steps 200000 \
    --out /mnt/pasindu_drive/lite_runs/w32_s1

# stage 2 -- GAN fine-tune, resuming stage 1
./lite-venv/bin/python "Lightweight model/tools/train.py" \
    --data-root /mnt/pasindu_drive/lite_data --width 32 --batch 16 --stage 2 \
    --steps 60000 --lr 1e-4 --resume /mnt/pasindu_drive/lite_runs/w32_s1/last.pt \
    --out /mnt/pasindu_drive/lite_runs/w32_s2

# stage 3 -- optional 512 head
./lite-venv/bin/python "Lightweight model/tools/train.py" \
    --data-root /mnt/pasindu_drive/lite_data --width 32 --stage 3 --batch 8 \
    --resume /mnt/pasindu_drive/lite_runs/w32_s2/last.pt \
    --out /mnt/pasindu_drive/lite_runs/w32_s3
```

**Stage 3 swaps the output head, so the resume is not strict.** `conv_img` changes from
a single `Conv2d` to `Conv2d + PixelShuffle`: its weights change both name and shape,
while the other 139 tensors are identical. `train.py` therefore keeps every tensor whose
name and shape still match, initialises the new head fresh, and skips the optimiser state
(it is tied to the old parameter set). A strict load would reject a perfectly good stage-2
checkpoint outright.

**Stage 3 does not replace the 256 px model.** It writes its own run directory, so
`w32_stage2/last.pt` stays on disk and keeps working. A stage-3 model outputs 512 px only
-- its head is the pixel-shuffle one -- so a 256 px frame comes either from the stage-2
checkpoint or by downscaling stage 3's output. For a real-time call the stage-2 model is
usually the one you want: the generator's last two levels do 4x the pixel work at 512.

**A stage counts its own steps.** `--steps` is that stage's budget, not an absolute
stopping point. A checkpoint handed over from an earlier stage carries that stage's step
counter, so `train.py` resets the count to 0 when `--resume` points outside the current
`--out`, and keeps it when resuming the same directory. Without this, stage 2's 60k budget
against stage 1's 125k counter made the loop empty and training exited **reporting
success** -- which is why `chain_train.py` now treats any stage that exits 0 in under a
minute as a failure rather than trusting the return code.

Stage 3 raises only the **target** resolution: the source stays 256 px because
`SourceEncoder`'s pyramid is built for it, while the driving frame and teacher render are
read at 512. Crops are stored at 512 precisely so this is possible without re-running the
teacher pass.

**FP16, not BF16.** These are Turing cards (sm_75): FP16 tensor cores, no BF16. Training
uses `autocast(float16)` with a `GradScaler`, and gradients are clipped at 1.0.

## 3b. Chaining: training starts itself when the teacher pass ends

The teacher pass takes most of a day and finishes at an hour nobody wants to sit up for,
so `tools/chain_train.py` waits for it and starts training.

```bash
cd /home/pasindu
setsid nohup ./lite-venv/bin/python -I "Lightweight model/tools/chain_train.py" \
    > /mnt/pasindu_drive/chain.log 2>&1 < /dev/null &
```

Defaults: stages 1 then 2, width 32, waiting for all 424 clips. `--check` runs only the
preflight and exits; `--no-wait` starts immediately; `--min-clips N` starts once N clips
exist rather than waiting for the whole dataset.

**Preflight runs before the wait, not after it.** Every reason training could fail to
start is checked while somebody is still awake: that the data root has clips, that
`train.py` imports cleanly, that VGG-19 is in the torch cache, that there is disk for
checkpoints, and that torch sees a GPU. A chain that waits twenty hours and then dies on a
missing download is worse than one that refuses to start.

**`--device best`, the default, chooses a card when a stage starts, not when the chain is
launched.** The right GPU hours from now is not knowable now, and `auto` would take
`cuda:0`, which on `aberdeen` usually belongs to somebody else. `best` ranks by free
memory, then by idleness, and pins one `cuda:N` for the whole stage.

**Completion is measured by clips, not by the supervisor exiting.** The signal is
`clips_done == clips_total`, using the same `src0000/motion.npz` test the teacher pass
uses to decide what to skip, so the two can never disagree. If the supervisor dies with
clips outstanding, that is a failure: the chain reports it and does **not** train on
partial data unless `--start-anyway` says to. Likewise a stage that exits non-zero stops
the chain, because stage 2 on a broken stage 1 is wasted days.

The chain holds no state of its own -- training's `last.pt` is the state -- so stopping it
at any point leaves a resumable run, and restarting it continues a stage that already has
a checkpoint instead of starting over. Runs are written under `--runs`
(`/mnt/pasindu_drive/lite_runs`), which `tools/monitor.py` scans, so progress appears on
the dashboard without any extra wiring.

## 3c. Rendering a video (the only test that shows flicker)

```bash
cd /home/pasindu
./lite-venv/bin/python -I "Lightweight model/tools/render_video.py" \
    --source face.jpg --driving clip.mp4 \
    --checkpoint /mnt/pasindu_drive/lite_runs/w32_stage2/last.pt \
    --out /mnt/pasindu_drive/demo.mp4 --compare
```

`--compare` writes **driving | LivePortrait | ours** side by side. Every metric in this
document is a per-frame average and is therefore blind to temporal behaviour; this is the
only tool that exposes it.

Measured 9 Dec 2026 on the stage-2 checkpoint, 150 frames, Quadro RTX 6000 (machine
shared, so treat timings as upper bounds):

| | per frame |
|---|---|
| LivePortrait M (motion extractor) | 20.9 ms |
| **LiteRenderer** | **7.1 ms** |
| LivePortrait W + G, for comparison | 80.2 ms |
| **renderer speed-up** | **11.2x** |
| whole receiver | 28.0 ms (35.7 fps) |

**The motion extractor is now the bottleneck**, at 75% of receiver time. Replacing the
renderer worked so well that the remaining cost is almost entirely the part v1 did not
touch, which is the clearest possible argument for the v2 sender-side work.

### Pick the demo frame, never accept frame 0

`--source some.mp4` used to take literally frame 0, and the reference face is encoded
once and reused for every output frame. A blink or a blurred turn there degrades all 250
frames and looks exactly like a bad renderer. `tools/pick_demo.py` ranks frames on
LivePortrait's own eye- and lip-close ratios plus head angle and sharpness, and finds the
liveliest driving window:

```bash
python tools/pick_demo.py --n-frames 20 --save-source /tmp/src.jpg   # survey all val
python tools/pick_demo.py --video JimRisch_0 --window 10             # best 10s window
python tools/render_video.py --source $RAW/DonaldMcEachin_0.mp4 \
    --source-frame 4329 --driving $RAW/DonaldMcEachin_0.mp4 \
    --driving-start 25.2 --compare --max-frames 250
```

Measured 9 Dec 2026: BrendaLawrence, the clip the demos had been using, ranks **8th of
21 at her own best frame** -- and the demos were not using that frame. Switching to a
measured reference raised whole-frame temporal tracking from **65% to 82%** of the real
face's motion, with no change to the model.

### Flicker: fine for a call, not for puppeteering

Background pixels come from a fixed reference image, so between consecutive frames they
should not change at all. Mean frame-to-frame change in the static corners:

| | teacher | ours |
|---|---|---|
| self-reenactment (own face, own motion) | 0.000 | **0.008** |
| cross-identity (own face, someone else's motion) | 0.009 | **2.431** |

**Self-reenactment is temporally clean, and that is the video-call case**: the reference
is the caller's own face and the motion is their own. Cross-identity flickers, because
driving keypoints from a different face geometry push the motion field into
configurations training never showed it, and the whole frame -- background included --
is warped by that field.

The planned fix already exists on paper and was never built: README section 2 lists
"reference foreground mask + inpainted background, computed once per reference
(MobilePortrait)" as step 8 of the plan, and nothing in `lite/` implements it. Holding
the background fixed instead of warping it would remove this directly. It is only worth
building if cross-identity driving matters to the project; for a video call it does not.

## 4. The objective

```
total = 10.0 * L1(pred, real)
      +  1.0 * perceptual(pred, real)       VGG-19 pyramid at scales 1, 1/2, 1/4
      +  0.5 * perceptual(pred, teacher)    distillation from LivePortrait
      +  0.5 * (perceptual + L1) on eye and mouth crops
      +  0.5 * hinge GAN  (global)          stage 2 only
      +  0.5 * hinge GAN  (eyes, mouth)     stage 2 only
```

**Region discriminators (added 9 Dec 2026), after LivePortrait's `D_face`/`D_lip`.**
LivePortrait's cascaded GAN loss is `L_GAN,global + L_GAN,face + L_GAN,lip`, each
discriminator trained from scratch (arXiv 2407.03168, Sec. 3.2); this project had only
the global one. A perceptual or L1 term on a crop lowers the error there, but its best
answer under uncertainty is an average, which is smooth -- only a discriminator asks
"does this look real?". That is why `w32_stage2` could produce correct lip *shape* with
mushy *teeth*: nothing had ever judged the teeth as teeth. `RegionDiscriminators` is one
PatchGAN per region, cropping with the same boxes as `RegionLoss` so the two always see
the same pixels, 1.39 M parameters, training only -- the deployed model is unchanged at
3.46 M. Turned on by `--w-gan-region` (default 0.5 from stage 2).

Resuming a run that lacked them changes the discriminator optimiser's parameter set, so
`train.py` restores `opt_d` only when `has_disc`/`has_disc_r` match the checkpoint and
otherwise starts it fresh: Adam state carried across a changed parameter list is wrong,
not merely stale.

What LivePortrait does that this still does not: a **face-ID loss**, and `L_guide`, a
Wing loss on 10 eye and lip landmarks against the implicit keypoints. `L_guide` is not
applicable to v1 -- the keypoints arrive frozen from the teacher's motion extractor --
but becomes directly relevant in v2, when they become ours to train.

* Both the **real frame and the teacher's render** are targets. The real frame is ground
  truth; the teacher is the thing we must not be worse than, and a smoother target that
  carries LivePortrait's own occlusion and identity handling. Distilling alone would cap
  quality at the teacher.
* The **mouth is weighted 1.5x** the eyes, because the lip-sync stage drives the lips
  downstream and a blurry mouth costs more than its pixel count suggests. This holds whichever
  lip-sync model is used, so it does not depend on that choice. The crop boxes are fixed
  fractions of the frame, which works only because every frame is an aligned LivePortrait
  crop (`CropConfig`: scale 2.3, vy_ratio -0.125); override with `RegionLoss(boxes=...)`.

  **The boxes were wrong for the whole w32 run (fixed 9 Dec 2026).** They had been
  eyeballed rather than measured. The eye box sat at y 0.26-0.50 when the eyes are at
  0.37-0.59 -- its centre was off by 10% of the frame's height, so about two thirds of it
  covered forehead, hair and the crop's black padding, and the term meant to protect eye
  detail barely contained an eye. The mouth box was centred correctly but roughly twice
  the area it should be, diluting the mouth with chin, cheeks and neck. This is the
  likely cause of soft eyes and mushy teeth in `w32_stage2`, which no aggregate metric
  showed: by region, the model scores 95-100% of the real frame's sharpness, because
  Laplacian variance over a large box is dominated by skin and hair, not by a 30 px eye.
  The current values are the 5th-95th percentile of LivePortrait's 203 landmarks over 60
  aligned training crops, padded by 0.03. **Any change to `CropConfig` invalidates them;
  re-measure rather than adjust by eye.**
* **LPIPS is deliberately not a training loss** -- it stays in evaluation
  (`pipeline/compare_videos.py`), so training needs no extra package and the reported
  metric is not the one being optimised.

Batch size is not a limit: measured 186 MiB per sample at width 32 with the perceptual
loss, so batch 64 fits in 12 GB. Both RTX 6000s and the RTX 5000 are free, so the
practical use of three idle GPUs is to train three widths at once
(`CUDA_VISIBLE_DEVICES=N`).

## 4b. Reporting results: DISTS leads, PSNR and SSIM do not

Changed 9 Dec 2026, after reading the 2025 GFVC survey in `files/`.

Chen et al., *"Generative Models at the Frontier of Compression: A Survey on Generative
Face Video Coding"*, Table 5, scored 18 quality metrics against human mean opinion
scores on **GFVC-compressed face video** -- the exact content class this project
produces. The Pearson correlations:

| metric | PLCC | |
|---|---|---|
| DISTS | 0.86 | best, and what the GFVC literature reports |
| TOPIQ | 0.86 | |
| LPIPS | 0.85 | |
| FVD | 0.85 | best rank correlation (0.82) |
| MSVGG | 0.80 | what this project calls "VGG distance" |
| SSIM | **0.53** | |
| PSNR | **0.52** | |

`tools/evaluate.py` led with PSNR and SSIM, which are the two weakest of the eighteen.
It now leads with DISTS, then LPIPS, and prints each metric's correlation beside it, so
the ordering cannot quietly rot back.

**LPIPS added 10 Dec 2026** (`--lpips-net alex`, the backbone the literature means by
plain "LPIPS"; `--no-lpips` to skip). Two reasons. It is what comparable papers report,
and it fails where DISTS does not: on a real face crop LPIPS scores noise sigma-15 at
0.3315, worse than a 9-px blur at 0.2757, while DISTS orders those the other way round
because it is built to be texture-insensitive. Bicubic resampling failed by inventing
high-frequency texture (section 4c), which is exactly the failure DISTS is blind to.

**The two disagree about how large the win is, and that matters.** On the same
checkpoint, 21 videos x 24 frames:

| | student | LivePortrait | margin |
|---|---|---|---|
| DISTS | 0.0829 | 0.0900 | 7.9% |
| LPIPS | 0.0899 | 0.1528 | **41.2%** |
| LPIPS eyes | 0.0774 | 0.1923 | 59.7% |
| LPIPS mouth | 0.0967 | 0.2102 | 54.0% |

Two metrics that correlate with human opinion at 0.86 and 0.85 give a 7.9% and a 41.2%
margin over the same teacher. The gap is LivePortrait's high-frequency artefacts, which
LPIPS charges for and DISTS does not. **Report both and say so.** Quoting only the 41%
is cherry-picking; quoting only the 7.9% understates it. The defensible sentence is
"better than its teacher on both perceptual metrics, by 8% on DISTS and 41% on LPIPS,
at 29x fewer parameters". DISTS is vendored at `lite/third_party/dists/` (MIT, 48 KB,
learned weights included) rather than installed, because adding a package to `lite-venv`
while a run is live in it is not worth the risk.

The survey also warns that GFVC methods lose to VVC on PSNR/SSIM *by construction*,
"because GFVC algorithms are optimized for perceptual-level quality instead of
pixel-level quality". A PSNR win here is not the result it looks like.

**Laplacian sharpness is a diagnostic, never a headline.** It is not in the survey's
table, it reads high on ringing, and it has misled this project twice: once through a
misplaced eye box, and once by rating a bicubic warp +37 points for a change that
every perceptual metric scored as a regression (section 4c, item 3). Use it to localise a problem, then look at the crop.

**What the change did to the headline.** On the same checkpoint, PSNR says the student
beats LivePortrait 25.22 to 22.33 -- nearly 3 dB, which reads as a rout. DISTS says
0.0729 to 0.0751: better, but by three percent. The honest claim is that the student is
*comparable to its teacher at 29x fewer parameters*, not that it beats it soundly. The
per-region margins are wider (eyes 0.0956 vs 0.1235, mouth 0.1217 vs 0.1515).

## 4c. The region fine-tune plateaued -- a negative result worth keeping

Measured 9 Dec 2026, from `w32_stage2b/log.jsonl` after the run completed all 25,000
steps.

`w32_stage2b` resumed `w32_stage2` with the region weight doubled (0.5 -> 1.0) and a
region discriminator added (`--w-gan-region 0.5`), to sharpen eyes and mouths. Averaging
each loss over 5,000-step buckets:

| steps | L1 | VGG | teacher | region | region-D |
|---|---|---|---|---|---|
| 0-5k | 0.0380 | 2.107 | 3.340 | 4.321 | 1.957 |
| 5-10k | 0.0383 | 2.123 | 3.347 | 4.272 | 1.939 |
| 10-15k | 0.0384 | 2.129 | 3.339 | 4.245 | 1.925 |
| 15-20k | 0.0384 | 2.126 | 3.337 | 4.221 | 1.913 |
| 20-25k | 0.0384 | 2.126 | 3.335 | **4.202** | 1.904 |

Over 25,000 steps the region loss fell **2.8%**, while L1 and VGG each rose about **1%**.
That is the intended trade -- region detail bought with a sliver of global fidelity --
but the magnitude is small and the curve is flat, not descending. The region term was
still falling by roughly 0.02 per 5,000 steps at the end, so more steps would keep
buying thousandths.

**Why this was predictable.** The run resumed a checkpoint that had already trained
200,000 stage-1 steps and 60,000 stage-2 steps. It was not training a model, it was
nudging a converged one. Reweighting a loss on a converged network moves it to a nearby
minimum; it does not find a better one.

**What it means for the project.** This is the third explanation for soft eyes and
mouths to fail, after the two in section 4b's history:

1. *The 64x64 flow is too coarse* -- refuted by measurement. Bilinear upsampling error
   is 0.066 px at 64->128, and smoothing the flow changes the warp by 39 dB PSNR.
   `tools/diagnose_flow.py` reproduces this.
2. *Stronger region losses will fix it* -- this section. 2.8%, flat.
3. *`grid_sample`'s own bilinear interpolation* -- **refuted 9 Dec 2026, 22:37.**
   Bilinear retains 71-78% of source sharpness in the eye and lip crops and bicubic
   90-107%, so bicubic looked like the fix. On 21 videos x 24 frames it loses on every
   perceptual metric:

   | metric | bilinear | bicubic | |
   |---|---|---|---|
   | DISTS | 0.0829 | 0.0833 | worse |
   | DISTS eyes | 0.1066 | 0.1092 | worse |
   | DISTS mouth | 0.1342 | 0.1369 | worse |
   | VGG | 0.4627 | 0.4739 | worse |
   | PSNR | 23.33 | 23.17 | worse |
   | SSIM | 0.7601 | 0.7530 | worse |
   | sharpness | 84.8 | **115.4** | *above 100* |
   | sharpness eyes | 90.7 | **126.8** | *above 100* |

   The sharpness column is the tell: 127% means the eye crop is measured as **sharper
   than the real frame**. No resampler recovers detail that is not in the feature map,
   so that 36-point gain is bicubic's negative lobes ringing on every edge. Keep
   bilinear. The +20% render time buys nothing, and `--feat-resample bicubic` stays in
   `evaluate.py` only so this can be re-checked, not as a recommended mode.

**All three are now closed, and none of them was the cause.** Underneath all three: the identity control in `diagnose_flow.py` test A scores the eye
crop at **107%** and the lip crop at **101.9%** of source sharpness, meaning the 256 px
HDTF ground truth is already soft and the renderer is reproducing what it was shown.
Further loss engineering at 256 px is likely to keep returning numbers like this one.
Higher-resolution source data, or the optional 512 head, is where the detail would come
from.

Keep this section. A fine-tune that produced almost nothing is a result, and it is
cheaper to cite than to repeat.

## 4d. Stage 3: the 512 head earns its keep, but only at 512

Trained 9-10 Dec 2026, `w32_stage3`: 50,000 steps, batch 8, lr 1e-4, resumed from
`w32_stage2b`. 10.9 hours on a shared Quadro RTX 6000, peak 10.9 GB.

**It plateaued even harder than stage 2b.** Validation PSNR was 21.087 at step 2,000 and
21.121 at step 50,000, never leaving the 20.99-21.24 band across 25 validation points.
The fresh PixelShuffle head converged in the first ~2,000 steps; the remaining 48,000 --
about ten hours -- moved nothing measurable. Three plateaus in two days, all saying the
same thing: this model is converged and more steps are not the lever.

**Scored both models at both resolutions**, 21 held-out videos x 24 frames:

| | DISTS | LPIPS | eyes LPIPS | mouth LPIPS | sharp% |
|---|---|---|---|---|---|
| stage2b @256 | **0.0829** | **0.0899** | 0.0774 | 0.0967 | 84.8 |
| stage3 @256 | 0.0901 | 0.0978 | 0.0784 | 0.0965 | 51.7 |
| stage2b @512 | 0.1075 | 0.1496 | 0.1063 | 0.1169 | 36.7 |
| **stage3 @512** | **0.1009** | **0.1422** | **0.0839** | **0.1026** | **68.7** |

At 512 the head beats an upscale on every perceptual measure, by **6.1% DISTS, 4.9%
LPIPS, and 21.1% on the eyes**. Sharpness goes 36.7 -> 68.7 while staying *below* 100,
so it is climbing toward the real frame rather than ringing past it the way bicubic did
at 127% (section 4c). It is generating detail, not interpolating it.

At 256 it is **worse** than stage 2b by about 9% on both metrics. Downscaling a 512
render loses to rendering 256 natively. Stage 3 is a second model for a different output
size, not an upgrade.

**Which to ship.** `w32_stage2b` for the real-time call: stage 3 costs 4x the pixel work
in the generator's last two levels, and the 15 fps claim on the RTX 2050 is not yet
measured even for the cheap one. `w32_stage3`, quoted at 512 only, for report figures.

**Against the teacher at 512 the metrics split again**: LPIPS 0.1422 vs 0.2290 (student
37.9% better) but DISTS 0.1009 vs 0.0985 (teacher 2.4% better) -- the only place
LivePortrait wins on DISTS. Same mechanism as section 4b: the teacher is sharper (89.4%
vs 68.7%) and carries high-frequency artefacts; DISTS rewards the sharpness, LPIPS
charges for the artefacts. Report both.

**The ceiling moved but did not break.** 68.7% of real sharpness at 512 beats any
upscale and still falls short of the 84.8% stage 2b reaches at 256. Higher resolution
buys real detail; it does not make the model match reality.

## 4e. Per-frame metrics cannot see damping -- measure motion separately

DISTS and LPIPS are per-frame. Neither can tell an accurate render from a damped one: a
model that renders something near-neutral and barely moves avoids large errors and scores
well, while one that attempts the real expression and sometimes overshoots is punished for
trying. Over a clip, hedging wins the number and loses the viewer.

Measured on two deliberately unalike clips -- `my_video_fixed.mp4` (260 frames, a portrait
phone video, out of distribution) and `demo_mceachin.mp4` (250 frames, held-out HDTF, in
distribution):

| whole-frame LPIPS | mean | median | p90 | frames the teacher wins |
|---|---|---|---|---|
| phone, ours | 0.1207 | **0.1195** | 0.1573 | |
| phone, LivePortrait | 0.1373 | **0.1210** | 0.2335 | **93/260 (36%)** |
| HDTF, ours | 0.1639 | **0.1615** | 0.1830 | |
| HDTF, LivePortrait | 0.1670 | **0.1669** | 0.2239 | **124/250 (50%)** |

**Tied on a typical frame**, and on HDTF the teacher wins exactly half of them. Our whole
mean advantage is the teacher's tail. Meanwhile, frame-to-frame motion as a fraction of
the real face:

| region | LivePortrait | | ours | |
|---|---|---|---|---|
| | phone | HDTF | phone | HDTF |
| whole | 0.45x | 0.40x | 0.75x | 0.82x |
| eyes | 1.26x | 1.29x | **0.76x** | **0.77x** |
| mouth | 0.83x | 1.00x | **0.58x** | **0.72x** |

Eye motion lands at 0.76x and 0.77x across a distribution shift; the mouth at 0.58x and
0.72x. Nothing in the objective charges for this. L1, VGG and teacher distillation are all
minimised by the conditional mean, so the loss-optimal output under uncertainty is a
damped face; the region GAN at `--w-gan-region 0.5` is outvoted. Read with 4c, stage 2b's
2.8%-in-25k-steps looks less like convergence than like that imbalance.

A landmark **aperture** check (how far the eyes and mouth are open, not how much they
move) is also printed, and it carries a trap worth recording. Eyes come out 1.20x and
1.10x too wide -- mild, consistent. Lips came out **0.43x on the phone clip and 1.24x on
HDTF**, which is not a model property: the phone subject barely opened their mouth, so the
truth baseline was 0.017 and a render at 0.007 inflates into a confident "twice too
closed". `motion_fidelity.py` now refuses that ratio below `MIN_APERTURE = 0.05`. **A ratio
against a near-zero baseline is noise.**

**Always report the motion ratios beside the perceptual scores.**

```
tools/motion_fidelity.py <compare.mp4> --panels truth,teacher,ours --json-out out.json
```

The proposed fix is in `UPGRADE_PLAN.md` 6.6 -- it is a v2 objective change, not more
steps. Expect per-frame LPIPS to get slightly worse when it works.

This was the fourth time in this project that a metric disagreed with the eye, and the
fourth time the eye was right.

## 5. Choosing the motion network

`tools/sweep_motion.py` sweeps the dense-motion hourglass, which `bench.py` identified as
the real bottleneck (3.6 ms of a 5.8 ms frame, despite fewer FLOPs than the generator;
its cost does not change with `width`). Measured at width 32, each config in a fresh
process:

| blk_exp | blocks | params | ms eager | ms as graph | kernels |
|---|---|---|---|---|---|
| 16 | 3 | 1.28 M | 5.79 | 2.62 | 240 |
| 32 | 3 | 1.98 M | 5.86 | 2.69 | 237 |
| 24 | 4 | 2.63 M | 7.15 | 2.83 | 255 |
| **32** | **4** | **3.46 M** | **7.22** | **2.77** | **256** |
| 32 | 5 | 5.23 M | 6.67 | 2.82 | 266 |

Two conclusions:

1. **`num_blocks` is the dial; `block_expansion` is nearly free.** Dropping 4 -> 3 blocks
   saves ~19% of frame time, while raising expansion 16 -> 32 at 3 blocks costs 0.07 ms
   and nearly doubles capacity. If eager speed matters, `blk_exp=32, blocks=3` is the
   sensible trade: 5.86 ms and 43% fewer parameters than the default.
2. **Under CUDA graphs the choice barely matters for speed** (2.62-3.00 ms across all nine
   configs), because the differences are launch overhead rather than arithmetic. If the
   deployed receiver uses graph replay -- and it should, it is a 2.4x win -- then pick the
   **largest** motion network that fits the budget, for accuracy.

Do not pick from this table before a trained baseline exists: fewer blocks means less
global context for the flow (an 8 px bottleneck instead of 4 px), and that cost shows up
in accuracy, not in these numbers.

## 5b. Distilling the motion extractor: a negative result, and one reusable finding

`tools/train_motion.py`, `lite/motion_lite.py`. Three 60,000-step runs, 10-11 Dec 2026.
Runs kept at `/mnt/pasindu_drive/lite_runs/motion_{wide,wide2,xl}/`.

**The question.** LivePortrait's motion extractor M (28.1 M params) is 41% of the endpoint
frame and 83% of its own stage. Can it be distilled into a small student, the way W+G were
distilled into LiteRenderer?

**The answer: not usefully, and running M on fewer frames is strictly better.** On one basis
(12 held-out videos x 40 consecutive frames, causal `hold` fill):

| sender | DISTS | cost vs M-every-frame | est. stage ms |
|---|---|---|---|
| M every frame | 0.0638 | -- | 13.3 |
| M every 2nd | 0.0661 | +0.0023 | 6.6 |
| M every 3rd | 0.0679 | +0.0041 | 4.4 |
| M every 4th | 0.0697 | +0.0059 | 3.3 |
| LiteMotion `wide` (3.08 M) | 0.0735 | +0.0097 | ~2.9 |
| LiteMotion `xl` (9.46 M) | 0.0747 | +0.0109 | ~3.1 |

**M on every 4th frame is faster AND better than either student on every frame.** On the
21x24 basis used by `evaluate.py` the students cost +0.0060 (`wide`) and +0.0048 (`xl`)
DISTS -- 84% and 67% of LiteRenderer's entire margin over LivePortrait. Neither can ship.

Note the two bases **disagree on whether `xl` beat `wide`**, by equal magnitude in opposite
directions (`xl` better by 0.0014 on 21x24, worse by 0.0012 on 12x40). Three times the
parameters bought nothing resolvable at this sample size. **When two bases disagree in sign,
the effect is smaller than the noise -- do not pick the basis that flatters the result.**

### The reusable finding: capacity is nearly free, depth is not

Quadro RTX 6000, fp16, batch 1, graph-captured (the eager column is unusable: the card was
65% busy with another user's jobs):

| model | params | ms (graph) | vs M |
|---|---|---|---|
| LivePortrait M | 28.12 M | 4.27 | 1.00x |
| tiny | 1.56 M | 0.41 | 10.4x |
| wide | 3.08 M | 0.50 | 8.5x |
| xl | 9.46 M | 0.69 | 6.2x |
| xxl | 23.16 M | 1.17 | 3.6x |

**3x the parameters for +0.19 ms; 7.5x for +0.67 ms.** `xxl` is 82% of M's parameter count
and still 3.6x faster, because M is many thin ConvNeXtV2 blocks while these are few wide
ones. This is the same result section 5 found for the dense-motion hourglass, on a different
network: **under graph replay, pick the largest model that fits the budget.** Size a motion
network by accuracy, never by parameter count or FLOPs, on this hardware.

### Three hypotheses, all refuted

1. **"The objective is wrong."** The render-consistency term composed the student's
   *driving-frame* canonical keypoints against the teacher's *source* canonical. A live
   session encodes the reference **once** with M, so the student's canonical head is never
   consumed -- the term was penalising a mismatch deployment never has, and spending capacity
   on a discarded head. Fixed, `--w-kp` demoted 10.0 -> 2.0. Result: **marginally worse**
   (+0.0063 vs +0.0060), within noise.
2. **"The metric is wrong."** `validate()` had the same mismatch and reported **3.30 px**
   where the deployable error is **0.48 px** -- a 7x overstatement. Fixed. It changed the
   number and not the conclusion.
3. **"It needs capacity."** `xl` at 9.46 M, 3x `wide` for +0.19 ms. Validation plateaued at
   3.00 px against `wide2`'s 3.18 px -- **6% better for 3x the parameters** -- flat from step
   20,000, while training loss kept falling (0.113 -> 0.077). That is fitting the training
   set while validation stands still. The render-consistency loss ended at the **identical
   0.040** in both runs: geometry improved slightly, perceived output did not.

**So the gap to M is neither a supervision gap nor a capacity gap.** The remaining candidates
are that single-frame feed-forward regression has irreducible error on this target, or that
51k pairs from 403 clips is the data limit. Routes not tried, in order of expected value:
temporal input (two frames, or the previous code as conditioning); distilling M's
*intermediate features* rather than only its outputs; and more data.

### Three bugs worth not repeating

* **A logging blind spot that looked like a dead loss.** `render 0.0000` printed on all 300
  logged steps of the first run. The guard tested `step % render_every` while `step` was
  still pre-increment, and with `log_every=200` a multiple of `render_every=4`, every logged
  step fell on a non-render step. The loss was active on 25% of steps the whole run and was
  simply never printed. **Log a term on the steps it fires, or log its running mean.**
* **A silent preset fallback.** `evaluate.py --motion` and `motion_rate.py --motion` looked
  for the preset at `sd["preset"]` and `sd["config"]["preset"]`; it lives at
  `sd["args"]["preset"]`. Both silently fell back to `"wide"` -- which worked by luck for the
  first two runs because they *were* wide, and failed on `xl` with a shape mismatch. Both now
  raise instead of guessing. **A default that is right by coincidence is worse than a crash.**
* **Validating a configuration deployment never uses.** See hypothesis 2. The composition in
  `tools/teacher_pass.py` (absolute) and in `lite/compose.py` (relative to a reference
  packet) are *different functions*; measuring with one and deploying the other produced a
  7x error. `compose_from_canonical()` in `train_motion.py` documents which is which.

### Correcting an arithmetic error made during this work

The motion stage's non-forward overhead was computed as `12.4 - 7.07 = 5.3 ms`, by
subtracting a benchmark's isolated forward time from the live demo's whole-stage time -- two
different measurements. That number was then used to argue the stage was not worth attacking.
Direct profiling of the stage (contended GPU, medians of 120):

| sub-step | ms | share |
|---|---|---|
| prepare (resize, normalise, upload) | 0.61 | 5% |
| `kp_info` -- M's forward pass | 10.96 | **83%** |
| compose + stitching | 1.80 | 14% |
| full stage | 13.26 | |

**The forward pass is 83% of the stage, not 57%.** Never subtract across benchmarks; profile
the thing itself.

## 6. Order of work

1. ~~Weights in place~~ **done**, and `teacher_pass.py` verified on real video.
2. A small real run first: 20-50 clips, `--sources-per-clip 1`, to measure frames per
   second of teacher pass and the real disk cost per clip before committing to all of HDTF.
3. **The early risk test the README calls for** (section 3, plan step 5): train briefly
   and check whether 21 implicit keypoints alone suffice. MobilePortrait found implicit
   keypoints much worse at low compute (FID 48.3 vs 29.2); ours come from LivePortrait's
   much larger motion extractor, so the risk may be smaller, but it is cheap to measure
   and it decides whether the architecture needs landmarks added.
4. Stage 1 at two or three widths in parallel on the three GPUs.
5. Evaluate against LivePortrait, pick the width, then stage 2.

## 7. Heat

`tools/thermal_test.py` measured this machine under the real workload: 30 s idle, five
minutes with all three GPUs loaded, then cooldown.

| | idle | loaded | throttles | fan |
|---|---|---|---|---|
| GPU 0, RTX 6000 | 66 C | 84 C | no (6 C margin) | 62% |
| GPU 1, RTX 6000 | 73 C | 87 C | **yes** | 69% |
| GPU 2, RTX 5000 | 68 C | 88 C | **yes, within 7 s** | 92% |

Throttle point is 91-93 C, shutdown 94-96 C. Two of three cross into thermal slowdown and
clocks drop about 11%, but the measured throughput cost is only **2-5%**: this pipeline is
launch-bound, not clock-bound, so a lower clock barely shows. Nothing came near shutdown.

Two things follow:

* **GPU 2 is the weak card.** Its fan runs at 92-96% and it still sits at 88 C, and it is
  the slowest anyway (13 vs 19 renders/s). Put the heavy work on GPUs 0 and 1.
* **The "idle" numbers in that table are not idle.** They were read while another user's
  training job was on GPUs 0 and 1, so the cards were already working. Measured when
  GPU 2 was genuinely at 0%: **36 C, 12 W, 300 MHz** -- a perfectly normal idle. Cooling
  on this machine is fine, and an earlier note here suggesting dust or airflow needed
  attention was wrong.

  The practical lesson is about sharing, not hardware: `aberdeen` has seven users, and a
  neighbour's job both heats the chassis and takes the memory. Check `nvidia-smi` before
  assuming a GPU is free.

### The thermal guard

`lite/thermal.py` watches the GPU from inside the training process. If it holds above
`--thermal-pause` for `--thermal-hold` seconds, training stops feeding the GPU until it
falls below `--thermal-resume`, then carries on from the same step.

```bash
--thermal-pause 90    # C, sustained, that triggers a pause (0 disables)
--thermal-resume 80   # C it must fall back to
--thermal-hold 60     # s it must stay hot -- a brief spike is ignored
--thermal-every 10    # s between readings
```

Nothing is lost by pausing: the optimiser, data iterator and step counter are untouched,
and `sec_per_step` is corrected so a cooling pause is not misread as slow training. Both
the pause and the resume go into `log.jsonl` as events, and the dashboard shows a banner
while cooling plus a running tally of pauses.

It is deliberately **not** a control on the dashboard. A web button only helps if somebody
is watching, and the dashboard is reachable from the internet behind nothing but a token.
The guard reacts in seconds and works unattended.

The GPU is matched by **UUID**, not index, because `CUDA_VISIBLE_DEVICES` renumbers
devices and the guard must watch the card this process is really using. It gives up
waiting after 30 minutes rather than hanging a run forever.

## 8. Watching a run from anywhere

`tools/monitor.py` serves the run directory as a dashboard: loss curves, validation PSNR,
the latest sample montage, GPU utilisation and temperature, disk headroom and teacher-pass
progress. It only *reads* the files the trainer writes, so it cannot slow training down,
and it is **read-only** -- there is no endpoint that stops or changes anything.

```bash
# on the server
./lite-venv/bin/python "Lightweight model/tools/monitor.py" \
    --runs /mnt/pasindu_drive/lite_runs --data-root /mnt/pasindu_drive/lite_data
```

It prints a URL with a random token. Two ways in:

| | command | exposure |
|---|---|---|
| **SSH tunnel** (default) | `ssh -N -L 8777:127.0.0.1:8777 pasindu@192.248.10.120` then open `http://127.0.0.1:8777` | nothing listens publicly |
| **Direct** | add `--host 0.0.0.0`, open the printed URL on any device | the port is on the public internet |

This machine has a **public IP** (192.248.10.120, no NAT), so the direct mode genuinely
works from a phone. Know what it costs: the token is the only guard, and **plain HTTP
sends it in the clear**, so treat the URL as a weak secret. `--no-auth` is refused on any
non-local bind. On a shared box do *not* pass `--token` on the command line -- other users
can read it from `/proc`; let it generate one and read it from the server's own output.

## 9. Getting HDTF

`tools/fetch_hdtf.py` turns HDTF's YouTube links plus time stamps into clips on disk.
**It downloads nothing without `--go`** -- run it bare and it prints the plan and stops.

```bash
./lite-venv/bin/python "Lightweight model/tools/fetch_hdtf.py"              # plan only
./lite-venv/bin/python "Lightweight model/tools/fetch_hdtf.py" --limit 20 --go   # pilot
./lite-venv/bin/python "Lightweight model/tools/fetch_hdtf.py" --go              # all of it
```

Counted from the official annotation files: **368 videos, 435 clips, 16.99 hours**.
`--limit` takes a *spread* across the length range, not the shortest videos, so a pilot
measures something representative (20 videos is 22 clips and 0.84 h). Source videos are
deleted after cutting unless `--keep-source`, so peak disk stays near the clip total, and
each clip is written through a `.part` file and `os.replace`d, so a killed job never
leaves a half-written clip.

Prerequisites, both installable **without root** and already in `lite-venv`:
`yt-dlp` and `imageio-ffmpeg` (a static ffmpeg; the system has none and there is no sudo).

## 10. Operational notes

* Checkpoints are written to a temporary file and `os.replace`d, so a full disk cannot
  leave a half-written `last.pt`. `/` is shared: keep runs on `/mnt/pasindu_drive`.
* `split.json` is written into the data root, recording the train/validation split. The
  split is **by video**, never by frame -- frames of one clip on both sides would make
  validation measure memorisation. Our own clips (`testing_20s_256.mp4` etc.) are for
  evaluation only and must never enter the data root.
* `log.jsonl` in the run directory holds every logged step and validation; `samples/`
  holds periodic montages (source / real / teacher / prediction) for eyeballing.
* Resume with `--resume <run>/last.pt`; the optimiser, scaler, discriminator and step
  counter are all restored.

### v2.2 offline tracking with v2.1 weights

Add `--tracking-v22` to the Stage 1 video_to_kp command for per-shot
calibration of pose-normalized lip gap, width, smile, independent eye
apertures and brow height. It uses the existing tracker and a bounded jaw
offset after ARKit mapping. Rest estimates use reliable frames throughout
each shot, so this version needs a file. Short shots with fewer than six
reliable detections skip geometry corrections. Use `--enhance-tracking`
independently for adaptive unsharp masking, gamma, CLAHE and noise reduction
on the previous face region. The original RGB remains available for reference
selection. Either option enables cut detection and tracking diagnostics.
A missing face holds briefly and fades to the reference over 250 ms after
250 ms of loss. Omit both flags to restore the previous pipeline.

Stage 2 uses the same render command and checkpoint. To reproduce the
comparison from the project directory, use the SemFace training environment
with the same GL library path as Stage 1 and two side-by-side renders.

```bash
D=/mnt/pasindu_drive/after_finetune
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:$LD_LIBRARY_PATH \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/compare_tracking.py \
  "$D/matric_v22b.npz" "$D/v2_1_matric_best.mp4" "$D/matric_v22b.mp4" \
  "$D/matric_v22b_compare.mp4" --events 0 161 197 259 311 415
```

Use `--source` for a source outside the working directory. For matched
references use Stage 1 `--ref-frame 21` for Matric and 44 for my_video.
The NPZ includes the original pose and blends, face geometry, quality
heuristic, cut flags, timing and preprocessing bit mask (1 sharpening,
2 gamma, 4 CLAHE, 8 denoising). See RESULTS.md §4n for limitations.

### Native portrait resolution and MP4 export

The trained checkpoint sets the native portrait size. The output canvas
defaults to that size. Use `--match-source <video>` in Stage 2 for the
source dimensions, `--output-size WIDTH HEIGHT` for a custom canvas, or
`--size 512` for a square 512 px export. A rectangular canvas centers the
portrait with padding. With `--side-by-side`, those dimensions apply to
each panel and the total width doubles. Upscaling a 256 px checkpoint in
the exporter adds pixels to the file. Train the 512 px output head for
native 512 px detail.

Use `--open-mouth-bias 2 --lip-loss-scale 3` with anatomical heatmaps and
a positive expression-region loss to emphasize articulation in training.
The sampler gives wider projected lip openings up to three times the
sampling weight. The expression loss gives lip pixels three times the
weight of the eye term. The validation split keeps its original distribution.
Both options affect training only. The 512 px probe warm-starts v2.1 with
the PixelShuffle head, keeps flow supervision at 20 and sets both GAN
weights to zero, matching the completed v2.1 run.

### v2.3 experiment options

Warm-start a native 512 px checkpoint with `--init-from` and use the same
architecture flags as the checkpoint. Each option can be enabled independently.

| Flag | Effect |
|---|---|
| `--balanced-expression` | Targets a projected lip-aperture distribution of 80% below 0.10, 15% from 0.10 to 0.30 and 5% above 0.30. Reweights within each yaw band to retain the dataset's yaw distribution. |
| `--facial-patches` | Adds independent 64×64 eye patches and a 96×96 mouth patch at output resolution. Uses continuous projected landmarks and tapers residuals at patch boundaries. |
| `--native-reference-detail` | Caches the 512 px reference high frequencies and transfers them through the existing warp and occlusion mask. Useful where the source has genuine 512 px detail. |

Both renderer options require a native 512 px output. The generator still
uses a 256 px reference pyramid. The patch option and the sampler require
`--anatomical-heatmaps`. The sampler is mutually exclusive with
`--open-mouth-bias`. Renderer additions start with zero residuals when
warm-started. Render with the ordinary `render_video3d.py` command, which
reads the options from the checkpoint. Use `--match-source` for a
source-sized canvas.

The training data contains independently sampled expressions and poses.
Temporal supervision needs separate data with genuine consecutive frames.

### Mouth-only fine-tuning

Add `--mouth-patch --mouth-only-tune` to a native 512 px warm start with
anatomical heatmaps enabled. The trainer freezes the existing network,
including batch-normalization statistics, and updates only the 96×96 mouth
patch. It uses an RGB loss weighted toward the inner lips and selects
`best.pt` by validation mouth RGB error. The patch option is mutually
exclusive with `--facial-patches`. Set both GAN weights and the flow
weight to zero for mouth-only tuning.

Use the normal rendering tool with `--match-source` for source dimensions.
Use `--lip-metrics` in `tools/compare_tracking.py` to measure mouth gap error
and signed bias separately for small, medium, and wide openings.

### Train the mouth patch on real speech

Run Stage 1 with `--tracking-v22 --save-real-lips` on short HDTF clips
and save the driving files in separate training and validation directories.
Use separate speakers for each directory. The source videos must be available
by their original basenames for the next step.

```bash
CUDA_VISIBLE_DEVICES=0 /home/pasindu/lite-venv/bin/python -I tools/train_real_lips.py \
  --train-drives PATH_TO_TRAIN_DRIVES --val-drives PATH_TO_VAL_DRIVES \
  --videos /mnt/pasindu_drive/hdtf_raw --checkpoint PATH_TO_V22_512_BEST \
  --out PATH_TO_RUN --steps 600
```

The trainer aligns the real and rendered mouth crops by their inner lip
corners, preserving the opening relative to lip width. It pairs adjacent
valid frames and excludes pairs that span scene cuts. The loss combines
mouth RGB error with the error in the RGB change between adjacent frames.
The original renderer remains frozen. The trainer selects the checkpoint
by validation loss, including the starting model at step zero.

The checkpoint works with the existing 512 px renderer and source-size
MP4 export. The temporal loss needs adjacent frames during training.
Inference still renders one frame at a time.

## v3.1 portrait motion experiments

The active scripts live in `~/lite_runs/gaga3d_v31/` and are copied to
`files/v3.1-motion/`. The dashboard on port 8777 scans the suite directory.
Use `queue.log` for transitions and each experiment's `train.log` for training.
The two-step `smoke53` run only verifies the code path.

All arms use GPU 1, 512 px output, 256 px reference, batch 4, seed 42,
learning rate 5e-6, 30% real frames, flow weight 20 and v2.8 step 1,000
as initialization. Validation runs every 250 steps. The queue renders
`best.pt` selected by teacher validation L1. The real-validation winner
is saved separately as `best_real.pt`.

| Run | Steps | Change |
|---|---:|---|
| A_blink | 2,000 | `--blink-weight 3` triples sampling weight for the lowest 15% of mean eye aperture per clip. This is a proxy for closure. |
| B_eyes | 3,000 | `--eyelid-kp --num-kp 53 --grow-kp` adds eight lid controls per eye while retaining the original 37 channels and normalization. |
| C_temporal | 3,000 | `--w-temporal-face 2` supervises signed RGB changes inside the eyes and lips, with extra cost for underestimating motion. |
| D_combined | 5,000 conditional | Combines qualifying flags from at least two experiments and starts from the same v2.8 weights. |

B expands existing 37-point drives at load time using the local
`FLAME_with_eye.pt` asset, a regularized neutral shape fit, and 100 expression
coefficients. It omits eye skinning and pose correctives. The original drives
and dataset remain unchanged. C pairs adjacent real samples within clips.
All 5,960 observed training transitions were two source frames apart.
Teacher samples have no temporal penalty. Inference remains frame independent.

The queue renders my_video and matric_comparison at 512 px and scores the
same source frames against the saved v2.8 renders. The speed test compares
median CUDA graph render time with GAGAvatar, excluding tracking, drive
preparation and encoding. A combined run requires two or more qualifying
changes. The exploratory thresholds in `files/v3.1-motion/select.py` require
at least 2× rendering speed, at most 0.10 dB low-yaw loss per clip, at least
98% of baseline tracking coverage and at most 2% regression in held-out
0–10° DISTS, LPIPS, mouth or eye DISTS. Mouth correlation may fall by at
most 0.01 per clip. Mean blink F1 and mean eye and mouth amplitude accuracy
may each fall by at most 0.02. At least one mean improvement must reach
0.05 in amplitude accuracy or blink F1, or 0.02 in mouth correlation.
Amplitude accuracy is measured by reducing absolute distance from ratio 1.
These two clips are used for selection. Evaluate any winner on additional
footage before deployment. The queue never replaces the deployed checkpoint.

## v3.2 SemFace sender evaluation

The inference-only run uses GPU 1 and leaves checkpoints and training data
untouched. See [the experiment setup](files/v3.2-semface/README.md) for the
four drives, fixed checkpoint pair and clips. The run script writes progress,
videos and evaluation JSON under that directory. The existing drive-builder
behavior is the default. The optional SemFace ablation writes additional
drives from a shared tracking pass. Its optional blur applies to the tracker
input while the avatar reference and scoring frames remain clean.

For a completed run, generate the paired report with
`/home/pasindu/lite-venv/bin/python -I files/v3.2-semface/summarize.py`.

## v3.3 real mouth transitions and per-eye closure

GPU 1 runs three independent 2,000-step fine-tunes initialized from v2.8
step 1,000. The matched settings are 37 controls, 512 px output, 256 px
reference, batch 4, seed 42, learning rate 5e-6, 30% real sampling and
flow weight 20. All arms use the existing inference architecture.

- **v33_control** uses the original mixed sampler and objective.
- **v33_mouth** draws same-clip real pairs with source stride one or two.
  Each clip contributes equally. The sampler mixes general transitions,
  opening, closing and pairs touching the lowest aperture quintile. Groups
  overlap. The extra loss compares local image gradients along the measured
  lip contour and signed RGB changes over the pair. This is a proxy for
  lip shape and motion. The loss weight is 2.
- **v33_eyes** samples frames with either eye closed at four times the usual
  weight. Each eye has a separately normalized RGB and vertical-gradient
  term, tripled on closure. Closure means below 60% of the per-eye 80th
  percentile. The extra loss weight is 2.

The [target extractor](files/v3.3-motion/targets.py) measures landmarks on
the aligned training crops. They are used only in training. Targets under
`~/lite_runs/gaga3d_v33/targets` are checked against source-frame indices.
The [launcher](files/v3.3-motion/train.sh) starts the control. The
[queue](files/v3.3-motion/queue.sh) waits for the control and targets,
then runs the mouth and eye trials, renders all final-step checkpoints
and benchmarks them alongside v2.8 and v3.1 A. The dashboard on port
8777 discovers each arm through the monitored v3.1 root. Logs and
checkpoints are in `~/lite_runs/gaga3d_v33/`.

All comparisons use the v3d drives and reference frames from v3.2.
The four clean clips count equally. The blurred JimRisch repeat is reported
separately. The checks require at least 2× GAGAvatar render speed and at
most 0.10 dB loss against v2.8 below 5° absolute yaw on every clip.

## v3.4 expression conditioning

The [launcher](files/v3.4-motion/queue.sh) runs the three architectural
experiments independently from v2.8 step 1,000. All arms use the v3.3
control data and objective with 512 px output, 37 keypoints and a 30% real
sampling fraction. The first two arms run 2,000 steps each. The regional
branches run 3,000 steps, which gives that arm a larger training budget.
The v3.3 control checkpoint is the 2,000-step control.

| Arm | Change |
|---|---|
| highres | Projects 16 narrow landmark heatmaps onto the shared 128 px decoder features. |
| gate | Uses FLAME expression coefficients to adjust reference copying around the eyes and mouth at 128 and 256 px. |
| branches | Uses separate shallow residual convolutions for the two eyes and the mouth at 128 px. |

All three options warm-start with zero residual or unit reference gain.
The 128 px branches compute on fixed-size feature maps and use spatial
masks to localize their contributions. Fixed shapes support CUDA graphs.
There is no additional tracker input. The gate learns bounded adjustment
from the driving expression. No reference-expression estimate is used.

The queue exports all final-step checkpoints through the existing renderer
and scores four clean videos plus the JimRisch blur repeat. For personal
footage, use `my_video2.mp4` for v3.4 and future evaluations. The
[preparation script](files/v3.4-motion/prepare_my_video2.sh) tracks the
replacement, aligns its real frames and renders both control checkpoints.
Quality scores average the clean clips. At least two changes must pass the 2× speed
and −0.10 dB low-yaw PSNR limits and show measurable motion improvement
against the control before the 10,000-step combined arm launches.
The first comparison holds supervision and speakers fixed to isolate
architecture effects. Differentiable landmark, mouth-interior and
expression-consistency supervision and additional speaker data are follow-up
experiments. Temporal features are also deferred.

Dashboard progress is on port 8777. Training logs are under
`~/lite_runs/gaga3d_v34/`. The comparison report and videos will appear
under `files/v3.4-motion/`.

## v3.5 mouth branch and differentiable landmarks

The matched control and mouth-only trials each run 3,000 steps on GPU 1
from the same v2.8 checkpoint and 30% real-data sampling. The
mouth-only option instantiates just the mouth residual at the 128 px
decoder level. The 5,000-step geometry trial adds a frozen FAN loss on
lip landmark position and aperture with weight 1. It estimates landmarks
from the rendered and aligned target images and uses the target heatmap
confidence to skip weak detections. The extra model is training-only.
The geometry trial also has a larger training budget, so its final-step
comparison includes that difference.

The [ablation](files/v3.5-motion/ablate.sh) uses the same v3.4 checkpoint
and tests all residuals off, mouth only, eyes only and all enabled.
The [training queue](files/v3.5-motion/queue.sh) scores the final-step
checkpoints on my_video2, Matric, Jon Kyl, Jim Risch and a blurred Jim
Risch repeat. It includes the v2.8 baseline and v3.4 branches. The
10,000-step expanded-data run requires lower mean aperture error than
both v2.8 and the matched control, at most 0.01 correlation loss, at
least 2× GAGAvatar render speed and at most 0.10 dB low-yaw PSNR loss
on each test case. The prepared training set has 52 speakers, including
12 additional HDTF clips with 1,800 aligned frames in total. Original
training data and holdout files are linked into the expanded dataset.
Adaptive branch strength and mouth-interior supervision are separate
follow-up experiments. They are outside these two architecture and
landmark comparisons.

The runs appear on port 8777 and log to `~/lite_runs/gaga3d_v35/`.
Evaluation outputs are under `files/v3.5-motion/`.

## v4.1 direct expression pilot

The optional `direct_expression` checkpoint flag adds a bias-free 52 → 64 →
576 MLP at the v2.8 medium preset. Its 40,192 trainable parameters project
the saved MediaPipe ARKit-52 blendshapes onto three sets of 192 feature
offsets. The existing left-eye, right-eye and lip heatmaps weight the offsets
on the 64×64 decoder grid before local refinement. The last layer starts
at zero. The FLAME geometry path and its conditioning are retained.
This trial uses expression coefficients as proxies for eyelid, gaze and
mouth motion. Exact landmark distances would require another experiment.

The 600-step run used the original 40 real-data training speakers, with 36
used to fit the adapter and the last four in sorted order used to select a
checkpoint. Those four speakers may already be familiar to the backbone.
The adapter uses batch 4, seed 42, AdamW at 0.001, blink-weighted sampling,
the existing local eye loss and mouth RGB loss. Every save verifies all
frozen parameters and buffers against the v2.8 state. Step 450 gave the
lowest validation loss (0.14666, from 0.15135 at step zero). The final
step scored 0.14746. Outputs are inference checkpoints.

Use a fresh run directory and the original training drives, aligned data
and cached v3.3 training landmarks. The standard render command accepts
the new checkpoint and reads the 52-channel blend array from each drive.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  ~/lite-venv/bin/python -I tools/train_direct_expression.py \
  --out ~/lite_runs/gaga3d_v31/v41_direct --steps 600
```

The 12 speakers in the v3.5 extra training directory are reserved for
this evaluation. The previous expanded training experiment was skipped.
Keep those identities out of future training when reporting on this set.

## v4.2 eye-only adapter, geometry and inference

The eye stage starts from v2.8. It takes only the first 14 ARKit channels
and produces two 192-channel feature offsets over the eye masks. The FLAME
path still drives the full face. Downstream convolution can propagate local
changes beyond those masks. The eye objective uses the existing real eyelid
RGB and vertical-gradient loss and blink-weighted sampling.

The geometry stage starts from the selected eye checkpoint. It trains a
64 → 64 → 32 network on the 16 projected eye and lip landmarks and their
source coordinates sampled from the existing backward warp. It predicts
bounded 2D residuals with normalized Gaussian support at 64×64. Only the
fine warps for high-resolution skips and detail use the correction. The
per-axis limit is four pixels at 512×512. This stage uses eye loss plus
mouth RGB loss. Existing weights and buffers are checked at every save.
Each stage uses 36 real training identities, four internal validation
identities and 600 steps. The input split matches v4.1.

Use the following commands from the Lightweight model root. Training
reuses completed stages in the v42_eyes and v42_flow run directories.
The scoring and timing commands check the archived checkpoint hashes.
Use a fresh results directory and new hashes for different weights.

```bash
suite=files/semface-comparison/v42
CUDA_VISIBLE_DEVICES=0 bash "$suite/train.sh"
CUDA_VISIBLE_DEVICES=0 python3 "$suite/score.py"
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /mnt/pasindu_drive/semface/.venv-train/bin/python -I "$suite/speed.py"
python3 "$suite/report.py" > "$suite/RESULTS.md"
```

The standard render command reads both new architecture flags from
the checkpoint. Add `--fast-context` to enable inference-only folding
of adjacent convolution and batch normalization, channels-last weights
and FP16 preconversion in the context path. Numerical rounding can change
the output. The timing script compares the two modes on identical weights.
