#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.2-semface
real=$HOME/real_data
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
student=$HOME/lite-venv/bin/python
baseline=/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt
blink=$HOME/lite_runs/gaga3d_v31/A_blink/best.pt
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
mkdir -p "$out"/{drives,videos,scores,logs}
variants=(v3d v3c_raw v3c_cal v3c_lips)
for spec in my_video:44 matric_comparison:21 JonKyl_0:15 JimRisch_0:24 JimRisch_0_blur:24; do
  clip=${spec%:*}
  ref=${spec#*:}
  perturbation=()
  if [[ $clip == my_video || $clip == matric_comparison ]]; then
    video=$real/testclips/videos/$clip.mp4
    aligned=$real/testclips/built/holdout/$clip
    limit=0
  else
    video=/mnt/pasindu_drive/hdtf_raw/${clip%_blur}.mp4
    aligned=$real/built/holdout/${clip%_blur}
    limit=300
    if [[ $clip == *_blur ]]; then perturbation=(--ablation-blur 1.5); fi
  fi
  echo "$(date -Is) $clip drive"
  "$teacher" -I -u tools/video_to_kp.py --video "$video" --track-ref video --ref-frame "$ref" --max-frames "$limit" --out "$out/drives/$clip-v3d.npz" --semface-ablation "$out/drives" "${perturbation[@]}" >"$out/logs/$clip-drive.log" 2>&1
  # The baseline name ends in -v3d. Use that same stem for its paired variants.
  renders=()
  labels=()
  compare=()
  for variant in "${variants[@]}"; do
    drive="$out/drives/$clip-v3d.npz"
    if [[ $variant != v3d ]]; then
      drive="$out/drives/$clip-v3d-$variant.npz"
      compare+=(--compare-drive "flame_$variant=$drive")
    fi
    for model in v28 blink; do
      checkpoint=$baseline
      if [[ $model == blink ]]; then checkpoint=$blink; fi
      name="$model-$variant"
      render="$out/videos/$clip-$name.mp4"
      "$student" -I -u tools/render_video3d.py --kp "$drive" --checkpoint "$checkpoint" --cuda-graph --out "$render" >>"$out/logs/$clip-render.log" 2>&1
      renders+=(--render "$name=$render")
      labels+=("$name")
    done
  done
  echo "$(date -Is) $clip scoring"
  "$teacher" -I -u tools/eval_face_motion.py --aligned "$aligned" --drive "$out/drives/$clip-v3d.npz" "${renders[@]}" "${compare[@]}" --track "${labels[@]}" --json "$out/scores/$clip.json" >"$out/logs/$clip-score.log" 2>&1
done
echo "$(date -Is) matched speed test"
"$teacher" -I -u files/v3.1-motion/benchmark.py --drive "$out/drives/matric_comparison-v3d-v3c_lips.npz" "$baseline" "$blink" >"$out/logs/benchmark.log" 2>&1
echo "$(date -Is) finished"
