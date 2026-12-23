#!/usr/bin/env bash
# Add the test people in ~/ava256/test_ids.txt to the benchmark (slim download, ~20 MB each),
# render every model for the new ones only, then score ALL test people.
#   GPU=0 bash files/multiview-bench/add_people.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
GPU=${GPU:-0}
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
LITE=/home/pasindu/lite-venv/bin/python
NOISE='^W0000|^I0000|Warning|warn|tqdm|pos_axes|tform|mini_batch|image_data'
AVA=/home/pasindu/ava256
OURS=(--refiner ours_full=/home/pasindu/lite_runs/splat_refiner/full/student.pt)
STUDENT="lite_v28=/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt"
for cap in $(grep -v '^#' $AVA/test_ids.txt); do
  sid=${cap##*--}; b=$AVA/bench/$sid
  [[ -s $b/renders/.done ]] && continue
  echo "== $sid $(date +%T)"
  if [[ ! -d $AVA/data/$cap && ! -f $AVA/data_test/$cap/.fetched ]]; then
    "$LITE" -I $AVA/slim_fetch.py "$cap" && touch $AVA/data_test/$cap/.fetched || continue
  fi
  src=$AVA/data_test/$cap; [[ -d $AVA/data/$cap ]] && src=$AVA/data/$cap
  [[ -s $b/meta.json ]] || "$LITE" -I files/multiview-bench/prepare.py "$src" "$b" || continue
  for t in 1 2 3; do [[ -s $b/drive.npz ]] && break; CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
      "$SF" tools/video_to_kp.py --video "$b/frontal.avi" --track-ref "$b/ref.png" --out "$b/drive.npz" \
      --no-smooth 2>&1 | grep -vE "$NOISE" | tail -1; [[ -s $b/drive.npz ]] || sleep 120; done
  [[ -s $b/drive.npz ]] || continue
  CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
      "$SF" -I files/multiview-bench/render.py "$b" "${OURS[@]}" 2>&1 | grep -vE "$NOISE" | tail -2
  for d in "$b"/renders/*/; do
    CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I tools/render_video3d.py --kp "$d/drive.npz" \
        --checkpoint "${STUDENT#*=}" --codec FFV1 --out "$d/${STUDENT%%=*}.avi" > /dev/null 2>&1
  done
  date > $b/renders/.done
done
CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I files/multiview-bench/score.py $AVA/bench/*/ \
    --json files/multiview-bench/scores.json --sheet files/multiview-bench/sheet.jpg 2>&1 | grep -vi warn
