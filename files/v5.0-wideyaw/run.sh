#!/usr/bin/env bash
# v5.0 wide yaw: teach the 2D student the 45-90 degree poses it has never seen.
#
# One variable against v2.8: the synthetic training set gains a 45-90 degree band
# (150 renders per identity, half 45-65, half 65-90). Every other setting is v2.8's,
# including the warm start, 30% real frames and the flow weight.
#
# Writes only to the home disk (/mnt/pasindu_drive is 99% full):
#   /home/pasindu/gaga_data_wide   the new teacher renders (+ keypoints, landmarks, flow)
#   /home/pasindu/gaga_data_mix    symlinks: old set + new set, read by train3d.py
#   /home/pasindu/lite_runs/gaga3d_v50_wideyaw   the run
#
#   setsid nohup bash files/v5.0-wideyaw/run.sh > /home/pasindu/lite_runs/v50.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU=${GPU:-1}
OLD=/mnt/pasindu_drive/gaga_data
WIDE=/home/pasindu/gaga_data_wide
MIX=/home/pasindu/gaga_data_mix
RUN=/home/pasindu/lite_runs/gaga3d_v50_wideyaw
V28=/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt
REAL=/home/pasindu/real_data/built
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
LITE=/home/pasindu/lite-venv/bin/python
BANDS=0:10,10:17,17:25,25:35,35:45,45:60,60:90
NOISE='^W0000|^I0000|Warning|warn'
gaga() { CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl \
         nice -n 10 "$SF" "$@" 2>&1 | grep --line-buffered -vE "$NOISE"; }
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "1/6 teacher renders, 45-90 deg"
mkdir -p "$WIDE"
cp -n "$OLD/kp_indices.json" "$WIDE/"
gaga tools/gaga_data.py --out "$WIDE" --samples 150 --yaw-bands 45:65,65:90 \
     --seed 5678 --resume

stamp "2/6 keypoints, landmarks, flow"
gaga tools/gaga_keypoints.py --data "$WIDE"
gaga tools/gaga_keypoints.py --data "$WIDE" --face-landmarks
gaga tools/gaga_flow.py --data "$WIDE"
cmp <("$LITE" -I -c "import json,sys;print(json.load(open(sys.argv[1]))['indices'])" "$WIDE/kp_indices.json") \
    <("$LITE" -I -c "import json,sys;print(json.load(open(sys.argv[1]))['indices'])" "$OLD/kp_indices.json")

stamp "3/6 combined data directory (symlinks only)"
for split in train holdout; do
  mkdir -p "$MIX/$split"
  for d in "$OLD/$split"/*/;  do ln -sfn "${d%/}" "$MIX/$split/$(basename "$d")"; done
  for d in "$WIDE/$split"/*/; do ln -sfn "${d%/}" "$MIX/$split/$(basename "$d")_w"; done
done
cp "$OLD/kp_indices.json" "$MIX/"
echo "train dirs $(ls "$MIX/train" | wc -l), holdout dirs $(ls "$MIX/holdout" | wc -l)"

stamp "4/6 baseline: v2.8 on the standard holdout and on the 45-90 holdout"
mkdir -p "$RUN"
CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I tools/eval3d.py --checkpoint "$V28" --size 512 \
    --batch 4 --device cuda:0 --bands $BANDS --json-out "$RUN/eval_std_v28.json" > "$RUN/eval_std_v28.log" 2>&1
CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I tools/eval3d.py --checkpoint "$V28" --size 512 \
    --batch 4 --device cuda:0 --bands $BANDS --data "$WIDE" --max-frames 2850 \
    --json-out "$RUN/eval_wide_v28.json" > "$RUN/eval_wide_v28.log" 2>&1

stamp "5/6 fine-tune (v2.8 settings, mixed data)"
CUDA_VISIBLE_DEVICES=$GPU nice -n 10 "$LITE" -I tools/train3d.py \
    --data "$MIX" --out "$RUN" --init-from "$V28" \
    --preset m --num-kp 37 --size 512 --ref-size 256 \
    --expression-film --anatomical-heatmaps --local-refine --reference-detail \
    --w-flow 20 --w-expression-region 1 --lip-loss-scale 3 --open-mouth-bias 2 \
    --lr 2e-5 --w-gan 0 --w-gan-region 0 --batch 4 --seed 42 \
    --steps 6000 --val-every 250 --save-every 250 --val-frames 320 \
    --real-data "$REAL" --real-frac 0.3 --device cuda:0

stamp "6/6 score best.pt on both holdouts"
for ck in best; do
  CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I tools/eval3d.py --checkpoint "$RUN/$ck.pt" --size 512 \
      --batch 4 --device cuda:0 --bands $BANDS --json-out "$RUN/eval_std_$ck.json" > "$RUN/eval_std_$ck.log" 2>&1
  CUDA_VISIBLE_DEVICES=$GPU "$LITE" -I tools/eval3d.py --checkpoint "$RUN/$ck.pt" --size 512 \
      --batch 4 --device cuda:0 --bands $BANDS --data "$WIDE" --max-frames 2850 \
      --json-out "$RUN/eval_wide_$ck.json" > "$RUN/eval_wide_$ck.log" 2>&1
done
stamp "done"
