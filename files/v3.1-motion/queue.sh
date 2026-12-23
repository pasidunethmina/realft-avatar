#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
suite=$HOME/lite_runs/gaga3d_v31
out=files/v3.1-motion
root=$HOME/real_data/testclips
base=/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt
py=$HOME/lite-venv/bin/python
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
arms=()
clips=(my_video matric_comparison)
render_arm() {
 local arm=$1
 grep -q '^done at step' "$suite/$arm/train.log" || return 1
 for clip in "${clips[@]}"; do
   "$py" -I tools/render_video3d.py --kp "$root/drives/$clip.npz" --checkpoint "$suite/$arm/best.pt" --cuda-graph --out "$out/$clip-$arm.mp4" || return 1
 done
 arms+=("$arm")
}
score() {
 local tag=$1
 local checks=(--checkpoint "v28=$base") paths=("$base")
 for arm in "${arms[@]}"; do
   checks+=(--checkpoint "$arm=$suite/$arm/best.pt")
   paths+=("$suite/$arm/best.pt")
 done
 "$teacher" -I -u "$out/benchmark.py" "${paths[@]}" >"$out/benchmark$tag.log" 2>&1 || echo "benchmark failed"
 "$py" -I tools/eval_real.py --batch 2 "${checks[@]}" --json-out "$out/heldout$tag.json" >"$out/heldout$tag.log" 2>&1 || echo "holdout failed"
 for clip in "${clips[@]}"; do
   renders=(--render "neural=files/v3.0-motion/$clip-neural.mp4")
   for arm in "${arms[@]}"; do renders+=(--render "$arm=$out/$clip-$arm.mp4"); done
   "$teacher" -I tools/eval_face_motion.py --aligned "$root/built/holdout/$clip" --drive "$root/drives/$clip.npz" "${renders[@]}" --track neural "${arms[@]}" --json "$out/$clip$tag.json" >"$out/$clip$tag.log" 2>&1 || echo "motion scoring failed $clip"
 done
}
echo "Waiting for A_blink"
while kill -0 "$(cat "$suite/A.pid")" 2>/dev/null && ! grep -q '^done at step' "$suite/A_blink/train.log"; do sleep 10; done
render_arm A_blink || echo "A failed"
for arm in B_eyes C_temporal; do
 echo "$(date -Is) starting $arm"
 if [[ $arm == B_eyes ]]; then flags=(--eyelid-kp --num-kp 53 --grow-kp); else flags=(--w-temporal-face 2); fi
 if bash "$suite/train.sh" "$arm" 3000 "${flags[@]}"; then render_arm "$arm" || echo "$arm render failed"; else echo "$arm training failed"; fi
done
score ""
if [[ ${#arms[@]} == 3 ]] && "$py" -I "$out/select.py" >"$out/selection.log" 2>&1; then
 read -ra flags < "$out/combination.txt"
 echo "$(date -Is) D_combined ${flags[*]}"
 bash "$suite/train.sh" D_combined 5000 "${flags[@]}"
 render_arm D_combined
 score "-combined"
fi
echo "$(date -Is) finished"
