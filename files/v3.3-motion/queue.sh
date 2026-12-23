#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
suite=$HOME/lite_runs/gaga3d_v33
out=files/v3.3-motion
prior=files/v3.2-semface
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
student=$HOME/lite-venv/bin/python
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
mkdir -p "$out"/{scores,videos,logs}
echo "Waiting for control training and landmark targets"
until rg -q '^done at step 2000' "$suite/v33_control/train.log"; do
    kill -0 "$(cat "$suite/control.pid")"
    sleep 10
done
for directory in "$HOME"/real_data/built/train/*; do
    if [[ -f $directory/params.npz ]]; then
        test -s "$suite/targets/$(basename "$directory").npz"
    fi
done
clips=(my_video matric_comparison JonKyl_0 JimRisch_0 JimRisch_0_blur)
models=(control mouth eyes)
checkpoints=(/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt "$HOME/lite_runs/gaga3d_v31/A_blink/best.pt")
for model in "${models[@]}"; do
    arm=v33_$model
    if [[ $model != control ]] && ! rg -q '^done at step 2000' "$suite/$arm/train.log" 2>/dev/null; then
        echo "$(date -Is) training $arm"
        bash "$out/train.sh" "$arm" 2000 --motion-region "$model" --motion-targets "$suite/targets" --w-motion 2
    fi
    ck="$suite/$arm/last.pt"
    checkpoints+=("$ck")
    echo "$(date -Is) rendering $arm"
    for clip in "${clips[@]}"; do
        "$student" -I tools/render_video3d.py --kp "$prior/drives/$clip-v3d.npz" --checkpoint "$ck" --cuda-graph --out "$out/videos/$clip-$model.mp4" >>"$out/logs/$model.log" 2>&1
    done
done
echo "$(date -Is) benchmarking"
"$teacher" -I -u files/v3.1-motion/benchmark.py --drive "$prior/drives/matric_comparison-v3d.npz" "${checkpoints[@]}" >"$out/logs/benchmark.log" 2>&1
for clip in "${clips[@]}"; do
    echo "$(date -Is) scoring $clip"
    aligned=$HOME/real_data/built/holdout/${clip%_blur}
    if [[ $clip == my_video || $clip == matric_comparison ]]; then aligned=$HOME/real_data/testclips/built/holdout/$clip; fi
    inputs=(--render "v28=$prior/videos/$clip-v28-v3d.mp4" --render "blink=$prior/videos/$clip-blink-v3d.mp4")
    for model in "${models[@]}"; do inputs+=(--render "$model=$out/videos/$clip-$model.mp4"); done
    "$teacher" -I tools/eval_face_motion.py --drive "$prior/drives/$clip-v3d.npz" --aligned "$aligned" "${inputs[@]}" --track v28 blink "${models[@]}" --json "$out/scores/$clip.json" >"$out/logs/$clip.log" 2>&1
done
"$student" -I "$out/report.py"
echo "$(date -Is) complete"
