#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.5-motion
suite=$HOME/lite_runs/gaga3d_v35
prior=files/v3.4-motion
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
for clip in my_video2 matric_comparison JonKyl_0 JimRisch_0 JimRisch_0_blur; do
    drive=files/v3.2-semface/drives/$clip-v3d.npz
    aligned=$HOME/real_data/built/holdout/${clip%_blur}
    if [[ $clip == my_video2 ]]; then
        drive=$prior/my_video2/drives/my_video2.npz
        aligned=$prior/my_video2/built/holdout/my_video2
    elif [[ $clip == matric_comparison ]]; then
        aligned=$HOME/real_data/testclips/built/holdout/$clip
    fi
    inputs=(--render "all=$prior/videos/$clip-branches.mp4")
    for mode in off mouth eyes; do
        video="$out/videos/$clip-ablate-$mode.mp4"
        "$HOME/lite-venv/bin/python" -I tools/render_video3d.py --kp "$drive" --checkpoint "$HOME/lite_runs/gaga3d_v34/v34_branches/last.pt" --face-branches "$mode" --cuda-graph --out "$video"
        inputs+=(--render "$mode=$video")
    done
    /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/eval_face_motion.py --drive "$drive" --aligned "$aligned" "${inputs[@]}" --track all off mouth eyes --json "$out/scores/$clip-ablation.json" >"$out/logs/$clip-ablation.log" 2>&1
done
echo finished
