#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.5-motion
prior=files/v3.4-motion
suite=$HOME/lite_runs/gaga3d_v35
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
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
    video=$out/videos/$clip-control.mp4
    "$HOME/lite-venv/bin/python" -I tools/render_video3d.py --kp "$drive" --checkpoint "$suite/v35_control/last.pt" --cuda-graph --out "$video"
    /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/eval_face_motion.py --drive "$drive" --aligned "$aligned" --render "control=$video" --track control --json "$out/scores/$clip-control.json" >"$out/logs/$clip-control.log" 2>&1
done
echo finished
