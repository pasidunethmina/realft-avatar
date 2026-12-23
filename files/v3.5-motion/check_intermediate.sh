#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=files/v3.5-motion
prior=files/v3.4-motion/my_video2
suite=$HOME/lite_runs/gaga3d_v35/v35_control
student=$HOME/lite-venv/bin/python
evaluator=/mnt/pasindu_drive/semface/.venv-train/bin/python
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}

for clip in my_video2 matric_comparison JonKyl_0 JimRisch_0; do
    drive=files/v3.2-semface/drives/$clip-v3d.npz
    aligned=$HOME/real_data/built/holdout/$clip
    base=files/v3.2-semface/videos/$clip-v28-v3d.mp4
    renders=()
    tracked=()
    if [[ $clip == my_video2 ]]; then
        drive=$prior/drives/my_video2.npz
        aligned=$prior/built/holdout/my_video2
        base=$prior/v28.mp4
        for label in best best_real; do
            video=$out/videos/$clip-control-$label.mp4
            "$student" -I tools/render_video3d.py --kp "$drive" --checkpoint "$suite/$label.pt" --cuda-graph --out "$video"
            renders+=(--render "$label=$video")
            tracked+=("$label")
        done
        tracked+=(v28 last)
    elif [[ $clip == matric_comparison ]]; then
        aligned=$HOME/real_data/testclips/built/holdout/$clip
    fi
    "$evaluator" -I tools/eval_face_motion.py --drive "$drive" --aligned "$aligned" \
        --render "v28=$base" --render "last=$out/videos/$clip-control.mp4" "${renders[@]}" \
        --track "${tracked[@]}" --regional-baseline v28 --json "$out/scores/$clip-regional.json" \
        >"$out/logs/$clip-regional.log" 2>&1
    echo "Scored $clip"
done
