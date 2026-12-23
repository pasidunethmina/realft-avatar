#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
suite=$HOME/lite_runs/gaga3d_v35
out=files/v3.5-motion
prior=files/v3.4-motion
student=$HOME/lite-venv/bin/python
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
wait_for() {
    until rg -q "$1" "$suite/$2"; do
        kill -0 "$(cat "$suite/$3.pid")"
        sleep 10
    done
}
echo "Waiting for matched control"
wait_for '^done at step 3000' v35_control/train.log control
for arm in mouth geometry; do
    steps=3000
    flags=(--mouth-features)
    if [[ $arm == geometry ]]; then
        steps=5000
        flags+=(--w-lip-geometry 1)
    fi
    echo "$(date -Is) training $arm"
    bash "$out/train.sh" "v35_$arm" "$steps" "${flags[@]}"
done
wait_for '^finished' ablate.log ablate
checkpoints=(/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt "$HOME/lite_runs/gaga3d_v34/v34_branches/last.pt")
arms=(control mouth geometry)
score_trials() {
    local suffix=$1
    local paths=("${checkpoints[@]}")
    for arm in "${arms[@]}"; do paths+=("$suite/v35_$arm/last.pt"); done
    "$teacher" -I -u files/v3.1-motion/benchmark.py "${paths[@]}" >"$out/logs/benchmark$suffix.log" 2>&1
    for clip in my_video2 matric_comparison JonKyl_0 JimRisch_0 JimRisch_0_blur; do
        echo "$(date -Is) scoring $clip$suffix"
        drive=files/v3.2-semface/drives/$clip-v3d.npz
        aligned=$HOME/real_data/built/holdout/${clip%_blur}
        base=files/v3.2-semface/videos/$clip-v28-v3d.mp4
        if [[ $clip == my_video2 ]]; then
            drive=$prior/my_video2/drives/my_video2.npz
            aligned=$prior/my_video2/built/holdout/my_video2
            base=$prior/my_video2/v28.mp4
        elif [[ $clip == matric_comparison ]]; then
            aligned=$HOME/real_data/testclips/built/holdout/$clip
        fi
        inputs=(--render "v28=$base" --render "branches=$prior/videos/$clip-branches.mp4")
        for arm in "${arms[@]}"; do
            video=$out/videos/$clip-$arm.mp4
            if [[ -z $suffix || $arm == expanded ]]; then
                "$student" -I tools/render_video3d.py --kp "$drive" --checkpoint "$suite/v35_$arm/last.pt" --cuda-graph --out "$video" >>"$out/logs/$arm.log" 2>&1
            fi
            inputs+=(--render "$arm=$video")
        done
        "$teacher" -I tools/eval_face_motion.py --drive "$drive" --aligned "$aligned" "${inputs[@]}" --track v28 branches "${arms[@]}" --json "$out/scores/$clip$suffix.json" >"$out/logs/$clip$suffix.log" 2>&1
    done
    "$student" -I "$out/report.py" "$suffix"
}
score_trials ""
if [[ -s $out/winner.txt ]]; then
    while [[ ! -f "$suite/extra/ready" ]]; do
        kill -0 "$(cat "$suite/extra.pid")"
        sleep 15
    done
    winner=$(cat "$out/winner.txt")
    case "$winner" in
        mouth) flags=(--mouth-features) ;;
        geometry) flags=(--mouth-features --w-lip-geometry 1) ;;
        branches) flags=(--separate-face-features) ;;
        *) exit 2 ;;
    esac
    echo "$(date -Is) expanded run using $winner"
    bash "$out/train.sh" v35_expanded 10000 --real-data "$suite/extra/built" "${flags[@]}"
    arms+=(expanded)
    score_trials "-expanded"
fi
echo "$(date -Is) complete"
