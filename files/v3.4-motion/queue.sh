#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.4-motion
suite=$HOME/lite_runs/gaga3d_v34
prior=files/v3.2-semface
student=$HOME/lite-venv/bin/python
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
baseline=/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt
control=$HOME/lite_runs/gaga3d_v33/v33_control/last.pt
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
mkdir -p "$out"/{logs,videos,scores}
clips=(my_video2 matric_comparison JonKyl_0 JimRisch_0 JimRisch_0_blur)
arms=(highres gate branches)
checkpoints=("$baseline" "$control")
if [[ ! -s "$out/logs/preflight.log" ]]; then
    "$teacher" -I -u files/v3.1-motion/benchmark.py "$baseline" "$suite/v34_smoke/last.pt" >"$out/logs/preflight.log" 2>&1
fi
for arm in "${arms[@]}"; do
    steps=2000
    case "$arm" in
        highres) flag=--highres-landmarks ;;
        gate) flag=--expression-reference-gate ;;
        branches) flag=--separate-face-features; steps=3000 ;;
    esac
    if [[ $arm == highres && -n ${V34_ACTIVE_TRAINER:-} ]]; then
        echo "$(date -Is) waiting for existing highres trainer $V34_ACTIVE_TRAINER"
        while ps -p "$V34_ACTIVE_TRAINER" -o stat= | rg -q '^[^Z]'; do sleep 10; done
        rg -q '^done at step 2000' "$suite/v34_highres/train.log"
    else
        echo "$(date -Is) training $arm"
        bash "$out/train.sh" "v34_$arm" "$steps" "$flag"
    fi
    checkpoints+=("$suite/v34_$arm/last.pt")
done

score() {
    local suffix=$1
    "$teacher" -I -u files/v3.1-motion/benchmark.py "${checkpoints[@]}" >"$out/logs/benchmark$suffix.log" 2>&1
    for clip in "${clips[@]}"; do
        echo "$(date -Is) scoring $clip$suffix"
        aligned=$HOME/real_data/built/holdout/${clip%_blur}
        if [[ $clip == matric_comparison ]]; then aligned=$HOME/real_data/testclips/built/holdout/$clip; fi
        drive="$prior/drives/$clip-v3d.npz"
        inputs=(--render "v28=$prior/videos/$clip-v28-v3d.mp4" --render "control=files/v3.3-motion/videos/$clip-control.mp4")
        if [[ $clip == my_video2 ]]; then
            new_clip=$out/my_video2
            test -f "$new_clip/ready"
            drive="$new_clip/drives/my_video2.npz"
            aligned="$new_clip/built/holdout/my_video2"
            inputs=(--render "v28=$new_clip/v28.mp4" --render "control=$new_clip/control.mp4")
        fi
        for arm in "${arms[@]}"; do
            video="$out/videos/$clip-$arm.mp4"
            if [[ ! -s $video ]]; then
                "$student" -I tools/render_video3d.py --kp "$drive" --checkpoint "$suite/v34_$arm/last.pt" --cuda-graph --out "$video" >>"$out/logs/render-$arm.log" 2>&1
            fi
            inputs+=(--render "$arm=$video")
        done
        "$teacher" -I tools/eval_face_motion.py --drive "$drive" --aligned "$aligned" "${inputs[@]}" --track v28 control "${arms[@]}" --json "$out/scores/$clip$suffix.json" >"$out/logs/$clip$suffix.log" 2>&1
    done
}
score ""
"$student" -I "$out/report.py"
if [[ -s "$out/combination.txt" ]]; then
    read -ra flags < "$out/combination.txt"
    echo "$(date -Is) training combined"
    bash "$out/train.sh" v34_combined 10000 "${flags[@]}"
    arms+=(combined)
    checkpoints+=("$suite/v34_combined/last.pt")
    score "-combined"
    "$student" -I "$out/report.py" --combined
fi
echo "$(date -Is) complete"
