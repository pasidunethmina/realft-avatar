#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash files/semface-comparison/run.sh NEW_OUTPUT_DIR [all|my_video2|matric_comparison|JonKyl_0|JimRisch_0]" >&2
    exit 2
fi
output=$(realpath -m -- "$1")
case "${2:-all}" in
    all) clips=(my_video2 matric_comparison JonKyl_0 JimRisch_0) ;;
    my_video2|matric_comparison|JonKyl_0|JimRisch_0) clips=("$2") ;;
    *)
        [[ $2 =~ ^[A-Za-z0-9]+_0$ ]] || exit 2
        clips=("$2") ;;
esac
cd "$(dirname "$0")/../.."
semface=/mnt/pasindu_drive/semface
sem_python=$semface/.venv-train/bin/python
lite_python=$HOME/lite-venv/bin/python
sem_checkpoint=$(realpath -- "${SEMFACE_CHECKPOINT:-$semface/weights/refiner/student_base.pt}")
lite_checkpoint=$(realpath -- "${LITE_CHECKPOINT:-/mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt}")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
rasterizer=$semface/third_party/diff-gaussian-rasterization-32d/build/lib.linux-x86_64-cpython-311

if [[ ${EXPANDED_STEP:-0} == 1 ]]; then
    [[ $(basename "$output") == "${clips[0]}" && ${#clips[@]} == 1 ]] || exit 2
    output=$(dirname "$output")
    [[ -f $output/checkpoints.sha256 && ! -L $output/${clips[0]} ]] || exit 2
else
    mkdir -- "$output"
    sha256sum "$lite_checkpoint" "$sem_checkpoint" > "$output/checkpoints.sha256"
    nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv > "$output/hardware.csv"
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES" >> "$output/hardware.csv"
fi
for clip in "${clips[@]}"; do
    case "$clip" in
        my_video2)
            drive=files/v3.4-motion/my_video2/drives/my_video2.npz
            aligned=files/v3.4-motion/my_video2/built/holdout/my_video2
            source=my_video2.mp4 ;;
        matric_comparison)
            drive=files/v3.2-semface/drives/$clip-v3d.npz
            aligned=$HOME/real_data/testclips/built/holdout/$clip
            source=$HOME/real_data/testclips/videos/$clip.mp4 ;;
        *)
            drive=files/v3.2-semface/drives/$clip-v3d.npz
            aligned=$HOME/real_data/built/holdout/$clip
            source=/mnt/pasindu_drive/hdtf_raw/$clip.mp4
            if [[ ! -f $drive ]]; then
                drive=$HOME/real_data/drives/$clip.npz
                if [[ ! -d $aligned ]]; then
                    extra=$HOME/lite_runs/gaga3d_v35/extra
                    drive=$extra/drives/$clip.npz
                    aligned=$extra/built/train/$clip
                fi
            fi ;;
    esac
    target=$output/$clip
    mkdir -p "$target"
    sha256sum "$drive" "$source" "$aligned/params.npz" > "$target/inputs.sha256"
    "$lite_python" -I tools/render_video3d.py --kp "$drive" --checkpoint "$lite_checkpoint" \
        --cuda-graph --codec FFV1 --out "$target/lightweight.avi" | tee "$target/lightweight.log"
    PYTHONPATH="$rasterizer" "$sem_python" tools/render_teacher_drive.py --drive "$drive" --source "$source" \
        --refiner-checkpoint "$sem_checkpoint" --refiner-cuda-graph --codec FFV1 \
        --out "$target/semface.avi" | tee "$target/semface.log"
    renders=(--render "lightweight=$target/lightweight.avi" --render "semface=$target/semface.avi")
    "$sem_python" -I tools/eval_face_motion.py --drive "$drive" --aligned "$aligned" \
        "${renders[@]}" --track lightweight semface --json "$target/motion.json" > "$target/tracking.log" 2>&1
    "$lite_python" -I tools/eval_video_perceptual.py --drive "$drive" --aligned "$aligned" \
        "${renders[@]}" --json "$target/perceptual.json"
done
if [[ ${EXPANDED_STEP:-0} == 1 ]]; then exit 0; fi
"$sem_python" -I files/semface-comparison/benchmark.py "$output"
python3 files/semface-comparison/report.py "$output" | tee "$output/RESULTS.md"
