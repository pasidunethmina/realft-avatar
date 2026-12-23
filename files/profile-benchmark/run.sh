#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
suite=files/profile-benchmark
comparison=files/semface-comparison/first-run
lite=$HOME/lite-venv/bin/python
sem=/mnt/pasindu_drive/semface/.venv-train/bin/python
personal=$HOME/lite_runs/gaga3d_v31/v43_personal/best.pt
mapfile -t models < <(cut -d ' ' -f 3- "$comparison/checkpoints.sha256")
sha256sum -c "$comparison/checkpoints.sha256"
sha256sum "${models[@]}" "$personal" > "$suite/checkpoints.sha256"
clips=(matric_comparison my_video2)
if (( $# )); then
    [[ $# == 1 && ( $1 == matric_comparison || $1 == my_video2 ) ]] || exit 2
    clips=("$1")
fi
for clip in "${clips[@]}"; do
    output=$suite/$clip
    input=$comparison/$clip
    sha256sum -c "$input/inputs.sha256"
    if [[ ! -s $output/render.json ]]; then
        "$sem" -I "$suite/render.py" "$input/inputs.sha256" "$output" --refiner "${models[1]}"
    fi
    mapfile -t sources < <(cut -d ' ' -f 3- "$input/inputs.sha256")
    if [[ ${SCORE_ONLY:-0} != 1 ]]; then
        "$lite" -I tools/render_video3d.py --kp "$output/sweep.npz" --checkpoint "${models[0]}" \
            --cuda-graph --codec FFV1 --out "$output/sweep-lightweight.avi"
        "$lite" -I tools/render_video3d.py --kp "${sources[0]}" --checkpoint "$personal" \
            --cuda-graph --codec FFV1 --out "$output/real-personal.avi"
    fi
    "$lite" -I tools/eval_video_perceptual.py --profiles --drive "${sources[0]}" --aligned "$(dirname "${sources[2]}")" \
        --render "gagavatar=$output/real-gagavatar.avi" --render "sparse=$output/real-sparse.avi" \
        --render "lightweight=$input/lightweight.avi" --render "semface=$input/semface.avi" \
        --render "personal=$output/real-personal.avi" --json "$output/real-scores.json"
done
