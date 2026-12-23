#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.5-motion
root=$HOME/lite_runs/gaga3d_v35/extra
mkdir -p "$root"/{drives,renders,built/train,logs}
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
student=$HOME/lite-venv/bin/python
for path in "$HOME"/real_data/built/train/* "$HOME"/real_data/built/holdout; do
    link="$root/built/${path#*/real_data/built/}"
    test -e "$link" || ln -s "$path" "$link"
done
while read -r clip; do
    echo "$(date -Is) $clip"
    if [[ ! -s $root/drives/$clip.npz ]]; then
        "$teacher" -I -u tools/video_to_kp.py --video "/mnt/pasindu_drive/hdtf_raw/$clip.mp4" --max-frames 300 --track-ref video --save-placement --out "$root/drives/$clip.npz" >"$root/logs/$clip.log" 2>&1 || continue
    fi
    "$student" -I tools/render_video3d.py --kp "$root/drives/$clip.npz" --checkpoint /mnt/pasindu_drive/lite_runs/gaga3d_v25_lipkp/best.pt --cuda-graph --out "$root/renders/$clip.mp4" >>"$root/logs/$clip.log" 2>&1
done < <(python3 -c 'import json;print(*json.load(open("files/v3.5-motion/extra.json"))["train"],sep="\n")')
"$teacher" -I -u tools/real_data.py --drives "$root/drives" --renders "$root/renders" --split "$out/extra.json" --out "$root/built" --stride 2
test "$(find "$root/built/train" -mindepth 1 -maxdepth 1 -type d | wc -l)" -gt 0
touch "$root/ready"
