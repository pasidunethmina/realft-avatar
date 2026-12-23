#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.4-motion/my_video2
mkdir -p "$out"/{drives,alignment}
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl:${LD_LIBRARY_PATH:-}
teacher=/mnt/pasindu_drive/semface/.venv-train/bin/python
student=$HOME/lite-venv/bin/python
drive=$out/drives/my_video2.npz
"$teacher" -I -u tools/video_to_kp.py --video my_video2.mp4 --track-ref video --save-placement --out "$drive"
"$student" -I -u tools/render_video3d.py --kp "$drive" --checkpoint /mnt/pasindu_drive/lite_runs/gaga3d_v25_lipkp/best.pt --cuda-graph --out "$out/alignment/my_video2.mp4"
printf '%s\n' '{"train":[],"holdout":["my_video2"]}' > "$out/split.json"
"$teacher" -I -u tools/real_data.py --drives "$out/drives" --renders "$out/alignment" --videos . --split "$out/split.json" --out "$out/built" --stride 1
"$student" -I -u tools/render_video3d.py --kp "$drive" --checkpoint /mnt/pasindu_drive/lite_runs/gaga3d_v28_realmix_probe/best.pt --cuda-graph --out "$out/v28.mp4"
"$student" -I -u tools/render_video3d.py --kp "$drive" --checkpoint "$HOME/lite_runs/gaga3d_v33/v33_control/last.pt" --cuda-graph --out "$out/control.mp4"
touch "$out/ready"
