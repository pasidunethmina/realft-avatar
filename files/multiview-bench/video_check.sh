#!/usr/bin/env bash
# Non-Ava check: drive every arm from an ordinary video (frame 0 = reference), score vs the real frames.
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_VISIBLE_DEVICES=0
L=files/multiview-bench/video_check.log
NOISE='^W0000|^I0000|Warning|warn|tqdm|pos_axes|tform|mini_batch|image_data'
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -gt 4000 ]; do sleep 60; done; }
for v in my_video matric_comparison; do
  b=/home/pasindu/ava256/video_check/$v; mkdir -p $b
  $SF -I -c "
import cv2,json; c=cv2.VideoCapture('$v.mp4'); ok,f=c.read(); cv2.imwrite('$b/ref.png',f)
json.dump({'capture':'$v','front':'v','ref_frame':0,'cameras':{'v':{'yaw':0.0,'pitch':0.0}}},open('$b/meta.json','w'))"
  waitgpu
  [[ -s $b/drive.npz ]] || $SF tools/video_to_kp.py --video $v.mp4 --track-ref video --ref-frame 0 --out $b/drive.npz --no-smooth 2>&1 | grep -vE "$NOISE" | tail -1 >> $L
  waitgpu
  nice -n 10 $SF -I files/multiview-bench/render.py $b --models gagavatar,semface,sparse \
    --refiner ours_realft=/home/pasindu/lite_runs/realft/r1/best.pt:sparse \
    --refiner ours_realft2=/home/pasindu/lite_runs/realft/r2/best.pt:sparse 2>&1 | grep -vE "$NOISE" | tail -1 >> $L
  waitgpu
  nice -n 10 $SF -I files/multiview-bench/video_check.py $b $v.mp4 2>&1 | grep -vE "$NOISE" >> $L
done
echo "$(date +%T) VIDEODONE" >> $L
