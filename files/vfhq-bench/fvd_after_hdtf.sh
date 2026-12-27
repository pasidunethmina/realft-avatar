#!/usr/bin/env bash
# FVD on the 49 scored VFHQ clips, started once the HDTF FVD job (GPU 1) has finished. 49 frames per clip -> 3 windows each.
cd "/home/pasindu/Lightweight model"
while pgrep -f "fvd_score.py.*hdtf_bench" > /dev/null; do sleep 30; done
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/fvd_score.py \
  $(sed 's|^|/mnt/pasindu_drive/vfhq_bench/|' files/vfhq-bench/vfhq_clips_scored.txt) \
  --arms gagavatar,semface,ours_r9,ours_r10 --json files/vfhq-bench/fvd_vfhq.json > files/vfhq-bench/vfhq_fvd.out 2>&1
echo FVDDONE >> files/vfhq-bench/vfhq_fvd.out
