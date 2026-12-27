#!/usr/bin/env bash
# FVD + FID on the 49 scored VFHQ clips (r10 era arms), after the FVD-only run finishes; reuses its FVD cache.
cd "/home/pasindu/Lightweight model"
while pgrep -f "fvd_score.py /mnt/pasindu_drive/vfhq_bench" > /dev/null; do sleep 30; done
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
nice -n 10 /mnt/pasindu_drive/semface/.venv-train/bin/python -I tools/fvd_score.py \
  $(sed 's|^|/mnt/pasindu_drive/vfhq_bench/|' files/vfhq-bench/vfhq_clips_scored.txt) \
  --arms gagavatar,semface,ours_r9,ours_r10 --json files/vfhq-bench/fvdfid_vfhq.json > files/vfhq-bench/vfhq_fvdfid.out 2>&1
echo FIDDONE >> files/vfhq-bench/vfhq_fvdfid.out
