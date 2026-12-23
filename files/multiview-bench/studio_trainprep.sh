#!/bin/bash
# 22 Dec: re-run of studio_chain.sh step (1b) after the tracking fix in prep_realft.py (first run made 0 people). GPU 0.
cd "/home/pasindu/Lightweight model"; A=/home/pasindu/ava256; O=files/multiview-bench/final3_out; L="/home/pasindu/Lightweight model/files/multiview-bench/studio_chain.log"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
say "trainprep re-run START pid $$"
TR=$(grep -v '^#' $A/train_ids.txt | grep -v CPA784); IDS=$(echo "$TR" | awk -F-- '{print $NF}')
L1=$(echo $IDS | tr ' ' '\n' | awk 'NR%2==1' | paste -sd,); L2=$(echo $IDS | tr ' ' '\n' | awk 'NR%2==0' | paste -sd,)
for k in 1 2; do eval "ONLY=\$L$k"; nice -n 10 $SF -I tools/prep_realft.py $A/realft --frames 80 --only $ONLY --track-cache $A/realft/.track_$k.pt > $O/prep_train2_$k.log 2>&1 & done; wait
say "TRAINDATA2 $(ls $A/realft/*/samples.json 2>/dev/null | wc -l) people, $(cat $A/realft/*/samples.json 2>/dev/null | grep -c '"key"') samples; disk $(du -sh $A | cut -f1)"
