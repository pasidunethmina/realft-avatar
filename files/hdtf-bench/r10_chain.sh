#!/bin/bash
# FINAL_PROTOCOL.md addendum (f): fetch + prepare the 148 extra studio people, train r10 (= r9 + them), choose by the fixed rule, score ONCE.
cd "/home/pasindu/Lightweight model"; H="/home/pasindu/Lightweight model/files/hdtf-bench"; M=files/multiview-bench; L="$H/r10_chain.log"
R=/home/pasindu/lite_runs/realft; RD=$R/r10; B=/home/pasindu/hdtf_bench; X=/home/pasindu/hdtf_cross; F3=/home/pasindu/ava256/bench_final3
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; PY=/home/pasindu/lite-venv/bin/python
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
say "START pid $$"
# GPU 0 is shared (23 Dec: another user's training + the SemFace server took 21 of 24 GB and r8's first try ran out
# of memory). Never stop their jobs: wait until a card has room, use that card, retry a failed start.
pick_gpu(){ while :; do G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v n=$1 '$2>=n{print $1; exit}')
  [ -n "$G" ] && { export CUDA_VISIBLE_DEVICES=$G; say "GPU $G has >= $1 MB free"; return; }; sleep 120; done; }
A=/home/pasindu/ava256; O=$M/r10_out; mkdir -p $O $A/data; export A O PY L; export -f say
fetchtr(){ c=$1; s=${c##*--}; for t in 1 2 3; do [ -e $A/data/$c/.ready ] && break; nice $PY -I $A/slim_fetch.py $c --frames 80 --data $A/data > $O/tr_${s}_fetch.out 2>&1 && touch $A/data/$c/.ready; sleep 5; done
  [ -e $A/data/$c/.ready ] && say "fetched $s" || say "FETCH FAIL $s"; }; export -f fetchtr
EX=$(grep -v '^#' $A/train_ids_extra.txt)
echo "$EX" | xargs -P 3 -I{} bash -c 'fetchtr {}'
say "extra fetched: $(for c in $EX; do [ -e $A/data/$c/.ready ] && echo; done | wc -l) of $(echo "$EX" | wc -l); disk $(du -sh $A | cut -f1)"
IDS=$(for c in $EX; do [ -e $A/data/$c/.ready ] && echo ${c##*--}; done); L1=$(echo "$IDS" | awk 'NR%2==1' | paste -sd,); L2=$(echo "$IDS" | awk 'NR%2==0' | paste -sd,)
pick_gpu 9000
for k in 1 2; do eval "ONLY=\$L$k"; nice -n 10 $SF -I tools/prep_realft.py $A/realft --frames 80 --only $ONLY --track-cache $A/realft/.track_x$k.pt > $O/prep_$k.log 2>&1 & done; wait
NP=$(ls $A/realft/*/samples.json | wc -l); say "TRAINDATA $NP studio people (31 before), $(cat $A/realft/*/samples.json | grep -c '"key"') samples; disk $(du -sh $A | cut -f1)"
[ $NP -gt 100 ] || { say "TOO FEW PEOPLE, stopping"; exit 1; }
# training reads one tracking cache: add the new people's enrolment tracks to it (existing entries unchanged)
$SF -I -c "
import torch; p='/home/pasindu/hdtf_realft/.track_all.pt'; c=torch.load(p,weights_only=False); n=len(c)
for q in ('$A/realft/.track_x1.pt','$A/realft/.track_x2.pt','$A/realft/.track_1.pt','$A/realft/.track_2.pt'):
    try: c.update({k:v for k,v in torch.load(q,weights_only=False).items() if k not in c})
    except FileNotFoundError: pass
torch.save(c,p+'.tmp'); import os; os.replace(p+'.tmp',p); print(n,'->',len(c))" > $O/merge_track.out 2>&1 && say "track cache $(cat $O/merge_track.out)" || { say "TRACK MERGE FAIL"; exit 1; }
for c in $EX; do rm -rf $A/data/$c; done; say "raw extra downloads removed; disk $(du -sh $A | cut -f1)"
for try in 1 2 3 4 5 6; do
  [ -e $RD/step06000.pt ] && break
  rm -f $RD/log.jsonl $RD/step*.pt $RD/best.pt; pick_gpu 4800; say "train try $try"
  nice -n 10 $SF -I tools/train_realft.py --data /home/pasindu/ava256/realft --data /home/pasindu/hdtf_realft --init $R/r7/final.pt \
    --run-dir $RD --val AdamSchiff,ChrisVanHollen,Radio38,Radio50,AJR151,BLY735 --steps 6000 --batch 4 --lr 1e-4 --w-l1 1.0 \
    --w-teacher 0.5 --teacher-res 512 --antialias --w-hf 2.0 --match-colour --w-glow 2.0 --w-tint 1.0 --keep-all --val-every 500 \
    --val-n 400 --seed 0 --real-frac 0.5 --track-cache /home/pasindu/hdtf_realft/.track_all.pt --w-full 1.0 --full-min-iou 0.9 --full-outside 6 --accum 2 --avatars-on-cpu \
    > $RD.log 2>&1 && break
  say "TRAIN FAIL try $try: $(grep -m1 -oE 'OutOfMemoryError|Error[^ ]*' $RD.log)"; cp $RD.log $RD.try$try.log; sleep 300
done
[ -e $RD/step06000.pt ] || { say "TRAIN GAVE UP"; exit 1; }
say TRAINED
$PY -I "$H/select_r10.py" $RD/log.jsonl > "$H/select_r10.txt" 2>&1 || { say "SELECT FAIL"; exit 1; }
S=$(grep CHOSEN "$H/select_r10.txt" | awk '{print $2}'); cp $RD/step$(printf %05d $S).pt $RD/chosen.pt; chmod a-w $RD/chosen.pt
say "CHOSEN step $S sha1 $(sha1sum $RD/chosen.pt | cut -c1-12)"
CK=$RD/chosen.pt
pick_gpu 6000
for b in $B/*/ $X/*/; do nice -n 10 $SF -I $M/render.py $b --calib photo --models "" --refiner ours_r10=$CK:sparse:anchor > $b/render_r10.out 2>&1 || say "RENDER FAIL $b"; done
say "HDTF rendered"
nice -n 10 $SF -I "$H/hdtf_score.py" $B/* --arms gagavatar,semface,ours_r9,ours_r10 --json "$H/scores_hdtf_test_r10.json" > "$H/hdtf_test_r10_report.txt" 2>&1 || say "HDTF SCORE FAIL"
nice -n 10 $SF -I "$H/std_score.py" $B/* --arms gagavatar,semface,ours_r9,ours_r10 --json "$H/std_hdtf_test_r10.json" > "$H/std_hdtf_test_r10.txt" 2>&1 || say "STD FAIL"
nice -n 10 $SF -I "$H/cross_score.py" $X/* --arms gagavatar,semface,ours_r9,ours_r10 --json "$H/cross_hdtf_test_r10.json" > "$H/cross_hdtf_test_r10.txt" 2>&1 || say "CROSS FAIL"
say HDTFDONE
P=$(cat $M/final3_out/people.txt)
for s in $P; do nice -n 10 $SF -I $M/render.py $F3/$s --calib photo --models "" --refiner ours_r10=$CK:sparse:anchor > $M/final3_out/${s}_r10.out 2>&1 || say "RENDER FAIL $s"; done
DD=$(for s in $P; do echo $F3/$s/; done)
nice -n 10 $PY -I $M/score.py $DD --align geo --size 512 --arms ours_r9,ours_r10 --json $M/scores_final3_r10.json > $M/final3_r10_score.log 2>&1 || say "STUDIO SCORE FAIL"
say ALLDONE
