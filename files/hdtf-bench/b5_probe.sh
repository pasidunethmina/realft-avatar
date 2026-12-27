#!/bin/bash
# 26 Dec: the pure-distilled sparse refiner (sparse50k_b5, r-series ancestor, no real-frame training) on HDTF: does it keep
# SemFace-like motion and FVD? If yes, real-frame fine-tuning (not the sparse splat) causes r10's extra FVD gap.
cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; B=/home/pasindu/hdtf_bench; CK=/home/pasindu/lite_runs/splat_refiner/sparse50k_b5/student.pt
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} OMP_NUM_THREADS=8
L=files/hdtf-bench/b5_probe.log; say(){ echo "$(date '+%F %T') $*" >> $L; }
say START
for b in $B/*/; do nice -n 10 $SF -I files/multiview-bench/render.py $b --calib photo --models "" --refiner probe_b5=$CK:sparse:anchor > $b/render_b5probe.out 2>&1 || say "RENDER FAIL $b"; done
say rendered
A=gagavatar,semface,ours_r10,probe_b5
for b in BobCasey PaulRyan Radio5 ShelleyMooreCapito; do nice -n 10 $SF -I files/realvid/flicker.py $B/$b $A > files/hdtf-bench/flicker_$b.txt 2>&1; done
say "flicker done"
nice -n 10 $SF -I tools/fvd_score.py $B/*/ --arms $A --json files/hdtf-bench/fvd_hdtf_test_b5probe.json > files/hdtf-bench/hdtf_fvd_b5probe.txt 2>&1 || say "FAIL fvd"
say ALLDONE
