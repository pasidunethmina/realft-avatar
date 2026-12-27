#!/bin/bash
# VFHQ-Test, the clean test (FINAL_PROTOCOL.md addenda (g) + (h)): build benches, track, render 4 frozen arms, score ONCE.
#   bash vfhq_chain.sh [SRC] [OUT_ROOT]      defaults: /mnt/pasindu_drive/vfhq_test  /mnt/pasindu_drive
# RES (results folder, default this folder), TAG (file prefix), MIN_CLIPS (default 10): for dry runs only.
# Re-running resumes: finished benches, tracks and renders are kept. Scores are written once; it refuses to overwrite them.
set -u
cd "/home/pasindu/Lightweight model"
V="$PWD/files/vfhq-bench"; M=files/multiview-bench; H="$PWD/files/hdtf-bench"
SRC=${1:-/mnt/pasindu_drive/vfhq_test}; ROOT=${2:-/mnt/pasindu_drive}
B=$ROOT/vfhq_bench; X=$ROOT/vfhq_cross; P=$ROOT/vfhq_people; TAG=${TAG:-vfhq}; RES=${RES:-$V}; L=$RES/${TAG}_chain.log
R=/home/pasindu/lite_runs/realft; R10=$R/r10/chosen.pt; R9=$R/r9/chosen.pt
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
ARMS=gagavatar,semface,ours_r9,ours_r10
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
say(){ echo "$(date '+%F %T') $*" | tee -a "$L"; }
say "START pid $$ src $SRC out $ROOT"

# frozen models: refuse to run on anything but the registered checkpoints
[ "$(sha1sum < $R10 | cut -c1-40)" = b1f0580dc9c6126eeb2ae17f3f4278c9c5d60305 ] || { say "FAIL r10 checksum"; exit 1; }
[ "$(sha1sum < $R9  | cut -c1-40)" = e8a3a9b6149d3c007c0a39057a8e89d7e962d83e ] || { say "FAIL r9 checksum"; exit 1; }
[ -e "$RES/scores_${TAG}.json" ] && { say "FAIL scores_${TAG}.json exists: this test is scored once"; exit 1; }

find "$SRC" -type f -not -path '*/_extracted/*' -printf '%s\t%P\n' | sort -k2 > "$RES/${TAG}_manifest.txt"
say "input: $(wc -l < "$RES/${TAG}_manifest.txt") files, $(du -sh "$SRC" | cut -f1)"

# the card with the most free memory; wait (up to 12 h) for at least 6 GB
for i in $(seq 720); do
  read GPU FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d , | sort -k2 -nr | head -1)
  [ "$FREE" -ge 6000 ] && break; [ $i = 1 ] && say "waiting for GPU memory (best: GPU $GPU, $FREE MB free)"; sleep 60
done
[ "$FREE" -ge 6000 ] || { say "FAIL no GPU memory after 12 h"; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU; NL=$(( FREE >= 15000 ? 3 : FREE >= 10000 ? 2 : 1 ))
say "GPU $GPU ($FREE MB free), $NL lanes"

(cd "$V" && nice -n 10 $SF make_bench_vfhq.py "$SRC" "$B" > "$RES/${TAG}_make_bench.log" 2>&1) || { say "FAIL bench build (see $RES/${TAG}_make_bench.log)"; exit 1; }
say "$(tail -1 "$RES/${TAG}_make_bench.log")"

lane(){ for b in "$@"; do s=$(basename $b)
  [ -s $b/drive.npz ] || nice -n 10 $SF tools/video_to_kp.py --video $b/clip.mp4 --track-ref video --ref-frame 0 --track-cache $b/track_vtk.pt \
      --out $b/drive.npz --no-smooth > $b/track.out 2>&1 || { echo "$s	tracking failed" >> $B/_failed.txt; continue; }
  [ -e $b/renders/v/ours_r10.avi ] || nice -n 10 $SF -I $M/render.py $b --calib photo --models gagavatar,semface \
      --refiner ours_r9=$R9:sparse:anchor --refiner ours_r10=$R10:sparse:anchor > $b/render.out 2>&1 \
      || { echo "$s	render failed" >> $B/_failed.txt; continue; }
done; }
rm -f $B/_failed.txt
ALL=($(ls -d $B/*/ | sed 's:/$::'))
for k in $(seq 0 $((NL - 1))); do lane $(for j in "${!ALL[@]}"; do [ $((j % NL)) = $k ] && echo ${ALL[$j]}; done) & done; wait

# a clip counts only if every arm rendered every frame; the rest are left out for all arms alike
OK=(); for b in "${ALL[@]}"; do good=1
  for a in ${ARMS//,/ }; do [ -s $b/renders/v/$a.avi ] || good=0; done
  [ $good = 1 ] && OK+=($b) || grep -q "^$(basename $b)	" $B/_failed.txt 2>/dev/null || echo "$(basename $b)	incomplete renders" >> $B/_failed.txt
done
printf '%s\n' "${OK[@]##*/}" > "$RES/${TAG}_clips_scored.txt"
say "rendered: ${#OK[@]} of ${#ALL[@]} clips usable; left out: $(cat $B/_skipped.txt $B/_failed.txt 2>/dev/null | wc -l)"
[ ${#OK[@]} -ge ${MIN_CLIPS:-10} ] || { say "FAIL fewer than ${MIN_CLIPS:-10} usable clips"; exit 1; }

# cross-reenactment: one clip per person, then make_cross.py's neighbour rule unchanged
rm -rf $P; nice -n 10 $SF -I "$V/cross_pairs.py" $P "${OK[@]}" >> "$L" 2>&1
nice -n 10 $SF -I "$H/make_cross.py" $P $X > "$RES/${TAG}_make_cross.log" 2>&1 || say "FAIL make_cross"
for b in $X/*/; do [ -e $b/renders/v/ours_r10.avi ] && continue
  nice -n 10 $SF -I $M/render.py $b --calib photo --models gagavatar,semface --refiner ours_r9=$R9:sparse:anchor \
     --refiner ours_r10=$R10:sparse:anchor > $b/render.out 2>&1 || say "cross render failed $b"; done
say "cross pairs rendered: $(ls $X/*/renders/v/ours_r10.avi 2>/dev/null | wc -l)"

# score ONCE, existing scorers unchanged
nice -n 10 $SF -I "$H/hdtf_score.py" "${OK[@]}" --arms $ARMS --json "$RES/scores_${TAG}.json" > "$RES/${TAG}_face_report.txt" 2>&1 || say "FAIL face score"
nice -n 10 $SF -I "$H/std_score.py" "${OK[@]}" --arms $ARMS --json "$RES/std_${TAG}.json" > "$RES/${TAG}_std_report.txt" 2>&1 || say "FAIL std score"
nice -n 10 $SF -I "$H/cross_score.py" $X/* --hdtf $B --arms $ARMS --json "$RES/cross_${TAG}.json" > "$RES/${TAG}_cross_report.txt" 2>&1 || say "FAIL cross score"
say "ALLDONE"
