#!/bin/bash
# The two other designated phone TEST clips (my_video.mp4 static, matric_comparison.mp4 87 deg yaw; user, 11 Dec):
# GAGAvatar, SemFace, r15, built and scored exactly like test1. Information only, no model choice (addendum (u)).
set -u; cd "/home/pasindu/Lightweight model"
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; M=files/multiview-bench; H=files/hdtf-bench; RV=files/realvid
CK=/home/pasindu/lite_runs/realft/r15/final.pt; ARMS=gagavatar,semface,ours_r15
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
ROOT=/home/pasindu/realvid_bench; L=$RV/phone_test_chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
for V in my_video.mp4 matric_comparison.mp4; do NAME=$(basename $V .mp4); SRC=/home/pasindu/realvid_src/$NAME; B=$ROOT/$NAME
  say "START $V"
  mkdir -p $SRC/$NAME; [ -e $SRC/$NAME/f00000.png ] || $SF -I -c "
import cv2,sys; c=cv2.VideoCapture(sys.argv[1]); i=0
while True:
    ok,f=c.read()
    if not ok: break
    cv2.imwrite(f'{sys.argv[2]}/f{i:05d}.png', f); i+=1
print(i,'frames')" "$V" $SRC/$NAME >> $L 2>&1
  FPS=$($SF -I -c "import cv2,sys; print(round(cv2.VideoCapture(sys.argv[1]).get(5),3))" "$V")
  $SF -I -c "
import sys; sys.argv=['x','$SRC','$ROOT']; sys.path.insert(0,'files/vfhq-bench')
import make_bench_vfhq as m; m.N_FRAMES=100000; m.FPS=$FPS; m.main()" >> $L 2>&1 || { say "FAIL build $NAME"; continue; }
  [ -s $B/drive.npz ] || nice -n 10 $SF tools/video_to_kp.py --video $B/clip.mp4 --track-ref video --ref-frame 0 \
      --track-cache $B/track_vtk.pt --out $B/drive.npz --no-smooth > $B/track.out 2>&1 || { say "FAIL tracking $NAME"; continue; }
  nice -n 10 $SF -I $M/render.py $B --calib photo --models gagavatar,semface --refiner ours_r15=$CK:anchor > $B/render.out 2>&1 || { say "FAIL render $NAME"; continue; }
  say "rendered $NAME"
  nice -n 10 $SF -I $RV/motion_amp.py $B $ARMS > $RV/${NAME}_motion_r15.txt 2>&1
  nice -n 10 $SF -I $H/std_score.py $B --arms $ARMS --frames 100000 --json $RV/phone_std_${NAME}_r15.json > $RV/${NAME}_std_r15.txt 2>&1 || say "FAIL std $NAME"
  nice -n 10 $SF -I tools/fvd_score.py $B --arms $ARMS --json $RV/phone_fvd_${NAME}_r15.json > $RV/${NAME}_fvd_r15.txt 2>&1 || say "FAIL fvd $NAME"
  nice -n 10 $SF -I $M/video_check.py $B $B/clip.mp4 --skip 1 --step 1 > $RV/${NAME}_videocheck_r15.txt 2>&1 || say "FAIL vc $NAME"
  say "scored $NAME"; done
say ALLDONE
