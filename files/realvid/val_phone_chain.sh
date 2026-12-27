#!/bin/bash
# Phone VAL clip my_video2 (FINAL_PROTOCOL addendum (r)): build like test1, render GAGAvatar, SemFace, r15, r15+gain1.3, score.
set -u; cd "/home/pasindu/Lightweight model"
V=my_video2.mp4; NAME=my_video2; SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
M=files/multiview-bench; H=files/hdtf-bench; RV=files/realvid; OUT=$RV/val_phone; mkdir -p $OUT
CK=/home/pasindu/lite_runs/realft/r15/final.pt; ARMS=gagavatar,semface,ours_r15,ours_r15g
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} OMP_NUM_THREADS=4
SRC=/home/pasindu/realvid_src/$NAME; ROOT=/home/pasindu/realvid_bench; B=$ROOT/$NAME
L=$OUT/chain.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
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
import make_bench_vfhq as m; m.N_FRAMES=100000; m.FPS=$FPS; m.main()" >> $L 2>&1 || { say "FAIL build"; exit 1; }
[ -s $B/drive.npz ] || nice -n 10 $SF tools/video_to_kp.py --video $B/clip.mp4 --track-ref video --ref-frame 0 \
    --track-cache $B/track_vtk.pt --out $B/drive.npz --no-smooth > $B/track.out 2>&1 || { say "FAIL tracking"; exit 1; }
say tracked
nice -n 10 $SF -I $M/render.py $B --calib photo --models gagavatar,semface --refiner ours_r15=$CK:anchor \
    --refiner ours_r15g=$CK:anchor --gain ours_r15g=1.3 > $B/render.out 2>&1 || { say "FAIL render"; exit 1; }
say "rendered: $(ls $B/renders/v/*.avi | xargs -n1 basename | tr '\n' ' ')"
nice -n 10 $SF -I $RV/motion_amp.py $B $ARMS > $OUT/motion.txt 2>&1
nice -n 10 $SF -I $H/std_score.py $B --arms $ARMS --frames 100000 --json $OUT/std.json > $OUT/std.txt 2>&1 || say "FAIL std"
nice -n 10 $SF -I tools/fvd_score.py $B --arms $ARMS --json $OUT/fvd.json > $OUT/fvd.txt 2>&1 || say "FAIL fvd"
nice -n 10 $SF -I $M/video_check.py $B $B/clip.mp4 --skip 1 --step 1 > $OUT/videocheck.txt 2>&1 || say "FAIL video_check"
say ALLDONE
