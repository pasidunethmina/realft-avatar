#!/usr/bin/env bash
# One ordinary (non-benchmark) video, same pipeline as the HDTF/VFHQ tests: ALL frames, frame 0 = the photo, the video
# drives GAGAvatar, SemFace, r9, r10; every render scored against the real frame at the same instant.
#   bash files/realvid/run_clip.sh test1.mp4 [GPU]
set -u
cd "/home/pasindu/Lightweight model"
V=$1; GPU=${2:-1}; NAME=$(basename "$V" .mp4)
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python
M=files/multiview-bench; H=files/hdtf-bench; OUT=files/realvid
R9=/home/pasindu/lite_runs/realft/r9/chosen.pt; R10=/home/pasindu/lite_runs/realft/r10/chosen.pt
ARMS=gagavatar,semface,ours_r9,ours_r10
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
SRC=/home/pasindu/realvid_src/$NAME; ROOT=/home/pasindu/realvid_bench; B=$ROOT/$NAME
L=$OUT/${NAME}.log; say(){ echo "$(date '+%F %T') $*" | tee -a $L; }
say "START $V on GPU $GPU"
# frames to PNG first (seeking near the end of phone mp4s fails), then the VFHQ builder on all frames at the clip's fps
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
say "tracked"
[ -e $B/renders/v/ours_r10.avi ] || nice -n 10 $SF -I $M/render.py $B --calib photo --models gagavatar,semface \
    --refiner ours_r9=$R9:sparse:anchor --refiner ours_r10=$R10:sparse:anchor > $B/render.out 2>&1 || { say "FAIL render"; exit 1; }
say "rendered: $(ls $B/renders/v/*.avi | xargs -n1 basename | tr '\n' ' ')"
nice -n 10 $SF -I $M/video_check.py $B $B/clip.mp4 > $OUT/${NAME}_videocheck.txt 2>&1 || say "FAIL video_check"
nice -n 10 $SF -I $H/std_score.py $B --arms $ARMS --frames 100000 --json $OUT/std_${NAME}.json > $OUT/${NAME}_std.txt 2>&1 || say "FAIL std"
say "ALLDONE"
