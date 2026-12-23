#!/bin/bash
# GAGAvatar with the same three photos (FINAL_PROTOCOL.md, 19 Dec addendum): tune on 6 training people, then the final 12.
cd "/home/pasindu/Lightweight model"; M=files/multiview-bench; L=$M/gaga3.log; T=/home/pasindu/ava256/bench_tune; F=/home/pasindu/ava256/bench_final
SF=/mnt/pasindu_drive/semface/.venv-train/bin/python; P=/home/pasindu/lite-venv/bin/python
export LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
stop() { echo "$(date +%T) $1 GAGA3STOP" >> $L; exit 1; }
waitgpu() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)" -gt 6000 ]; do sleep 60; done; }
fused() { local n=$1 b=$2 want=$3; shift 3
  for t in 1 2 3; do waitgpu; nice -n 10 $SF -I $M/fused_render.py --tau 2 --front-bias $b --budget 100000000 --refiner gagavatar --name $n "$@" > $M/$n.out 2>&1 && break
    echo "$(date +%T) FAIL $n try $t: $(grep -oE '[A-Za-z]*Error.*' $M/$n.out | tail -1 | cut -c1-120)" >> $L; [ $t = 3 ] && stop "$n failed"; sleep 60; done
  local got=$(python3 -c "import json;print(sum(len(v['refreshes']) for v in json.load(open('$M/${n}_log.json'))['people'].values()))")
  echo "$(date +%T) rendered $n, refresh photos $got of $want" >> $L; [ "$got" = "$want" ] || stop "wrong photo count"; }
for b in $T/*/; do [ -s $b/align.npz ] || nice -n 10 $SF -I $M/realign.py ${b%/} 2>&1 | grep -E "scale spread|Error" >> $L; done
[ "$(ls $T/*/align.npz | wc -l)" = 6 ] || stop "tuning people not all aligned"
for b in 10 20 30; do fused fg_b$b $b 12 $T/*/; done
waitgpu; nice -n 10 $P -I $M/score.py $T/*/ --align geo --size 512 --arms fg_b10,fg_b20,fg_b30 --json $M/scores_gaga3_tune.json > $M/gaga3_tune.score.log 2>&1 || stop "tune scoring"
B=$($P - <<'PY'
import json,numpy as np
d=json.load(open('files/multiview-bench/scores_gaga3_tune.json'))['frames']; B=[(10,25),(25,40),(40,55),(55,70),(70,95)]
def m(a): return np.mean([100*(sum(r[a]['dists'] for r in s)/sum(r['gagavatar']['dists'] for r in s)-1) for lo,hi in B for s in [[r for r in d if lo<=abs(r['yaw'])<hi]]])
sc={b:float(m(f'fg_b{b}')) for b in (10,20,30)}; open('files/multiview-bench/gaga3.log','a').write(f'tuning mean DISTS vs GAGAvatar one photo: {sc}\n'); print(min(sc,key=sc.get))
PY
); case "$B" in 10|20|30) ;; *) stop "no pick";; esac
echo "$(date +%T) picked front-bias $B" >> $L
fused fused_gaga $B 24 $F/*/
python3 - <<'PY' >> $L || stop "different refresh photos"
import json,glob
g=json.load(open('files/multiview-bench/fused_gaga_log.json'))['people']
o={k:v for f in glob.glob('files/multiview-bench/final_out/*_fused_log.json') for k,v in json.load(open(f))['people'].items()}
assert len(g)==12 and all([r['cam'] for r in g[k]['refreshes']]==[r['cam'] for r in o[k]['refreshes']] for k in g); print('same refresh photos for both models: yes')
PY
waitgpu
for S in 512 256; do nice -n 10 $P -I $M/score.py $F/*/ --align geo --size $S --arms ours_realft3,fused_realft3,fused_gaga \
  --json $M/scores_gaga3_$S.json > $M/gaga3_score_$S.log 2>&1 & done; wait
echo "$(date '+%F %T') GAGA3DONE" >> $L
