#!/bin/bash
# Step-2000 guard for r18 try 2 (27 Dec): the chain's own guard exits when try 1 is stopped, so this
# re-applies the same rule (stop if val 0-96 DISTS vs GAGAvatar is above -9.0 at step 2000).
R=/home/pasindu/lite_runs/realft; RD=$R/r18; L="/home/pasindu/Lightweight model/files/vfhq-train/r18_chain.log"
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
until pgrep -f "train_realft.py.*$RD " > /dev/null; do sleep 30; done
until [ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ]; do sleep 60; pgrep -f "train_realft.py.*$RD " > /dev/null || break; done
[ -s $RD/log.jsonl ] && [ $(wc -l < $RD/log.jsonl) -ge 5 ] || exit 0
v=$(python3 -c "import json; L=[json.loads(l) for l in open('$RD/log.jsonl')]; print(L[4]['val']['0-96']['dists_vs_gaga_pct'])")
say "r18 step 2000 val 0-96 DISTS $v% (guard: stop if above -9.0)"
if python3 -c "import sys; sys.exit(0 if $v > -9.0 else 1)"; then touch $RD/EARLY_STOP; pkill -f "train_realft.py.*$RD "; say "r18 EARLY STOP"; fi
