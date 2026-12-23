#!/usr/bin/env bash
# Wait for refresh_oracle.py to finish, then score every test person (refresh_* get their own fit).
cd "$(dirname "$0")/../.."
while pgrep -f "python -I files/multiview-bench/refresh_oracle.py" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') oracle finished: $(grep -c done files/multiview-bench/refresh_oracle.log) renders, $(grep -c failed files/multiview-bench/refresh_oracle.log) tracking failures"
CUDA_VISIBLE_DEVICES=0 /home/pasindu/lite-venv/bin/python -I files/multiview-bench/score.py /home/pasindu/ava256/bench/*/ \
    --json files/multiview-bench/scores_refresh.json 2>&1 | grep -vi warn
echo "$(date '+%F %T') ALLDONE"
