#!/bin/bash
set -euo pipefail
cd "/home/pasindu/Lightweight model"
out=files/v3.2-semface
run_pid=$(cat "$out/run.pid")
while ps -p "$run_pid" -o stat= | rg -q '^[^Z]'; do sleep 10; done
rg -q ' finished$' "$out/run.log"
/home/pasindu/lite-venv/bin/python -I "$out/summarize.py"
