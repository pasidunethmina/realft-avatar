#!/bin/bash
cd "/home/pasindu/Lightweight model"
until grep -q "FADE DONE" files/multiview-bench/refresh_fade.log || ! kill -0 1301260 2>/dev/null; do sleep 60; done
/home/pasindu/lite-venv/bin/python -I files/multiview-bench/refresh_fade_report.py > files/multiview-bench/refresh_fade_report.txt 2>&1
echo "$(date '+%F %T') REPORT DONE" >> files/multiview-bench/refresh_fade_report.txt
