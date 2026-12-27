#!/bin/bash
# Wait for VFHQ-Test to finish arriving in /mnt/pasindu_drive/vfhq_test, then start vfhq_chain.sh detached.
# "Arrived" = the four files' total measured on the laptop (2,541,146,531 bytes) is there, unchanged for 10 minutes,
# and the 512x512 zip passes unzip's integrity test.
# Gives up after 4 days. Log: files/vfhq-bench/wait.log
SRC=/mnt/pasindu_drive/vfhq_test; V="/home/pasindu/Lightweight model/files/vfhq-bench"; L="$V/wait.log"
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
say "waiting for $SRC (pid $$)"
last=-1; same=0
for i in $(seq 2880); do                       # every 2 min, 4 days
  now=$(du -sb "$SRC" 2>/dev/null | cut -f1); now=${now:-0}
  have=$(find "$SRC" -type f -not -path '*/_extracted/*' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
  if [ "$have" -ge 2541146531 ] && [ "$now" = "$last" ]; then same=$((same + 1)); else same=0; fi
  [ "$now" != "$last" ] && [ "$now" -gt 0 ] && say "size $now bytes"
  last=$now
  if [ $same -ge 5 ]; then
    Z=$(find "$SRC" -name '*512x512*.zip' | head -1)
    if ! unzip -tq "$Z" > "$V/zip_test.log" 2>&1; then say "zip test FAILED on $Z (see zip_test.log): not starting"; exit 1; fi
    say "files total $have bytes, stable 10 min, zip test passed: starting vfhq_chain.sh"
    setsid nohup bash "$V/vfhq_chain.sh" > "$V/vfhq_chain.out" 2>&1 < /dev/null &
    say "chain pid $!"; exit 0
  fi
  sleep 120
done
say "gave up after 4 days"; exit 1
