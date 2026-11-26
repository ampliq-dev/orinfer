#!/bin/bash
# watchdog.sh BINARY_PATH MAX_SECONDS: every second, kill processes whose executable path starts with BINARY_PATH if
# MemAvailable < 2.5 GB; exits after MAX_SECONDS or when $WD_STOP (default /tmp/wd_stop_$$PPID) exists. Matches the
# first argv field only (no self-match).
bin=$1; max=${2:-3600}; stop=${WD_STOP:-/tmp/wd_stop_$PPID}
for ((i = 0; i < max; ++i)); do
  [ -f "$stop" ] && { rm -f "$stop"; exit 0; }
  a=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$a" -lt 2621440 ]; then
    for p in $(ps -eo pid=,args= | awk -v b="$bin" 'index($2, b) == 1 {print $1}'); do kill -9 $p; done
    echo "watchdog: MemAvailable $((a / 1024)) MiB < 2.5 GB: killed $bin processes" >&2
  fi
  sleep 1
done
