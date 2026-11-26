#!/bin/bash
# guard.sh NEED_GB [timing]: refuse a run unless MemAvailable - NEED_GB >= HEADROOM (default 8 GB) and, with ALONE=1, no
# orinfer process other than the service runs; with "timing", also require jetson_clocks
need=$1; head=${HEADROOM:-8}
if [ -n "$ALONE" ]; then   # diagnostics: the locks this process holds, and every orinfer process with its lock fds
  echo "guard: $(date +%T) own lock fds:" $(ls -l /proc/$$/fd 2>/dev/null | grep -o "/data/locks/[a-z.0-9]*") >&2
  for p in $(ps -eo pid=,args= | awk '$2 ~ /orinfer/ {print $1}'); do
    echo "guard: pid $p $(ps -o rss=,args= -p $p | cut -c1-110) locks:" $(ls -l /proc/$p/fd 2>/dev/null | grep -o "/data/locks/[a-z.0-9]*") >&2
  done
fi
avail=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ $((avail - need)) -lt $head ]; then echo "guard: available ${avail} GB, need ${need} GB + ${head} headroom: not running" >&2; exit 3; fi
others=$(ps -eo pid=,args= | awk '$2 ~ /orinfer$|orinfer-[a-z0-9]*$/ && $0 !~ /orinfer-main\/build\/orinfer .* serve/ {print $1}')
if [ -n "$ALONE" ] && [ -n "$others" ]; then echo "guard: other orinfer processes running ($others): not running" >&2; exit 5; fi
if [ "$2" = "timing" ]; then
  f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
  [ "$f" = "2201600" ] || { sudo jetson_clocks; f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq); }
  [ "$f" = "2201600" ] || { echo "guard: clocks not fixed ($f)" >&2; exit 4; }
fi
echo "guard: available ${avail} GB, need ${need} GB, headroom ${head}: ok" >&2
