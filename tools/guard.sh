#!/bin/bash
# guard.sh NEED_GB [timing]: refuse a run unless MemAvailable - NEED_GB >= 8 GB; with "timing", also require jetson_clocks
need=$1
avail=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ $((avail - need)) -lt 8 ]; then echo "guard: available ${avail} GB, need ${need} GB + 8 headroom: not running" >&2; exit 3; fi
if [ "$2" = "timing" ]; then
  f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)
  [ "$f" = "2201600" ] || { sudo jetson_clocks; f=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq); }
  [ "$f" = "2201600" ] || { echo "guard: clocks not fixed ($f)" >&2; exit 4; }
fi
echo "guard: available ${avail} GB, need ${need} GB: ok" >&2
